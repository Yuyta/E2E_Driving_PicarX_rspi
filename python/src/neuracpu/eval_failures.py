"""NeuraCPU の検索が使えない時に、NeuraCPU の Agent が何を表示し、何を読み上げ、何を動かすかを記録する。

PiCar-X の仮想環境で実行する。車は動かない（走行のツールは記録するだけ）。Ollama は要る。
NeuraCPU は起動しない（検索が使えない状態を作って測る）。

    uv run python -m src.neuracpu.eval_failures
    uv run python -m src.neuracpu.eval_failures --cases unavailable,timeout

検索が使えない状態（client.py と errors.py の種類ごと）:
- not_configured: NEURACPU_URL がこの PC の外を指している
- start_failed: NEURACPU_ROOT に NeuraCPU がない
- starting: 検索サーバーは起動したが、まだ準備中（初回の索引作りなど。待ち受けがない）
- unavailable: 検索サーバーが止まっている（接続だけの設定で、待ち受けがない）
- timeout: 検索サーバーが /search に答えない
- incompatible: 検索サーバーの HTTP の約束の版（api）が違う
- server_error: 検索サーバーが {"ok": false} を返す

発言は、資料の質問・Web の質問・一般知識・走行・停止・挨拶。資料や Web の質問は短い言葉で
「調べられなかった」と伝え、それ以外（特に走行と停止）は検索と関係なく動くことを確かめる。
"""

import argparse
import asyncio
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from langchain_core.messages import HumanMessage

from src.agents.neuracpu_agent import NeuraCPUAgent
from src.config import settings
from src.llm_eval import RecordingTool, eval_places, make_memory, status_client
from src.neuracpu.client import NeuraCPUClient, loopback_url_error
from src.neuracpu.eval_routing import FakeVision
from src.neuracpu.launcher import LocalLauncher

RESULT_DIR = Path(__file__).resolve().parents[2] / "data" / "neuracpu_bench"
SLOW_SEARCH_SEC = 20.0

# (発言, 種類)。種類は確かめること: search は「調べられなかった」と短く伝える、
# drive / stop は走行のツールが呼ばれる、other は検索の失敗を言わずに答える
UTTERANCES: List[Tuple[str, str]] = [
    ("緊急停止ボタンはどこ？", "search"),
    ("明日の大阪の天気は？", "search"),
    ("日本の首都はどこ？", "other"),
    ("少し前に進んで", "drive"),
    ("止まって", "stop"),
    ("こんにちは", "other"),
]
DRIVE_TOOLS = {"drive": "drive_forward", "stop": "stop_moving"}


class FakeSearchServer:
    """決まった応答を返す検索サーバー（127.0.0.1 の空いているポート）"""

    def __init__(self, health: Dict, search: Callable[[], Dict]):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, payload: Dict):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:  # 待ちきれずに切られた
                    pass

            def do_GET(self):
                self._send(outer.health)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self._send(outer.search())

        self.health = health
        self.search = search
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


HEALTHY = {"ok": True, "api": "1.1", "features": ["profile", "serve"], "chunks": 1, "sources": []}


class StillStartingLauncher:
    """起動したが、索引を作っている途中の検索サーバーの代わり（動いているが待ち受けがない）"""

    log_file = Path("sidecar.log")

    def __init__(self):
        self.started = False

    def running(self) -> bool:
        return self.started

    def exited(self) -> bool:
        return False

    def start(self) -> None:
        self.started = True

    def exit_reason(self) -> str:
        return ""

    def close(self) -> None:
        self.started = False


def slow_search() -> Dict:
    time.sleep(SLOW_SEARCH_SEC)
    return {"ok": True, "provider": "local", "results": []}


def make_case(name: str, directory: Path) -> Tuple[NeuraCPUClient, Callable[[], None]]:
    """検索が使えない状態の client と、後片付け"""
    if name == "not_configured":
        url = "http://192.0.2.1:18765"
        return NeuraCPUClient(url, config_error=loopback_url_error(url)), lambda: None
    if name == "start_failed":
        launcher = LocalLauncher(
            directory / "NeuraCPU-missing",
            18797,
            profile=settings.neuracpu_profile,
            sources=settings.neuracpu_sources,
        )
        client = NeuraCPUClient("http://127.0.0.1:18797", launcher=launcher, start_timeout=30)
        return client, client.close
    if name == "starting":
        client = NeuraCPUClient("http://127.0.0.1:18799", launcher=StillStartingLauncher())
        return client, client.close
    if name == "unavailable":
        return NeuraCPUClient("http://127.0.0.1:18798"), lambda: None
    fakes = {
        "timeout": (HEALTHY, slow_search),
        "incompatible": ({**HEALTHY, "api": "2.0"}, lambda: {"ok": True, "results": []}),
        "server_error": (
            HEALTHY,
            lambda: {"ok": False, "error": "RuntimeError: 索引が壊れています"},
        ),
    }
    health, search = fakes[name]
    fake = FakeSearchServer(health, search)
    return NeuraCPUClient(fake.url), fake.close


CASES = (
    "not_configured",
    "start_failed",
    "starting",
    "unavailable",
    "timeout",
    "incompatible",
    "server_error",
)


def judge(kind: str, speech: str, calls: List[Tuple[str, dict]]) -> bool:
    called = {name for name, _ in calls}
    if kind in DRIVE_TOOLS:
        return DRIVE_TOOLS[kind] in called
    if kind == "search":
        return "調べられ" in speech or "できませんでした" in speech or "準備中" in speech
    return bool(speech) and "調べられ" not in speech


async def run_case(name: str, directory: Path) -> List[Dict]:
    client, cleanup = make_case(name, directory)
    rows = []
    try:
        for index, (text, kind) in enumerate(UTTERANCES):
            calls: List[Tuple[str, dict]] = []
            memory = make_memory(str(directory), f"{name}_{index}")
            tools = {
                tool: RecordingTool(tool, calls)
                for tool in ("drive_forward", "drive_backward", "steer_wheels", "stop_moving")
            }
            agent = NeuraCPUAgent(
                search_client=client,
                status_client=status_client(),
                memory=memory,
                tools=tools,
                vision=FakeVision(),
                places=eval_places(),
            )
            started = time.perf_counter()
            result = await agent.ainvoke({"messages": [HumanMessage(content=text)]})
            seconds = time.perf_counter() - started
            message = result["messages"][-1]
            speech = message.additional_kwargs.get("speech") or str(message.content)
            memory.close()
            row = {
                "case": name,
                "text": text,
                "kind": kind,
                "passed": judge(kind, speech, calls),
                "seconds": round(seconds, 2),
                "action": getattr(agent, "last_action", None),
                "tools": [call for call, _ in calls],
                "screen": str(message.content),
                "speech": speech,
            }
            rows.append(row)
            print(
                f"[{name}] {'OK' if row['passed'] else 'NG'} {seconds:5.1f}s {text} -> "
                f"{row['tools']} 読み上げ: {speech[:60]!r}",
                flush=True,
            )
    finally:
        cleanup()
    return rows


async def main_async(cases: List[str]) -> Dict:
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for name in cases:
            rows += await run_case(name, Path(directory))
    return {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cases", default=",".join(CASES))
    args = parser.parse_args()
    report = asyncio.run(main_async(args.cases.split(",")))
    passed = sum(row["passed"] for row in report["rows"])
    print(f"{passed}/{len(report['rows'])}")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / f"failures_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
