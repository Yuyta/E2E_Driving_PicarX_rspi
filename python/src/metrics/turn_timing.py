"""会話1回ごとの応答時間を測る。M2 の完了条件「相づちと本回答の開始までの目標」を決めるため。

時刻は、入力が終わった時（送信、押して話すボタンを離した時、自動で送った時は話し終わった時）からの
秒数で記録する。
「流れ始め」は、Pi が最初の文を音声にして再生キューへ入れた時刻で、実際の再生開始に近い。

会話の内容は保存しない。保存先は git の追跡外の `python/data/turn_timings/`。
"""

import json
import os
import threading
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

TIMINGS_ENV = "PICARX_TIMINGS_FILE"
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "turn_timings" / "timings.jsonl"

# 印の名前。表示と集計で使う
ACK_AUDIO = "ack_audio"  # 相づちが流れ始めた
STOPPED = "stopped"  # 停止指令が Pi に届いた
REPLY_READY = "reply_ready"  # 返事の文章ができた
REPLY_AUDIO = "reply_audio"  # 返事が流れ始めた

_write_lock = threading.Lock()


class RouteBox:
    """1つのターンで Agent が通った道を受け取る箱"""

    def __init__(self):
        self.value: Optional[str] = None
        # 1つの判定器（agents/intent_judge.py）が決めた種類と、1番と2番の点数の差。
        # 返事には使わず、規則の道（value）と比べるためだけに残す。発言の文は残さない
        self.intent: Optional[str] = None
        self.intent_margin: Optional[float] = None
        # PC の中の LLM を呼ぶたびの、読む時間と書く時間（report_llm）
        self.llm: List[Dict[str, Any]] = []


# 会話の画面はターンを並行して進める（答えを待つ間に次の質問ができる）。道を Agent の
# 1つの値から読むと、後から始まったターンが前のターンの道を消した（2026-12-13 の実機）。
# 箱は ContextVar に置く。子のタスク（asyncio.wait_for など）も同じ箱を書き換えられる
_turn_route: ContextVar[Optional[RouteBox]] = ContextVar("turn_route", default=None)


def track_route() -> RouteBox:
    """今のタスクと、そこから始まるタスクで報告される道を受け取る箱を用意する"""
    box = RouteBox()
    _turn_route.set(box)
    return box


def report_intent(label: Optional[str], margin: Optional[float]) -> None:
    """判定器が決めた種類を、今のターンの箱へ入れる（箱がなければ何もしない）"""
    box = _turn_route.get()
    if box is not None:
        box.intent, box.intent_margin = label, margin


def report_route(route: Optional[str]) -> None:
    """Agent が通った道を、今のターンの箱へ入れる（箱がなければ何もしない）"""
    box = _turn_route.get()
    if box is not None:
        box.value = route


def report_llm(step: str, metadata: Optional[Dict[str, Any]]) -> None:
    """Ollama の返事に付く時間を、今のターンの箱へ足す（箱か時間がなければ何もしない）。

    待ち時間のうち、モデルの読み込み、指示と根拠を読む時間、答えを書く時間のどれが長いかを
    見るため。中身の文は残さない。read_tokens は、前の回と同じ先頭（読み直さない分）も数える
    """
    box = _turn_route.get()
    if box is None or not metadata or metadata.get("prompt_eval_duration") is None:
        return

    def seconds(name: str) -> float:
        return round((metadata.get(name) or 0) / 1e9, 2)

    box.llm.append(
        {
            "step": step,
            "load_sec": seconds("load_duration"),
            "read_tokens": metadata.get("prompt_eval_count"),
            "read_sec": seconds("prompt_eval_duration"),
            "write_tokens": metadata.get("eval_count"),
            "write_sec": seconds("eval_duration"),
        }
    )


class TurnTiming:
    def __init__(
        self,
        input_kind: str,
        started: Optional[float] = None,
        stt_sec: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        surface: str = "robot",
        sent: Optional[str] = None,
    ):
        self._clock = clock
        self.started = started if started is not None else clock()
        self.input_kind = input_kind  # text または voice
        self.surface = surface  # 会話の窓口。robot または operator（統合チャット）
        self.stt_sec = stt_sec
        # 声の送り方。auto（話し終わりを自動で見つけた）または button（離した、もう一度押した）
        self.sent = sent
        self.kind = "llm"  # llm、look、stop、speech_command
        self.model: Optional[str] = None
        # Agent がこのターンに通った道（NeuraCPU の Agent が report_route で報告する。
        # 例: direct:search_local）。同じモデルでも、走行の即答と資料の検索では
        # 時間が一桁違うので分けて集計する
        self.route: Optional[str] = None
        self.intent: Optional[str] = None
        self.intent_margin: Optional[float] = None
        self.llm: List[Dict[str, Any]] = []
        self.ok = True
        self.marks: Dict[str, float] = {}

    def mark(self, name: str) -> None:
        """最初の1回だけ記録する"""
        self.marks.setdefault(name, round(self._clock() - self.started, 3))

    def first_audio(self) -> Optional[float]:
        audio = [self.marks[name] for name in (ACK_AUDIO, REPLY_AUDIO) if name in self.marks]
        return min(audio) if audio else None

    def record(self) -> dict:
        return {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "input": self.input_kind,
            **({"sent": self.sent} if self.sent else {}),
            **({"surface": self.surface} if self.surface != "robot" else {}),
            "kind": self.kind,
            "model": self.model,
            "ok": self.ok,
            **({"route": self.route} if self.route else {}),
            **({"intent": self.intent, "intent_margin": self.intent_margin} if self.intent else {}),
            **({"llm": self.llm} if self.llm else {}),
            "stt_sec": self.stt_sec,
            "first_audio_sec": self.first_audio(),
            **{f"{name}_sec": value for name, value in self.marks.items()},
        }

    def summary(self) -> str:
        parts = []
        if self.stt_sec is not None:
            parts.append(f"文字起こし {self.stt_sec:.1f}秒")
        labels = (
            (ACK_AUDIO, "相づち"),
            (STOPPED, "停止"),
            (REPLY_READY, "返事の作成"),
            (REPLY_AUDIO, "返事の流れ始め"),
        )
        parts.extend(
            f"{label} {self.marks[name]:.1f}秒" for name, label in labels if name in self.marks
        )
        return "、".join(parts)


def timings_path() -> Path:
    return Path(os.getenv(TIMINGS_ENV) or DEFAULT_PATH)


def save(timing: TurnTiming, path: Optional[Path] = None) -> None:
    """1行の JSON として追記する。失敗は呼び出し元へ返す"""
    target = Path(path) if path is not None else timings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(timing.record(), ensure_ascii=False)
    with _write_lock, target.open("a", encoding="utf-8") as file:
        file.write(line + "\n")
