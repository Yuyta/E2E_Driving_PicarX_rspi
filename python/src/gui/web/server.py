"""PiCar-X Control Center（ブラウザで開く MLOps / Physical AI の操作画面）

標準ライブラリの HTTP サーバーだけで動く。外部のライブラリと CDN は使わない。

安全のための決まり:
- 127.0.0.1 だけで待ち受ける（同じ PC のブラウザからしか開けない）
- 起動ごとに作る合言葉（トークン）がない要求は断る。他のサイトのページから、車体を動かす
  ツールを起動させないため。Host ヘッダーも確かめる（DNS リバインディング対策）
- 車体が動くツールは、要求に `confirm_moves_car: true` がなければ起動しない
- 車体が動くジョブを止める時は、先に Pi の自律走行と走行を止めてから、プロセスを止める

使い方:
    uv run python -m src.gui.web             # 既定のブラウザで開く
    uv run python -m src.gui.web --no-browser --port 8765
"""

import argparse
import base64
import json
import math
import mimetypes
import os
import re
import secrets
import shlex
import sys
import threading
import time
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from src import i18n, local_settings
from src.e2e.registry import lineage, stages
from src.e2e.registry.body import calibration_note
from src.e2e.registry.probe import parts_note
from src.e2e.training.provenance import git_state
from src.facts.overview import Overview
from src.gui import components, machines
from src.gui.web.jobs import JobManager
from src.metrics import turn_timing
from src.operator_chat import history as chat_history
from src.operator_chat.english import language_of
from src.operator_chat.language import answering_in
from src.operator_chat.stop import stopped_reply, wants_stop
from src.workflows import PATH_ARGS, PHASES, WORKFLOWS, WORKFLOWS_BY_ID

PYTHON_DIR = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_PORT = 8765
MAX_BODY = 64 * 1024
SESSION_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
VERSION_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
FRAME_DIRS = ("data/raw", "data/processed")
ROBOT_TIMEOUT_SEC = 1.5
# フォルダの選択の画面に出さないもの（隠しファイル、ツールの作業用のフォルダ）
BROWSE_HIDDEN = {"__pycache__", "node_modules", "target", "build", "dist-info"}
BROWSE_LIMIT = 1000
# 地図の描き直し: 舵の中心のずれの補正の上限と、覚えておく結果の数
MAX_DRIFT_DPS = 90.0
MAP_CACHE_SIZE = 16
# 統合チャットで選べる AI（id は src/operator_chat/chat.py の CLOUD と LOCAL）
CHAT_MODELS = (
    {"id": "gemini", "label": "Gemini Flash-Lite"},
    {"id": "local", "label": "NeuraCPU"},
)
CHAT_MAX_TEXT = 500
# 答えを待っている質問の経過（画面が質問ごとに決める id で引く）。覚えておく数の上限
CHAT_PROGRESS_LIMIT = 32
CHAT_LOADING = "チャットの準備をしています"


def _png_data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _map_view(grid_map) -> Dict[str, Any]:
    from src.e2e.mapping import picture

    view = picture.panels(grid_map)
    for panel in view["panels"]:
        for item in (panel, *panel["legend"]):
            item["image"] = _png_data_url(item.pop("png"))
    return view


def _robot_client():
    from src.picarx_client.client import PicarxClient

    return PicarxClient(timeout=ROBOT_TIMEOUT_SEC)


def stop_car() -> str:
    """Pi の自律走行と走行を止める。止められなかった時は理由を返す（例外は出さない）"""
    notes = []
    try:
        client = _robot_client()
    except Exception as exc:  # 設定の読み込みの失敗など
        return f"車体に接続できません: {exc}"
    for name, call in (
        ("自律走行の停止", lambda: client.autopilot_stop_sync(intervention=True)),
        ("走行の停止", client.stop_sync),
    ):
        try:
            call()
            notes.append(f"{name}: 送信")
        except Exception as exc:
            notes.append(f"{name}: 失敗 ({type(exc).__name__})")
    return ", ".join(notes)


def _chat_input(body: Dict[str, Any]) -> Tuple[str, str]:
    text = str(body.get("text") or "").strip()
    if not text or len(text) > CHAT_MAX_TEXT:
        raise ValueError(f"質問は1〜{CHAT_MAX_TEXT}文字で入力してください")
    model = body.get("model")
    if model not in [choice["id"] for choice in CHAT_MODELS]:
        raise ValueError("AI の選択が正しくありません")
    return text, model


class App:
    """画面から呼ぶ処理。HTTP の扱いと分けてテストできるようにする"""

    def __init__(
        self,
        base: Path = PYTHON_DIR,
        token: Optional[str] = None,
        jobs: Optional[JobManager] = None,
        robot: Callable[[], Any] = _robot_client,
        local: Optional[local_settings.LocalSettings] = None,
    ):
        self.base = Path(base)
        self.local = local or local_settings.LocalSettings()
        self.token = token or secrets.token_urlsafe(24)
        self.jobs = jobs or JobManager(self.base, self.base / "data" / "jobs", stop_car=stop_car)
        self._robot_factory = robot
        self._robot = None
        self._robot_lock = threading.Lock()
        self._overview = Overview(self.base)
        self._chat = None
        self._chat_lock = threading.Lock()
        self.chats = chat_history.ChatHistory(self.base / "data" / "chats")
        self._progress: Dict[str, Dict[str, Any]] = {}
        self._progress_lock = threading.Lock()
        self._map_cache: Dict[Tuple, Tuple[Tuple, Dict[str, Any]]] = {}
        self._map_lock = threading.Lock()

    # ---------------------------------------------------------------- catalog

    def catalog(self, fresh: bool = False) -> Dict[str, Any]:
        return self._overview.read(fresh)

    def components(self) -> Dict[str, Any]:
        """「構成」画面: 部品の一覧と、部品ごとの版（Pi の状態は /api/robot/status で別に読む）"""
        return components.view(self.catalog()["summary"], git_state(self.base))

    def set_stage(self, version: str, body: Dict[str, Any]) -> Dict[str, Any]:
        result = stages.set_stage(
            self.base / "models", version, str(body.get("stage")), str(body.get("note") or "")
        )
        self._overview.forget()
        return result

    def verify(self, version: str) -> Dict[str, Any]:
        models = {m["version"]: m for m in lineage.collect_models(self.base / "models")}
        if version not in models:
            raise KeyError(version)
        roots = [self.base / d for d in FRAME_DIRS]
        return {"version": version, "sessions": lineage.verify_model_data(models[version], roots)}

    # ---------------------------------------------------------------- workflows / jobs

    def workflows(self, machine_id: Optional[str] = None):
        """道具の一覧。機体を選ぶと、使えない理由（why_not）と、その機体での引数にする"""
        machine = machines.find(machine_id) if machine_id else None
        connected = machines.listing()["connected"] if machine else ""
        return [
            {
                "id": w.key,
                "title": w.title,
                "description": w.description,
                "module": w.module,
                "phase": w.phase,
                "moves_car": w.moves_car,
                "arguments": w.arguments,
                "examples": [list(e) for e in w.examples],
                "confirm": w.confirm,
                "kind": w.kind,
                "why_not": None,
                **(machines.for_machine(w, machine, connected) if machine else {}),
            }
            for w in WORKFLOWS
        ]

    @staticmethod
    def path_args():
        return {flag: asdict(arg) for flag, arg in PATH_ARGS.items()}

    def browse(self, relative: str) -> Dict[str, Any]:
        """引数のフォルダやファイルを選ぶための一覧。プロジェクト（python/）の中だけを見せる"""
        base = self.base.resolve()
        target = (base / (relative or ".")).resolve()
        if target != base and base not in target.parents:
            raise PermissionError("プロジェクトの外のフォルダは開けません")
        # まだないパス（これから作る出力先など）は、あるところまで上がって開く
        while target != base and not target.is_dir():
            target = target.parent
        dirs, files = [], []
        for entry in sorted(target.iterdir(), key=lambda e: e.name.lower()):
            if entry.name.startswith(".") or entry.name in BROWSE_HIDDEN:
                continue
            if entry.is_dir():
                dirs.append(entry.name)
            elif entry.is_file():
                files.append({"name": entry.name, "size": entry.stat().st_size})
        path = target.relative_to(base).as_posix()
        return {
            "path": "" if path == "." else path,
            "dirs": dirs[:BROWSE_LIMIT],
            "files": files[:BROWSE_LIMIT],
            "truncated": len(dirs) > BROWSE_LIMIT or len(files) > BROWSE_LIMIT,
        }

    @staticmethod
    def phases():
        return [{**asdict(phase), "icon": phase.icon} for phase in PHASES]

    def start_job(self, body: Dict[str, Any]) -> Dict[str, Any]:
        workflow = WORKFLOWS_BY_ID.get(str(body.get("workflow")))
        if workflow is None:
            raise ValueError("ツールがありません")
        try:
            args = shlex.split(str(body.get("args", workflow.arguments)), posix=True)
        except ValueError as exc:
            raise ValueError(f"引数を読めません: {exc}") from exc
        workflow = machines.prepared(workflow, body.get("machine"), args)
        if workflow.moves_car and body.get("confirm_moves_car") is not True:
            raise PermissionError("車体が動くツールです。周囲の安全を確認してから起動してください")
        if workflow.confirm and body.get("confirmed") is not True:
            raise PermissionError(workflow.confirm)
        job = self.jobs.start(workflow, args)
        self._overview.forget()
        return job.public()

    # ---------------------------------------------------------------- robot

    def robot(self):
        """Pi のクライアントを使い回す（状態の確認のたびに接続を作り直さない）"""
        with self._robot_lock:
            if self._robot is None:
                self._robot = self._robot_factory()
            return self._robot

    def robot_status(self) -> Dict[str, Any]:
        try:
            status = self.robot().get_status_sync()
        except Exception as exc:
            return {"online": False, "error": type(exc).__name__}
        data = status.model_dump() if hasattr(status, "model_dump") else dict(status)
        notes = (calibration_note(getattr(status, "calibration", None)), parts_note(status))
        note = "\n".join(filter(None, notes)) or None
        return {"online": True, "status": data, "calibration_note": note}

    # ---------------------------------------------------------------- 統合チャット

    def _status_or_none(self):
        try:
            return self.robot().get_status_sync()
        except Exception:  # 車体の電源が入っていない時など
            return None

    def operator_chat(self):
        """会話の AI は読み込みに数秒かかるので、使う時に用意する"""
        with self._chat_lock:
            if self._chat is None:
                from src.operator_chat.chat import OperatorChat

                self._chat = OperatorChat(
                    catalog=self.catalog,
                    jobs=lambda: [job.public() for job in self.jobs.list()],
                    status=self._status_or_none,
                    stop=self.emergency_stop,
                )
            return self._chat

    def chat_models(self) -> Dict[str, Any]:
        """チャットの欄を開いた時に呼ぶ。選べる AI を返し、裏で読み込みを始める"""
        threading.Thread(target=self.operator_chat, daemon=True).start()
        has_key = bool(os.environ.get("GEMINI_API_KEY"))
        return {"models": CHAT_MODELS, "default": "gemini" if has_key else "local"}

    def warm_chat(self, body: Dict[str, Any], screen: str = i18n.JAPANESE) -> Dict[str, Any]:
        """PC の中の AI を選んでいる時に画面が呼ぶ。裏でモデルと指示を先に読む（待たせない）"""
        if body.get("model") != "local":
            return {"warming": False}
        threading.Thread(target=lambda: self.operator_chat().warm_up(screen), daemon=True).start()
        return {"warming": True}

    def chat_progress(self, turn: str) -> Dict[str, Any]:
        """答えを待っている質問の、今していること。終わった質問と知らない id は stage が None"""
        with self._progress_lock:
            found = self._progress.get(turn)
            if found is None:
                return {"stage": None}
            return {"stage": found["stage"], "since": round(time.monotonic() - found["at"], 1)}

    def _report(self, turn: Optional[str], stage: str) -> None:
        if not turn:
            return
        with self._progress_lock:
            if turn not in self._progress and len(self._progress) >= CHAT_PROGRESS_LIMIT:
                self._progress.pop(next(iter(self._progress)))
            self._progress[turn] = {"stage": stage, "at": time.monotonic()}

    def chat(self, body: Dict[str, Any], screen: str = i18n.JAPANESE) -> Dict[str, Any]:
        """質問に答え、履歴に残す。`chat` は会話の id（画面が決める。新しい id なら新しい会話）。
        `turn` は質問の id（あれば、答えを待つ間の経過を /api/chat/progress/<turn> で返す）。
        答えは質問の言葉で返し、短くて決まらない時は画面の言葉 `screen` にする
        """
        text, model = _chat_input(body)
        chat_id, asked_at = body.get("chat"), chat_history.now()
        turn = body.get("turn")
        if turn is not None and not (isinstance(turn, str) and SESSION_ID.match(turn)):
            raise ValueError("質問の id が正しくありません")
        timing = turn_timing.TurnTiming("text", surface="operator")
        box = turn_timing.track_route()
        try:
            reply = self._chat_reply(text, model, chat_id, turn, screen)
        finally:
            with self._progress_lock:
                self._progress.pop(turn, None)
        timing.kind, timing.model = reply["kind"], reply.get("model")
        timing.ok = reply["kind"] != "error"
        timing.llm = box.llm
        timing.mark(turn_timing.REPLY_READY)
        try:
            turn_timing.save(timing)  # 質問の内容は残さない
        except OSError:
            pass
        try:
            self.chats.add(chat_id, asked_at, text, reply)
        except (OSError, ValueError):  # 残せなくても、答え（特に停止の結果）は返す
            reply = {**reply, "saved": False}
        return reply

    def _chat_reply(
        self, text: str, model: str, chat_id, turn: Optional[str], screen: str
    ) -> Dict[str, Any]:
        if wants_stop(text):
            stopped = self.emergency_stop()
            with answering_in(language_of(text, screen)):
                return stopped_reply(stopped)
        if self._chat is None:  # 最初の質問だけ、読み込みに数秒かかる
            self._report(turn, CHAT_LOADING)
        try:
            history = chat_history.messages(self.chats.get(chat_id))
            return self.operator_chat().ask(
                text, history, model, lambda stage: self._report(turn, stage), screen
            )
        except RuntimeError as exc:  # Gemini も NeuraCPU も答えられない
            return {"kind": "error", "answer": str(exc), "sources": [], "local_only": True}

    def emergency_stop(self) -> Dict[str, Any]:
        """緊急停止。動いているジョブがあれば、それも止める"""
        result: Dict[str, Any] = {}
        try:
            self.robot().emergency_stop_sync()
            result["robot"] = "緊急停止を送信しました"
            result["ok"] = True
        except Exception as exc:
            result["robot"] = f"送信できません ({type(exc).__name__})"
            result["ok"] = False
        stopped = []
        for job in self.jobs.running_car_jobs():
            self.jobs.stop(job.id)
            stopped.append(job.id)
        result["stopped_jobs"] = stopped
        return result

    def reset_emergency_stop(self) -> Dict[str, Any]:
        try:
            self.robot().reset_emergency_stop_sync()
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": type(exc).__name__}

    # ---------------------------------------------------------------- settings

    def settings(self) -> Dict[str, Any]:
        """PC ごとの設定。秘密の値は返さない（設定済みか、どこにあるかだけ）"""
        return self.local.describe()

    def update_settings(self, body: Dict[str, Any]) -> Dict[str, Any]:
        changed = self.local.update(body.get("values"))
        self._after_settings_change()
        return {"changed": changed, **self.local.describe()}

    def migrate_secrets(self) -> Dict[str, Any]:
        moved = self.local.migrate_plain_secrets()
        return {"moved": moved, **self.local.describe()}

    def _after_settings_change(self) -> None:
        """接続先やトークンが変わったので、Pi のクライアントを作り直す"""
        try:
            from src.config import reload_settings

            reload_settings()
        except Exception:  # 読み直せなくても、次に起動するツールには環境変数で渡る
            pass
        with self._robot_lock:
            self._robot = None

    # ---------------------------------------------------------------- maps

    def run_map(self, run_id: str, drift_dps: float = 0.0, corrections: bool = True):
        """走行の記録から描き直した地図（PNG の data URL）と、その集計"""
        if not SESSION_ID.match(run_id):
            raise ValueError("走行 ID が正しくありません")
        if not math.isfinite(drift_dps) or abs(drift_dps) > MAX_DRIFT_DPS:
            raise ValueError(f"ずれの補正は ±{MAX_DRIFT_DPS:g}°/秒 までです")
        run_dir = self.base / "data" / "runs" / run_id
        if not (run_dir / "cycles.jsonl").is_file():
            raise KeyError(run_id)
        sources = [
            run_dir / "cycles.jsonl",
            run_dir / "run.json",
            run_dir / "interventions.jsonl",
            self.base / "data" / "interventions" / run_id / "labels.jsonl",
            self.base / "configs" / "motion.toml",
        ]
        stamp = tuple(p.stat().st_mtime_ns if p.is_file() else 0 for p in sources)
        key = (run_id, round(drift_dps, 2), corrections)
        with self._map_lock:
            cached = self._map_cache.get(key)
            if cached and cached[0] == stamp:
                return cached[1]
        from src.e2e.mapping import replay

        grid_map, summary = replay.replay_run(run_dir, drift_dps, corrections)
        result = {
            "run_id": run_id,
            "drift_dps": drift_dps,
            "corrections": corrections,
            "summary": asdict(summary),
            "calibration": {
                "cm_s_per_unit": round(grid_map.speed_scale * 100, 4),
                "wheelbase_cm": round(grid_map.wheelbase * 100, 2),
            },
            **_map_view(grid_map),
        }
        with self._map_lock:
            if len(self._map_cache) >= MAP_CACHE_SIZE:
                self._map_cache.pop(next(iter(self._map_cache)))
            self._map_cache[key] = (stamp, result)
        return result

    def maps(self) -> list:
        """保存した地図（data/maps/*.npz）の一覧"""
        root = self.base / "data" / "maps"
        if not root.is_dir():
            return []
        rows = []
        for path in sorted(root.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True):
            if VERSION_ID.match(path.stem):
                stat = path.stat()
                rows.append(
                    {
                        "name": path.stem,
                        "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)),
                        "bytes": stat.st_size,
                    }
                )
        return rows

    def saved_map(self, name: str) -> Dict[str, Any]:
        if not VERSION_ID.match(name):
            raise ValueError("地図の名前が正しくありません")
        path = self.base / "data" / "maps" / f"{name}.npz"
        if not path.is_file():
            raise KeyError(name)
        from src.e2e.mapping.occupancy_grid import OccupancyGridMap

        grid_map = OccupancyGridMap.load(path)
        return {
            "name": name,
            "size_m": round(grid_map.width * grid_map.cell_size, 2),
            "explored": round(grid_map.get_explored_ratio(), 4),
            "path_points": len(grid_map.path),
            **_map_view(grid_map),
        }

    # ---------------------------------------------------------------- frames

    def frame_path(self, session_id: str, index: int) -> Optional[Path]:
        if not SESSION_ID.match(session_id) or index < 0:
            return None
        for root in FRAME_DIRS:
            path = self.base / root / session_id / "images" / f"frame_{index:06d}.jpg"
            if path.is_file():
                return path
        return None


class Handler(BaseHTTPRequestHandler):
    app: App
    port: int
    server_version = "PiCarXControlCenter/1"

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler の名前
        if os.environ.get("PICARX_WEB_LOG"):
            super().log_message(format, *args)

    # ---------------------------------------------------------------- helpers

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        return host in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def _token_ok(self, query: Dict[str, Any]) -> bool:
        given = self.headers.get("X-PicarX-Token") or (query.get("token") or [""])[0]
        return secrets.compare_digest(given, self.app.token)

    def _send(self, status: int, body: bytes, content_type: str, extra=None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _language(self) -> str:
        """画面を開いた時の言語。別の画面で切り替えても、開いている画面の言葉を混ぜない"""
        given = self.headers.get("X-PicarX-Language")
        return given if given in i18n.LANGUAGES else i18n.language()

    def _json(self, status: int, data: Any, translate: bool = True) -> None:
        if translate:
            data = i18n.translated(data, self._language())
        body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _read_raw(self) -> Optional[bytes]:
        """本文を先に読み切る（読まずに断ると、Windows では接続が切れて理由が届かない）"""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self.close_connection = True
            return None
        return self.rfile.read(length) if length else b""

    def _body(self) -> Dict[str, Any]:
        raw = getattr(self, "_raw", b"")
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON のオブジェクトを送ってください")
        return data

    # ---------------------------------------------------------------- routing

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        if method == "POST":
            raw = self._read_raw()
            if raw is None:
                self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "要求が大きすぎます")
                return
            self._raw = raw
        if not self._host_ok():
            self._error(HTTPStatus.FORBIDDEN, "Host が違います")
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        path = url.path
        if method == "GET" and not path.startswith("/api/"):
            self._static(path)
            return
        if not self._token_ok(query):
            self._error(HTTPStatus.UNAUTHORIZED, "トークンが違います。画面を開き直してください")
            return
        if method == "POST" and self.headers.get("Content-Type", "").split(";")[0] != (
            "application/json"
        ):
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "application/json で送ってください")
            return
        try:
            self._route(method, path, query)
        except KeyError as exc:
            self._error(HTTPStatus.NOT_FOUND, f"見つかりません: {exc}")
        except PermissionError as exc:
            self._error(HTTPStatus.CONFLICT, str(exc))
        except (ValueError, stages.StageError) as exc:  # JSON の誤りと設定の値の誤りも含む
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # 画面に理由を出し、サーバーは止めない
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def _route(self, method: str, path: str, query) -> None:
        app = self.app
        parts = [p for p in path.split("/") if p][1:]  # "api" を除く
        if method == "GET":
            if parts == ["catalog"]:
                return self._json(200, app.catalog(fresh="fresh" in query))
            if parts == ["components"]:
                return self._json(200, app.components())
            if parts == ["workflows"]:
                return self._json(200, app.workflows((query.get("machine") or [None])[0]))
            if parts == ["machines"]:
                return self._json(200, machines.listing())
            if len(parts) == 2 and parts[0] == "machines":
                return self._json(200, machines.detail(parts[1]))
            if len(parts) == 3 and parts[0] == "machines" and parts[2] == "causes":
                symptom = (query.get("symptom") or [""])[0]
                return self._json(200, machines.diagnose(parts[1], symptom))
            if parts == ["phases"]:
                return self._json(200, app.phases())
            if parts == ["path_args"]:
                return self._json(200, app.path_args())
            if parts == ["browse"]:
                return self._json(200, app.browse((query.get("path") or [""])[0]))
            if parts == ["jobs"]:
                return self._json(200, [j.public() for j in app.jobs.list()])
            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "log":
                since = int((query.get("since") or ["0"])[0])
                return self._json(200, app.jobs.lines(parts[1], since))
            if parts == ["robot", "status"]:
                return self._json(200, app.robot_status())
            if parts == ["settings"]:
                return self._json(200, app.settings())
            if parts == ["chat"]:
                return self._json(200, app.chat_models())
            if len(parts) == 3 and parts[:2] == ["chat", "progress"]:
                return self._json(200, app.chat_progress(parts[2]))
            if parts == ["chats"]:
                return self._json(200, app.chats.list(), translate=False)
            if len(parts) == 2 and parts[0] == "chats":
                found = app.chats.get(parts[1])
                if found is None:
                    raise KeyError("チャット")
                return self._json(200, found, translate=False)
            if len(parts) == 3 and parts[0] == "runs" and parts[2] == "map":
                drift = float((query.get("drift") or ["0"])[0])
                corrections = (query.get("corrections") or ["1"])[0] != "0"
                return self._json(200, app.run_map(parts[1], drift, corrections))
            if parts == ["maps"]:
                return self._json(200, app.maps())
            if len(parts) == 2 and parts[0] == "maps":
                return self._json(200, app.saved_map(parts[1]))
            if len(parts) == 4 and parts[0] == "sessions" and parts[2] == "frames":
                frame = app.frame_path(parts[1], int(parts[3].removesuffix(".jpg")))
                if frame is None:
                    raise KeyError("frame")
                return self._send(
                    200, frame.read_bytes(), "image/jpeg", {"Cache-Control": "private, max-age=600"}
                )
        if method == "POST":
            body = self._body()
            if len(parts) == 3 and parts[0] == "models" and parts[2] == "stage":
                self._version(parts[1])
                return self._json(200, app.set_stage(parts[1], body))
            if len(parts) == 3 and parts[0] == "models" and parts[2] == "verify":
                self._version(parts[1])
                return self._json(200, app.verify(parts[1]))
            if parts == ["jobs"]:
                return self._json(201, app.start_job(body))
            if len(parts) == 3 and parts[0] == "machines" and parts[2] == "causes":
                return self._json(200, machines.record_cause(parts[1], body))
            if parts == ["chat"]:
                return self._json(200, app.chat(body, self._language()), translate=False)
            if parts == ["chat", "warm"]:
                return self._json(200, app.warm_chat(body, self._language()))
            if len(parts) == 3 and parts[0] == "chats" and parts[2] == "delete":
                app.chats.delete(parts[1])
                return self._json(200, {"ok": True})
            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "stop":
                if app.jobs.get(parts[1]) is None:
                    raise KeyError(parts[1])
                return self._json(200, app.jobs.stop(parts[1]).public())
            if parts == ["robot", "emergency_stop"]:
                return self._json(200, app.emergency_stop())
            if parts == ["robot", "emergency_stop", "reset"]:
                return self._json(200, app.reset_emergency_stop())
            if parts == ["language"]:
                chosen = i18n.set_language(str(body.get("language")))
                return self._json(200, {"language": chosen})
            if parts == ["settings"]:
                return self._json(200, app.update_settings(body))
            if parts == ["settings", "migrate_secrets"]:
                return self._json(200, app.migrate_secrets())
        raise KeyError(path)

    @staticmethod
    def _version(version: str) -> None:
        if not VERSION_ID.match(version):
            raise ValueError("版の名前が正しくありません")

    def _static(self, path: str) -> None:
        if path in ("", "/"):
            path = "/index.html"
        if path == "/texts.js":
            texts = i18n.catalog("web") if i18n.refresh() != i18n.JAPANESE else {}
            script = f"const TEXTS = {json.dumps(texts, ensure_ascii=False)};"
            self._send(200, script.encode("utf-8"), "text/javascript; charset=utf-8")
            return
        target = (STATIC_DIR / path.lstrip("/")).resolve()
        if STATIC_DIR.resolve() not in target.parents or not target.is_file():
            self._error(HTTPStatus.NOT_FOUND, "見つかりません")
            return
        body = target.read_bytes()
        if target.name == "index.html":
            body = body.replace(b"__PICARX_TOKEN__", self.app.token.encode("ascii"))
            body = body.replace(b"__PICARX_LANGUAGE__", i18n.refresh().encode("ascii"))
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type.endswith("javascript"):
            content_type += "; charset=utf-8"
        csp = (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        )
        self._send(200, body, content_type, {"Content-Security-Policy": csp})


def make_server(app: App, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app, "port": port})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    actual = server.server_address[1]
    handler.port = actual
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="PiCar-X Control Center (browser UI)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="0 picks a free port")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser")
    args = parser.parse_args(argv)

    os.chdir(PYTHON_DIR)
    # PC ごとの設定（python/.env と資格情報の保管庫）を読み、ジョブへ環境変数で渡す
    local_settings.load()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    app = App()
    try:
        server = make_server(app, args.port)
    except OSError:
        server = make_server(app, 0)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"PiCar-X Control Center: {url}  (Ctrl+C で終了)")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("終了します。動いている車体のジョブを止めます…")
        for job in app.jobs.running_car_jobs():
            app.jobs.stop(job.id)
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
