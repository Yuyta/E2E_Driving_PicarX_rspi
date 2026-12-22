"""NeuraCPU が定めるコマンド（`python -m neuracpu <コマンド>`）の呼び方。

約束は NeuraCPU の SPEC.md「4.3」:

    uv run --project <NeuraCPU の場所> --no-sync python -X utf8 -m neuracpu <コマンド> ...

PiCar-X が知るのは NeuraCPU の場所とこの形だけ。.venv や GGUF のパスは知らない。--no-sync なので、
起動の時に依存の入れ直しやネットワークへの接続はしない。
"""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

# 起動・登録に失敗した時に NeuraCPU が出す文言（呼び出し側はこれで利用者への案内を決める）
TOO_OLD = "No module named neuracpu.__main__"  # serve / ollama-register がない古い NeuraCPU
NOT_SYNCED = "NeuraCPU の依存が入っていません"  # NeuraCPU のフォルダで uv sync をしていない
UNKNOWN_COMMAND = "不明なコマンド"
UNKNOWN_OPTION = "argument --batch-threads"  # --batch-threads auto を知らない古い NeuraCPU

NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def find_uv() -> Optional[str]:
    return shutil.which("uv")


def neuracpu_command(root: Path, *args: str, uv: Optional[str] = None) -> Optional[List[str]]:
    """`python -m neuracpu <args>` を NeuraCPU の環境で動かすコマンド。uv がなければ None"""
    uv = uv or find_uv()
    if not uv:
        return None
    return [
        uv,
        "run",
        "--project",
        str(root),
        "--no-sync",
        "python",
        "-X",
        "utf8",
        "-m",
        "neuracpu",
        *args,
    ]


def child_env() -> Dict[str, str]:
    """NeuraCPU へ渡す環境変数。PiCar-X の仮想環境を指す VIRTUAL_ENV は外す（uv が警告を出す）"""
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    return env


def is_too_old(output: str) -> bool:
    """頼んだコマンドや設定がない、古い NeuraCPU の出力か"""
    return any(mark in output for mark in (TOO_OLD, UNKNOWN_COMMAND, UNKNOWN_OPTION))


def setup_problem(output: str, command: str) -> str:
    """コマンドの出力から、NeuraCPU の側の準備不足を見つけて案内の文にする。分からなければ空文字"""
    if is_too_old(output):
        return (
            f"NeuraCPU が古く、コマンド（python -m neuracpu {command}）がありません。"
            "NeuraCPU のリポジトリを新しくしてください"
        )
    if NOT_SYNCED in output:
        return "NeuraCPU の依存が入っていません。NeuraCPU のフォルダで uv sync を実行してください"
    return ""


def popen_options() -> dict:
    """止める時にプロセスの木ごと止められるように起動する"""
    if sys.platform == "win32":
        return {"creationflags": NO_WINDOW}
    return {"start_new_session": True}


def stop_process_tree(process: subprocess.Popen) -> None:
    """uv と、その子の検索サーバーをまとめて止める。

    Windows で uv だけを止めると、子の python が残ってポートを掴み続ける（NeuraCPU 側で
    2026-12-07 に確認）。そのため taskkill /T で木ごと止める。
    """
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
                creationflags=NO_WINDOW,
            )
            return
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            return
        except OSError:
            pass
    process.terminate()
