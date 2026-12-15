"""会話に使う Ollama のモデルの準備。

判断と資料の回答に使うモデル（NEURACPU_MODEL、既定 neuracpu-qwen2.5-3b）は NeuraCPU の GGUF から
Ollama へ登録したもの。GGUF は NeuraCPU が持つので、登録は NeuraCPU の登録コマンドに任せる
（NEURACPU_INTEGRATION_PLAN.md の手順4）:

    uv run --project <NeuraCPU> --no-sync python -X utf8 -m neuracpu ollama-register
        --model <NeuraCPU のモデルキー> --name <Ollama での名前> --ollama-url <Ollama の URL>

PiCar-X が持つのは、モデルキー（NEURACPU_MODEL_KEY、既定 qwen-3b）と Ollama での名前と URL だけで、
GGUF のパスや Modelfile は知らない。ダウンロードはしない。
検索の HTTP クライアント（client.py）と起動（launcher.py）はこのファイルに依存しない。
"""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx

from src.config import settings
from src.neuracpu import service_command

# 会話の間にモデルを手放さない。10分で手放すと、次の発話で読み込み直しと全部の読み直しになった
NEURACPU_KEEP_ALIVE = "30m"
# 登録は GGUF を Ollama の保存先へ写すので、数分かかることがある
REGISTER_TIMEOUT_SEC = 600


@dataclass
class RegisterResult:
    """登録の結果。status は NeuraCPU の登録コマンドの status に、PiCar-X 側の理由を足したもの"""

    ok: bool
    status: str  # exists / created / missing_model / ollama_unavailable / failed / no_uv / too_old
    message: str = ""

    def __bool__(self) -> bool:
        return self.ok


def model_exists(name: str, ollama_url: str) -> Optional[bool]:
    """Ollama にモデルがあるか。Ollama につながらなければ None"""
    try:
        tags = httpx.get(f"{ollama_url}/api/tags", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return None
    names = {m.get("name", "") for m in tags.get("models", [])}
    return name in names or f"{name}:latest" in names


def parse_register_output(returncode: int, stdout: str, stderr: str = "") -> RegisterResult:
    """登録コマンドの出力を読む。最後の行が JSON（{"ok", "status", "name", "message"}）"""
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except ValueError:
            break
        if isinstance(data, dict) and "status" in data:
            return RegisterResult(
                bool(data.get("ok")) and returncode == 0,
                str(data.get("status")),
                str(data.get("message", "")),
            )
        break
    text = f"{stdout}\n{stderr}"
    if service_command.TOO_OLD in text or service_command.UNKNOWN_COMMAND in text:
        return RegisterResult(
            False,
            "too_old",
            "NeuraCPU が古く、登録コマンド（python -m neuracpu ollama-register）がありません。"
            "NeuraCPU のリポジトリを新しくしてください",
        )
    if service_command.NOT_SYNCED in text:
        return RegisterResult(
            False,
            "failed",
            "NeuraCPU の依存が入っていません。NeuraCPU のフォルダで uv sync を実行してください",
        )
    tail = (stderr or stdout).strip().splitlines()[-1:] or [f"終了コード {returncode}"]
    return RegisterResult(False, "failed", f"NeuraCPU の登録コマンドが失敗しました: {tail[0]}")


def ensure_ollama_model(
    name: Optional[str] = None,
    model_key: Optional[str] = None,
    root: Optional[Path] = None,
    run=subprocess.run,
    uv: Optional[str] = None,
) -> RegisterResult:
    """会話に使うモデルが Ollama になければ、NeuraCPU の登録コマンドで登録する"""
    name = name or settings.neuracpu_model
    ollama_url = settings.ollama_base_url
    exists = model_exists(name, ollama_url)
    if exists is None:
        return RegisterResult(False, "ollama_unavailable", f"Ollama につながりません: {ollama_url}")
    if exists:
        return RegisterResult(True, "exists")
    root = Path(root or settings.neuracpu_root)
    if not root.is_dir():
        return RegisterResult(
            False,
            "failed",
            f"NeuraCPU のフォルダが見つかりません: {root}（NEURACPU_ROOT で場所を指定してください）",
        )
    command = service_command.neuracpu_command(
        root,
        "ollama-register",
        "--model",
        model_key or settings.neuracpu_model_key,
        "--name",
        name,
        "--ollama-url",
        ollama_url,
        uv=uv,
    )
    if command is None:
        return RegisterResult(
            False,
            "no_uv",
            f"uv が見つからないので、{name} を Ollama へ登録できません。"
            "uv を入れてから、もう一度 NeuraCPU を選んでください",
        )
    try:
        result = run(
            command,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=REGISTER_TIMEOUT_SEC,
            env=service_command.child_env(),
            creationflags=service_command.NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return RegisterResult(False, "failed", f"NeuraCPU の登録コマンドを実行できません: {error}")
    return parse_register_output(result.returncode, result.stdout or "", result.stderr or "")


def preload_models() -> None:
    """判断と知識のモデルを、会話の前にメモリへ読み込んでおく（初回の数秒の待ちを避ける）。

    Agent と同じ設定の LLM で、Agent と同じ固定の指示を付けて呼ぶ。読み込みだけの API で呼ぶと、
    後の会話の呼び出しと設定が食い違い、Ollama が読み込み直すことがあった（2026-11-25 のログで確認）。
    """
    from src.agents.neuracpu_agent import warm_up_models

    warm_up_models()
