"""会話に使う Ollama のモデルの準備（移行期間の処理）。

NeuraCPU の GGUF を読んで Ollama へ登録する処理は、本来は NeuraCPU が持つ。
NeuraCPU が登録のコマンドを用意したら、ここはそれを呼ぶか利用者へ案内する形に替え、
GGUF のパス（NEURACPU_ROOT と NEURACPU_GGUF）を読む部分を消す（NEURACPU_INTEGRATION_PLAN.md の手順4）。
検索の HTTP クライアント（client.py）と起動（launcher.py）はこのファイルに依存しない。
"""

import subprocess
import sys
from pathlib import Path
from typing import Optional

import httpx

from src.config import PROJECT_ROOT, settings

# 会話の間にモデルを手放さない。10分で手放すと、次の発話で読み込み直しと全部の読み直しになった
NEURACPU_KEEP_ALIVE = "30m"
MODELFILE = PROJECT_ROOT / "python" / "data" / "neuracpu" / "Modelfile"


def ensure_ollama_model(
    name: Optional[str] = None, gguf: Optional[Path] = None, run=subprocess.run
) -> bool:
    """会話に使うモデルが Ollama になければ、NeuraCPU の GGUF から登録する。

    ダウンロードはしない（NeuraCPU のフォルダにある GGUF を Ollama の保存先へ写す）。
    登録できた、またはすでにあれば True。
    """
    name = name or settings.neuracpu_model
    try:
        tags = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return False
    names = {m.get("name", "") for m in tags.get("models", [])}
    if name in names or f"{name}:latest" in names:
        return True
    gguf = Path(gguf or Path(settings.neuracpu_root) / settings.neuracpu_gguf)
    if not gguf.exists():
        return False
    MODELFILE.parent.mkdir(parents=True, exist_ok=True)
    MODELFILE.write_text(f"FROM {gguf.as_posix()}\n", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    result = run(
        ["ollama", "create", name, "-f", str(MODELFILE)],
        capture_output=True,
        timeout=600,
        creationflags=flags,
    )
    return result.returncode == 0


def preload_models() -> None:
    """判断と知識のモデルを、会話の前にメモリへ読み込んでおく（初回の数秒の待ちを避ける）。

    Agent と同じ設定の LLM で、Agent と同じ固定の指示を付けて呼ぶ。読み込みだけの API で呼ぶと、
    後の会話の呼び出しと設定が食い違い、Ollama が読み込み直すことがあった（2026-11-25 のログで確認）。
    """
    from src.agents.neuracpu_agent import warm_up_models

    warm_up_models()
