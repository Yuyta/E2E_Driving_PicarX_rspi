"""NeuraCPU の検索サーバーを、この PC で必要な時に起動する（移行期間の起動方法）。

今の起動の約束は「NeuraCPU の .venv の Python で <NeuraCPU>/search_server.py を起動し、
--port・--cache-file・--source を渡す」。NeuraCPU が起動コマンドを用意したら、ここだけを
そのコマンドを呼ぶ形に替える（NEURACPU_INTEGRATION_PLAN.md の手順3）。
HTTP の呼び出し（client.py）と会話の Agent は、このファイルの中身を知らない。
"""

import atexit
import subprocess
import sys
from pathlib import Path
from typing import IO, Iterable, Optional

from src.config import PROJECT_ROOT
from src.neuracpu.errors import NOT_CONFIGURED, START_FAILED, SearchServiceError

SERVER_SCRIPT = "search_server.py"  # NeuraCPU のフォルダの直下
DATA_DIR = PROJECT_ROOT / "python" / "data" / "neuracpu"
# 資料の読み取り方を変えたら名前を変えて作り直す（同じ資料は前の読み取り結果を使い回すため）。
# v3 は NeuraCPU の rag_engine.py の INDEX_VERSION に合わせている。名前の決め方は NeuraCPU へ移す予定
INDEX_CACHE = DATA_DIR / "index_v3.npz"
LOG_FILE = DATA_DIR / "sidecar.log"


class LocalLauncher:
    """NeuraCPU の検索サーバーを1つだけ動かし、アプリを閉じる時に止める"""

    def __init__(self, root: Path, port: int, sources: Iterable[Path]):
        self.root = Path(root)
        self.port = port
        self.sources = [Path(s) for s in sources]
        self._process: Optional[subprocess.Popen] = None
        self._log: Optional[IO[str]] = None
        self._atexit = False

    @property
    def log_file(self) -> Path:
        return LOG_FILE

    @property
    def python(self) -> Path:
        scripts = "Scripts" if sys.platform == "win32" else "bin"
        name = "python.exe" if sys.platform == "win32" else "python"
        return self.root / ".venv" / scripts / name

    @property
    def server_script(self) -> Path:
        return self.root / SERVER_SCRIPT

    def command(self) -> list:
        command = [
            str(self.python),
            "-X",
            "utf8",
            str(self.server_script),
            "--port",
            str(self.port),
            "--cache-file",
            str(INDEX_CACHE),
        ]
        for source in self.sources:
            command += ["--source", str(source)]
        return command

    def running(self) -> bool:
        """自分で起動したプロセスが動いているか"""
        return self._process is not None and self._process.poll() is None

    def exited(self) -> bool:
        """自分で起動したプロセスが終わってしまったか"""
        return self._process is not None and self._process.poll() is not None

    def start(self, popen=subprocess.Popen) -> None:
        if not self.root.is_dir():
            raise SearchServiceError(
                NOT_CONFIGURED,
                f"NeuraCPU のフォルダが見つかりません: {self.root}（NEURACPU_ROOT で場所を指定してください）",
            )
        if not self.python.exists():
            raise SearchServiceError(
                START_FAILED,
                f"NeuraCPU の Python が見つかりません: {self.python}"
                "（NeuraCPU のフォルダで uv sync を実行してください）",
            )
        if not self.server_script.exists():
            raise SearchServiceError(
                START_FAILED,
                f"NeuraCPU の検索サーバーが見つかりません: {self.server_script}"
                "（NeuraCPU のリポジトリを新しくしてください）",
            )
        self.close()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._log = open(LOG_FILE, "a", encoding="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._process = popen(
                self.command(),
                cwd=str(self.root),
                stdout=self._log,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
        except OSError as error:
            self.close()
            raise SearchServiceError(
                START_FAILED, f"NeuraCPU の検索サーバーを起動できません: {error}"
            ) from error
        if not self._atexit:
            atexit.register(self.close)
            self._atexit = True

    def close(self) -> None:
        if self.running():
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None
        if self._log is not None:
            self._log.close()
            self._log = None
