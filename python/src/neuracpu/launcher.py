"""NeuraCPU の検索サーバーを、この PC で必要な時に起動する（移行期間の起動方法）。

今の起動の約束は「NeuraCPU の .venv の Python で <NeuraCPU>/search_server.py を起動し、
--port・--cache-file・--source・--profile を渡す」。--profile には PiCar-X の検索プロファイル
（configs/knowledge_search.toml）の [search] を書き出して渡す（同じ計画の手順2）。
NeuraCPU が起動コマンドを用意したら、ここだけをそのコマンドを呼ぶ形に替える（手順3）。
HTTP の呼び出し（client.py）と会話の Agent は、このファイルの中身を知らない。
"""

import atexit
import subprocess
import sys
from pathlib import Path
from typing import IO, Iterable, Optional

from src.config import PROJECT_ROOT
from src.neuracpu.errors import NOT_CONFIGURED, START_FAILED, SearchServiceError
from src.neuracpu.search_profile import (
    DEFAULT_PROFILE,
    ProfileError,
    SearchProfile,
    load_profile,
    write_server_profile,
)

SERVER_SCRIPT = "search_server.py"  # NeuraCPU のフォルダの直下
DATA_DIR = PROJECT_ROOT / "python" / "data" / "neuracpu"
# 索引の保存先の元の名前。--profile を渡すと、NeuraCPU が検索設定の ID を足した名前
# （index.<ID>.npz）で保存する。索引の版は NeuraCPU がファイルの中で確かめ、違えば作り直すので、
# PiCar-X は NeuraCPU の索引の版（INDEX_VERSION）に合わせた名前を持たない
INDEX_CACHE = DATA_DIR / "index.npz"
LOG_FILE = DATA_DIR / "sidecar.log"
# プロファイルの [search] を書き出した、NeuraCPU へ渡すファイル（起動のたびに書き直す）
SERVER_PROFILE = DATA_DIR / "search_profile.toml"


class LocalLauncher:
    """NeuraCPU の検索サーバーを1つだけ動かし、アプリを閉じる時に止める"""

    def __init__(
        self,
        root: Path,
        port: int,
        profile: Path = DEFAULT_PROFILE,
        sources: Iterable[Path] = (),
    ):
        self.root = Path(root)
        self.port = port
        self.profile_path = Path(profile)
        # 空でなければ、プロファイルの sources の代わりに使う（NEURACPU_SOURCES）
        self.source_override = [Path(s) for s in sources]
        self._process: Optional[subprocess.Popen] = None
        self._log: Optional[IO[str]] = None
        # 今回の起動で記録に書かれた所の始まり（すぐ終わった時に理由を探す）
        self._log_start = 0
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

    def load_profile(self) -> SearchProfile:
        try:
            return load_profile(self.profile_path)
        except ProfileError as error:
            raise SearchServiceError(
                NOT_CONFIGURED, f"{error}（NEURACPU_PROFILE で場所を指定できます）"
            ) from error

    def sources(self, profile: SearchProfile) -> list:
        return self.source_override or list(profile.sources)

    def command(self, profile: SearchProfile) -> list:
        command = [
            str(self.python),
            "-X",
            "utf8",
            str(self.server_script),
            "--port",
            str(self.port),
            "--cache-file",
            str(INDEX_CACHE),
            "--profile",
            str(SERVER_PROFILE),
        ]
        for source in self.sources(profile):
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
        profile = self.load_profile()
        self.close()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        write_server_profile(profile, SERVER_PROFILE)
        self._log = open(LOG_FILE, "a", encoding="utf-8")
        self._log_start = self._log.seek(0, 2)
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._process = popen(
                self.command(profile),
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

    def exit_reason(self) -> str:
        """起動してすぐ終わった時の、分かる範囲の理由（今回の起動で書かれた記録から探す）"""
        if self._log is not None:
            self._log.flush()
        try:
            with open(LOG_FILE, encoding="utf-8", errors="replace") as log:
                log.seek(self._log_start)
                text = log.read()
        except OSError:
            return ""
        if "unrecognized arguments" in text and "--profile" in text:
            return (
                "NeuraCPU が古く、検索の設定（--profile）を受け付けません。"
                "NeuraCPU のリポジトリを新しくしてください"
            )
        for line in reversed(text.splitlines()):
            if "検索プロファイルを読み込めません" in line:
                reason = line.split("error:", 1)[-1].strip()
                return f"{reason}（{self.profile_path} の [search] を直してください）"
        return ""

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
