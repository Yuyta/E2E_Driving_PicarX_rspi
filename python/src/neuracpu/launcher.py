"""NeuraCPU の検索サーバーを、この PC で必要な時に起動する。

起動の約束は NeuraCPU が定める起動コマンド（NEURACPU_INTEGRATION_PLAN.md の手順3）:

    uv run --project <NeuraCPU> --no-sync python -X utf8 -m neuracpu serve --port <port>
        --instance picarx --profile <書き出した設定> --owner-pid <PiCar-X の PID> --source <資料> ...

--profile には PiCar-X の検索プロファイル（configs/knowledge_search.toml）の [search] を書き出して
渡す（手順2）。索引は NeuraCPU が自分の実行データの場所（<NeuraCPU>/data/search/picarx/）に置き、
PiCar-X は索引の場所も名前も知らない。--owner-pid により、PiCar-X が落ちても検索サーバーは止まる。

uv が PATH にない時だけ、移行期間の後戻りとして従来の起動（.venv の Python で search_server.py）
を使う。serve を知らない古い NeuraCPU では後戻りせず、新しくするよう案内する。
HTTP の呼び出し（client.py）と会話の Agent は、このファイルの中身を知らない。
"""

import atexit
import os
import subprocess
import sys
from pathlib import Path
from typing import IO, Iterable, List, Optional

from src.config import PROJECT_ROOT
from src.neuracpu import service_command
from src.neuracpu.errors import NOT_CONFIGURED, START_FAILED, SearchServiceError
from src.neuracpu.search_profile import (
    DEFAULT_PROFILE,
    ProfileError,
    SearchProfile,
    load_profile,
    write_server_profile,
)

# NeuraCPU の中で PiCar-X の索引を分ける名前（<NeuraCPU>/data/search/picarx/）
INSTANCE = "picarx"
DATA_DIR = PROJECT_ROOT / "python" / "data" / "neuracpu"
LOG_FILE = DATA_DIR / "sidecar.log"
# プロファイルの [search] を書き出した、NeuraCPU へ渡すファイル（起動のたびに書き直す）
SERVER_PROFILE = DATA_DIR / "search_profile.toml"

# ---- 移行期間の後戻り（uv がない時だけ）。全基準を満たしたら消す（計画の手順7）
LEGACY_SERVER_SCRIPT = "search_server.py"  # NeuraCPU のフォルダの直下
# 索引の保存先の元の名前。NeuraCPU が検索設定の ID を足した名前（index.<ID>.npz）で保存する
LEGACY_INDEX_CACHE = DATA_DIR / "index.npz"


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

    def load_profile(self) -> SearchProfile:
        try:
            return load_profile(self.profile_path)
        except ProfileError as error:
            raise SearchServiceError(
                NOT_CONFIGURED, f"{error}（NEURACPU_PROFILE で場所を指定できます）"
            ) from error

    def sources(self, profile: SearchProfile) -> list:
        return self.source_override or list(profile.sources)

    def command(self, profile: SearchProfile, uv: Optional[str] = None) -> List[str]:
        """起動コマンド。uv がなければ従来の起動（後戻り）"""
        command = service_command.neuracpu_command(
            self.root,
            "serve",
            "--port",
            str(self.port),
            "--instance",
            INSTANCE,
            "--profile",
            str(SERVER_PROFILE),
            "--owner-pid",
            str(os.getpid()),
            uv=uv,
        )
        if command is None:
            command = self.legacy_command()
        for source in self.sources(profile):
            command += ["--source", str(source)]
        return command

    # ---- 移行期間の後戻り
    @property
    def legacy_python(self) -> Path:
        scripts = "Scripts" if sys.platform == "win32" else "bin"
        name = "python.exe" if sys.platform == "win32" else "python"
        return self.root / ".venv" / scripts / name

    def legacy_command(self) -> List[str]:
        return [
            str(self.legacy_python),
            "-X",
            "utf8",
            str(self.root / LEGACY_SERVER_SCRIPT),
            "--port",
            str(self.port),
            "--cache-file",
            str(LEGACY_INDEX_CACHE),
            "--profile",
            str(SERVER_PROFILE),
        ]

    def running(self) -> bool:
        """自分で起動したプロセスが動いているか"""
        return self._process is not None and self._process.poll() is None

    def exited(self) -> bool:
        """自分で起動したプロセスが終わってしまったか"""
        return self._process is not None and self._process.poll() is not None

    def start(self, popen=subprocess.Popen, uv: Optional[str] = None) -> None:
        if not self.root.is_dir():
            raise SearchServiceError(
                NOT_CONFIGURED,
                f"NeuraCPU のフォルダが見つかりません: {self.root}（NEURACPU_ROOT で場所を指定してください）",
            )
        profile = self.load_profile()
        command = self.command(profile, uv=uv)
        if command[0] == str(self.legacy_python) and not self.legacy_python.exists():
            raise SearchServiceError(
                START_FAILED,
                "uv が見つからず、NeuraCPU の Python もありません"
                "（uv を入れて、NeuraCPU のフォルダで uv sync を実行してください）",
            )
        self.close()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        write_server_profile(profile, SERVER_PROFILE)
        self._log = open(LOG_FILE, "a", encoding="utf-8")
        self._log_start = self._log.seek(0, 2)
        try:
            self._process = popen(
                command,
                cwd=str(self.root),
                stdout=self._log,
                stderr=subprocess.STDOUT,
                env=service_command.child_env(),
                **service_command.popen_options(),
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
        if service_command.TOO_OLD in text or service_command.UNKNOWN_COMMAND in text:
            return (
                "NeuraCPU が古く、起動コマンド（python -m neuracpu serve）がありません。"
                "NeuraCPU のリポジトリを新しくしてください"
            )
        if service_command.NOT_SYNCED in text:
            return (
                "NeuraCPU の依存が入っていません。NeuraCPU のフォルダで uv sync を実行してください"
            )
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
            service_command.stop_process_tree(self._process)
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None
        if self._log is not None:
            self._log.close()
            self._log = None
