"""PC ごとに違う設定（接続先、API キー、フォルダ）を1か所で扱う

リポジトリには、使う人の環境の値を入れない。値は次の場所に置き、Control Center の「設定」の
画面で見て変えられる。

- ふつうの値（Pi の接続先、URL、フォルダ）: `python/.env`（Git に入らない）
- 秘密の値（API キー、トークン）: OS の資格情報の保管庫（Windows は資格情報マネージャー）。
  `keyring` が使えない環境では `python/.env` に置き、画面に「暗号化されていない」と出す

値の優先順: プロセスの環境変数 > `python/.env` > 資格情報の保管庫 > 各モジュールの既定値。
`load_into_environ()` が環境変数へ読み込むので、各モジュールは今までどおり `os.environ` を読む。

画面へは秘密の値を返さない（設定済みか、どこにあるかだけ）。

テストでは `PICARX_SECRET_STORE=off` で保管庫を使わない（利用者の保管庫を読み書きしない）。
"""

import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

from dotenv import dotenv_values, set_key, unset_key

PYTHON_DIR = Path(__file__).resolve().parents[1]
DOTENV_PATH = PYTHON_DIR / ".env"
KEYRING_SERVICE = "picarx"
SECRET_STORE_ENV = "PICARX_SECRET_STORE"
# load_into_environ が入れたキー。子のプロセスが「OS の環境変数で決まった値」と見分けるのに使う
LOADED_ENV = "PICARX_SETTINGS_LOADED"
MAX_LENGTH = 1024

# 値の検査（ssh の接続先は `-` で始まると ssh のオプションとして読まれるので断る）
_HOST = re.compile(r"^(?!-)[A-Za-z0-9._\-]+@?[A-Za-z0-9._\-\[\]:]*$")
_URL = re.compile(r"^https?://[^\s]+$")
# 手元の資料の内容を外へ送らないため、NeuraCPU の検索はこの PC の中だけにつなぐ
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_NAME = re.compile(r"^[A-Za-z0-9._:/\-]+$")
# Pi の上で sh に渡すので、空白や記号を含まないパスだけにする
_REMOTE_PATH = re.compile(r"^[A-Za-z0-9_./~\-]+$")


@dataclass(frozen=True)
class Spec:
    key: str
    label: str
    group: str
    help: str
    secret: bool = False
    kind: str = "text"  # text / host / url / local_url / path / remote_path / port / name
    placeholder: str = ""


SPECS: List[Spec] = [
    # ---- Pi への接続
    Spec(
        "PICARX_SSH_HOST",
        "Pi の ssh 接続先",
        "Pi への接続",
        "走行サーバーの起動・停止、モデルの配置、走行記録の取り込みに使う。"
        "`ssh <接続先>` で入れる名前（~/.ssh/config の Host 名、または ユーザー@IP）。"
        "鍵でパスワードなしに入れるようにしておく",
        kind="host",
        placeholder="pi@raspberrypi.local",
    ),
    Spec(
        "ROBOT_BASE_URL",
        "Pi の API の URL",
        "Pi への接続",
        "PC から走行サーバー（picar-x-rust）へ接続する URL",
        kind="url",
        placeholder="http://raspberrypi.local:8080",
    ),
    Spec(
        "ROBOT_API_TOKEN",
        "Pi の API のトークン",
        "Pi への接続",
        "Pi の走行サーバーの PICARX_API_TOKEN と同じ値にする。空なら認証なしで接続する",
        secret=True,
    ),
    Spec(
        "PICARX_PI_BIN",
        "Pi の走行サーバーの場所",
        "Pi への接続",
        "Pi の上の picar-x-rust の実行ファイル",
        kind="remote_path",
        placeholder="~/picar-x-rust",
    ),
    Spec(
        "PICARX_SSH_KEY",
        "ssh の秘密鍵（M1 の確認用）",
        "Pi への接続",
        "m1_check が使う秘密鍵のファイル。空なら ssh の既定の鍵を使う",
        kind="path",
    ),
    # ---- クラウドと検索
    Spec(
        "GEMINI_API_KEY",
        "Gemini の API キー",
        "クラウドと検索",
        "会話の既定の LLM（Gemini）に使う",
        secret=True,
    ),
    Spec(
        "BRAVE_SEARCH_API_KEY",
        "Brave Search の API キー",
        "クラウドと検索",
        "NeuraCPU の Web 検索に使う。空なら Wikipedia を使う",
        secret=True,
    ),
    # ---- PC のローカル LLM と音声
    Spec(
        "OLLAMA_BASE_URL",
        "Ollama の URL",
        "PC のローカル LLM と音声",
        "ローカル LLM と画像認識に使う Ollama",
        kind="url",
        placeholder="http://127.0.0.1:11434",
    ),
    Spec(
        "NEURACPU_ROOT",
        "NeuraCPU のフォルダ",
        "PC のローカル LLM と音声",
        "NeuraCPU のリポジトリのフォルダ。空なら PiCarX の隣の NeuraCPU",
        kind="path",
        placeholder="../NeuraCPU",
    ),
    Spec(
        "NEURACPU_PORT",
        "NeuraCPU のポート",
        "PC のローカル LLM と音声",
        "NeuraCPU の検索のプロセスが待ち受けるポート（127.0.0.1）",
        kind="port",
        placeholder="18765",
    ),
    Spec(
        "NEURACPU_URL",
        "動いている NeuraCPU の URL",
        "PC のローカル LLM と音声",
        "すでに動いている NeuraCPU の検索サーバーへ接続だけする時の URL。"
        "空なら NeuraCPU のフォルダから必要な時に起動する。この PC の中（127.0.0.1）だけ",
        kind="local_url",
        placeholder="http://127.0.0.1:18765",
    ),
    Spec(
        "PICARX_WHISPER_MODEL",
        "音声認識のモデル",
        "PC のローカル LLM と音声",
        "faster-whisper のモデル名",
        kind="name",
        placeholder="small",
    ),
    # ---- 保存先
    Spec(
        "PICARX_BACKUP_DIR",
        "バックアップ先",
        "保存先",
        "scripts/backup.ps1 の複製先。リポジトリと別のドライブにする。空ならバックアップできない",
        kind="path",
        placeholder=r"<別のドライブ>\PiCarX-backup",
    ),
]
SPECS_BY_KEY = {spec.key: spec for spec in SPECS}

_lock = threading.Lock()


class SettingsError(ValueError):
    """設定の値が正しくない"""


# ------------------------------------------------------------------ secret store


class SecretStore:
    """OS の資格情報の保管庫。使えなければ available が False"""

    def __init__(self, service: str = KEYRING_SERVICE):
        self.service = service
        self._keyring = None
        if os.environ.get(SECRET_STORE_ENV, "").lower() in ("off", "0", "none"):
            return
        try:
            import keyring
            from keyring.backends import fail

            backend = keyring.get_keyring()
            if isinstance(backend, fail.Keyring) or getattr(backend, "priority", 0) <= 0:
                return
            self._keyring = keyring
        except Exception:
            self._keyring = None

    @property
    def available(self) -> bool:
        return self._keyring is not None

    @property
    def name(self) -> str:
        if os.name == "nt":
            return "Windows 資格情報マネージャー"
        return "OS の資格情報の保管庫"

    def get(self, key: str) -> Optional[str]:
        if not self.available:
            return None
        try:
            return self._keyring.get_password(self.service, key) or None
        except Exception:
            return None

    def set(self, key: str, value: str) -> None:
        self._keyring.set_password(self.service, key, value)

    def delete(self, key: str) -> None:
        if not self.available:
            return
        try:
            self._keyring.delete_password(self.service, key)
        except Exception:  # もともとない
            pass


# ------------------------------------------------------------------ loading


def _dotenv(path: Path) -> Dict[str, str]:
    if not path.is_file():
        return {}
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def load_into_environ(
    dotenv_path: Optional[Path] = None, store: Optional[SecretStore] = None
) -> None:
    """`python/.env` と資格情報の保管庫の値を、まだない環境変数へ入れる（上書きはしない）"""
    loaded = set(filter(None, os.environ.get(LOADED_ENV, "").split(",")))
    for key, value in _dotenv(dotenv_path or DOTENV_PATH).items():
        if key not in os.environ:
            os.environ[key] = value
            loaded.add(key)
    store = store or SecretStore()
    for spec in SPECS:
        if spec.secret and not os.environ.get(spec.key):
            value = store.get(spec.key)
            if value:
                os.environ[spec.key] = value
                loaded.add(spec.key)
    os.environ[LOADED_ENV] = ",".join(sorted(loaded))


# ------------------------------------------------------------------ editing


def is_loopback_url(url: str) -> bool:
    """http(s) の URL で、接続先がこの PC の中（127.0.0.1・localhost・::1）か"""
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and parsed.hostname in LOOPBACK_HOSTS
    except ValueError:  # 「http://[::1」のような壊れた URL
        return False


def validate(spec: Spec, value: str) -> str:
    value = value.strip()
    if not value:
        return ""
    if len(value) > MAX_LENGTH or any(ch in value for ch in "\r\n\0"):
        raise SettingsError(f"{spec.label}: 1行で {MAX_LENGTH} 文字までにしてください")
    if spec.kind == "host" and not _HOST.match(value):
        raise SettingsError(
            f"{spec.label}: 名前か ユーザー@ホスト の形にしてください"
            "（空白や - で始まる値は使えません）"
        )
    if spec.kind in ("url", "local_url") and not _URL.match(value):
        raise SettingsError(f"{spec.label}: http:// か https:// で始まる URL にしてください")
    if spec.kind == "local_url" and not is_loopback_url(value):
        raise SettingsError(f"{spec.label}: この PC の中（127.0.0.1 か localhost）にしてください")
    if spec.kind == "port":
        if not value.isdigit() or not 1 <= int(value) <= 65535:
            raise SettingsError(f"{spec.label}: 1〜65535 の数にしてください")
    if spec.kind == "remote_path" and not _REMOTE_PATH.match(value):
        raise SettingsError(f"{spec.label}: 英数字と _ . / ~ - だけのパスにしてください")
    if spec.kind == "name" and not _NAME.match(value):
        raise SettingsError(f"{spec.label}: 英数字と . _ - : / だけにしてください")
    return value


class LocalSettings:
    """設定の画面の読み書き。秘密の値は返さない"""

    def __init__(self, dotenv_path: Optional[Path] = None, store: Optional[SecretStore] = None):
        self.dotenv_path = Path(dotenv_path or DOTENV_PATH)
        self.store = store or SecretStore()

    def _source(self, spec: Spec, dotenv: Dict[str, str], saved_env: Dict[str, str]) -> str:
        if spec.key in saved_env:
            return "env"
        if dotenv.get(spec.key):
            return "dotenv"
        if spec.secret and self.store.get(spec.key):
            return "keyring"
        return "default"

    def describe(self, environ: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """画面に出す一覧。environ は、起動の前から OS で決まっていた環境変数"""
        environ = _startup_environ() if environ is None else environ
        dotenv = _dotenv(self.dotenv_path)
        items = []
        for spec in SPECS:
            source = self._source(spec, dotenv, environ)
            item: Dict[str, Any] = {
                "key": spec.key,
                "label": spec.label,
                "group": spec.group,
                "help": spec.help,
                "secret": spec.secret,
                "kind": spec.kind,
                "placeholder": spec.placeholder,
                "source": source,
                "set": source != "default",
            }
            if not spec.secret:
                item["value"] = (
                    environ.get(spec.key) if source == "env" else dotenv.get(spec.key, "")
                )
            items.append(item)
        plain = [i["key"] for i in items if i["secret"] and i["source"] == "dotenv"]
        return {
            "items": items,
            "dotenv_path": str(self.dotenv_path),
            "secret_store": {"available": self.store.available, "name": self.store.name},
            "plain_secrets": plain,
        }

    def update(self, values: Dict[str, Any]) -> List[str]:
        """値を保存する。空の文字列は消す。変えたキーの一覧を返す"""
        if not isinstance(values, dict) or not values:
            raise SettingsError("変える値がありません")
        checked = {}
        for key, value in values.items():
            spec = SPECS_BY_KEY.get(key)
            if spec is None:
                raise SettingsError(f"知らない設定です: {key}")
            if not isinstance(value, str):
                raise SettingsError(f"{spec.label}: 文字列で送ってください")
            checked[key] = (spec, validate(spec, value))
        with _lock:
            for key, (spec, value) in checked.items():
                self._write(spec, value)
        return list(checked)

    def _write(self, spec: Spec, value: str) -> None:
        if spec.secret and self.store.available:
            # 保管庫へ置き、平文の .env には残さない
            if value:
                self.store.set(spec.key, value)
            else:
                self.store.delete(spec.key)
            self._unset_dotenv(spec.key)
        elif value:
            self._set_dotenv(spec.key, value)
        else:
            self._unset_dotenv(spec.key)
        # 動いているプロセスと、これから起動するツールにも効かせる
        if spec.key not in _startup_environ():
            if value:
                os.environ[spec.key] = value
            else:
                os.environ.pop(spec.key, None)

    def migrate_plain_secrets(self) -> List[str]:
        """`.env` に平文で置かれた秘密の値を、資格情報の保管庫へ移す"""
        if not self.store.available:
            raise SettingsError("資格情報の保管庫が使えないので移せません")
        moved = []
        with _lock:
            dotenv = _dotenv(self.dotenv_path)
            for spec in SPECS:
                value = dotenv.get(spec.key)
                if spec.secret and value:
                    self.store.set(spec.key, value)
                    if self.store.get(spec.key) != value:
                        raise SettingsError(f"{spec.label}: 保管庫へ書けませんでした")
                    self._unset_dotenv(spec.key)
                    moved.append(spec.key)
        return moved

    def _set_dotenv(self, key: str, value: str) -> None:
        if not self.dotenv_path.exists():
            self.dotenv_path.touch()
        set_key(str(self.dotenv_path), key, value, quote_mode="always")

    def _unset_dotenv(self, key: str) -> None:
        if self.dotenv_path.is_file() and key in _dotenv(self.dotenv_path):
            unset_key(str(self.dotenv_path), key, quote_mode="always")


# 起動した時に OS から受け取った環境変数（.env と保管庫から入れたものを除く）。
# 画面で「環境変数で決まっていて、ここでは変えられない」ものを見分けるのに使う
_STARTUP_ENV: Optional[Dict[str, str]] = None


def remember_startup_environ(keys: Iterable[str] = SPECS_BY_KEY) -> None:
    global _STARTUP_ENV
    if _STARTUP_ENV is None:
        # 親のプロセス（ランチャー）が設定から入れた値は、OS の環境変数として扱わない
        loaded = set(os.environ.get(LOADED_ENV, "").split(","))
        _STARTUP_ENV = {k: os.environ[k] for k in keys if os.environ.get(k) and k not in loaded}


def _startup_environ() -> Dict[str, str]:
    remember_startup_environ()
    return dict(_STARTUP_ENV or {})


def load() -> None:
    """起動の時に1回呼ぶ。OS の環境変数を覚えてから、.env と保管庫を読み込む"""
    remember_startup_environ()
    load_into_environ()
