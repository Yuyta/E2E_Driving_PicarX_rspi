import json
import os

import pytest

from src import local_settings
from src.local_settings import LocalSettings, SettingsError


class FakeStore:
    """資格情報の保管庫の代わり"""

    name = "テストの保管庫"

    def __init__(self, available=True):
        self.available = available
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        self.values[key] = value

    def delete(self, key):
        self.values.pop(key, None)


def make(tmp_path, available=True, text=""):
    path = tmp_path / ".env"
    if text:
        path.write_text(text, encoding="utf-8")
    store = FakeStore(available)
    return LocalSettings(path, store), path, store


def by_key(described):
    return {item["key"]: item for item in described["items"]}


def test_plain_values_go_to_dotenv_and_secrets_to_the_store(tmp_path):
    local, path, store = make(tmp_path)
    changed = local.update({"PICARX_SSH_HOST": "pi@picar.lan", "GEMINI_API_KEY": "key-123"})
    assert sorted(changed) == ["GEMINI_API_KEY", "PICARX_SSH_HOST"]
    text = path.read_text(encoding="utf-8")
    assert "pi@picar.lan" in text and "key-123" not in text
    assert store.values == {"GEMINI_API_KEY": "key-123"}
    # 動いているプロセスと、これから起動するツールにも効く
    assert os.environ["PICARX_SSH_HOST"] == "pi@picar.lan"
    assert os.environ["GEMINI_API_KEY"] == "key-123"


def test_describe_never_returns_secret_values(tmp_path):
    local, _, _ = make(tmp_path)
    local.update({"ROBOT_API_TOKEN": "tok-secret", "ROBOT_BASE_URL": "http://10.0.0.5:8080"})
    described = local.describe(environ={})
    assert "tok-secret" not in json.dumps(described)
    items = by_key(described)
    assert items["ROBOT_API_TOKEN"]["set"] and items["ROBOT_API_TOKEN"]["source"] == "keyring"
    assert "value" not in items["ROBOT_API_TOKEN"]
    assert items["ROBOT_BASE_URL"]["value"] == "http://10.0.0.5:8080"
    assert items["PICARX_PI_BIN"]["source"] == "default"


def test_empty_value_clears_the_setting(tmp_path):
    local, path, store = make(tmp_path)
    local.update({"PICARX_SSH_HOST": "rpi", "BRAVE_SEARCH_API_KEY": "b"})
    local.update({"PICARX_SSH_HOST": "", "BRAVE_SEARCH_API_KEY": ""})
    assert "PICARX_SSH_HOST" not in path.read_text(encoding="utf-8")
    assert store.values == {}
    assert "PICARX_SSH_HOST" not in os.environ and "BRAVE_SEARCH_API_KEY" not in os.environ


def test_plain_secrets_in_dotenv_are_reported_and_can_be_moved(tmp_path):
    local, path, store = make(tmp_path, text="GEMINI_API_KEY=abc\nPICARX_SSH_HOST=rpi\n")
    assert local.describe(environ={})["plain_secrets"] == ["GEMINI_API_KEY"]
    assert local.migrate_plain_secrets() == ["GEMINI_API_KEY"]
    assert store.values == {"GEMINI_API_KEY": "abc"}
    text = path.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY" not in text and "PICARX_SSH_HOST" in text
    assert local.describe(environ={})["plain_secrets"] == []


def test_without_a_secret_store_secrets_stay_in_dotenv(tmp_path):
    local, path, _ = make(tmp_path, available=False)
    local.update({"GEMINI_API_KEY": "abc"})
    assert "abc" in path.read_text(encoding="utf-8")
    with pytest.raises(SettingsError):
        local.migrate_plain_secrets()


def test_os_environment_wins_and_is_shown_as_locked(tmp_path):
    local, _, _ = make(tmp_path, text="PICARX_SSH_HOST=from-dotenv\n")
    item = by_key(local.describe(environ={"PICARX_SSH_HOST": "from-os"}))["PICARX_SSH_HOST"]
    assert item["source"] == "env" and item["value"] == "from-os"


@pytest.mark.parametrize(
    "key, value",
    [
        ("PICARX_SSH_HOST", "-oProxyCommand=calc"),  # ssh のオプションとして読まれる
        ("PICARX_SSH_HOST", "pi host"),
        ("ROBOT_BASE_URL", "file:///etc/passwd"),
        ("NEURACPU_PORT", "99999"),
        ("NEURACPU_URL", "http://192.168.1.5:18765"),  # 手元の資料を PC の外へ送らない
        ("NEURACPU_URL", "http://[::1"),
        ("PICARX_PI_BIN", "~/bin; rm -rf ~"),  # Pi の sh に渡る
        ("GEMINI_API_KEY", "a\nb"),
        ("UNKNOWN_KEY", "x"),
    ],
)
def test_bad_values_are_refused(tmp_path, key, value):
    local, path, store = make(tmp_path)
    with pytest.raises(SettingsError):
        local.update({key: value})
    assert not path.exists() and store.values == {}


def test_load_fills_missing_environment_from_dotenv_and_store(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("PICARX_SSH_HOST=rpi\nROBOT_BASE_URL=http://a:1\n", encoding="utf-8")
    store = FakeStore()
    store.values["GEMINI_API_KEY"] = "from-store"
    monkeypatch.setenv("ROBOT_BASE_URL", "http://os:2")
    local_settings.load_into_environ(path, store)
    assert os.environ["PICARX_SSH_HOST"] == "rpi"
    assert os.environ["ROBOT_BASE_URL"] == "http://os:2"  # OS の値は上書きしない
    assert os.environ["GEMINI_API_KEY"] == "from-store"
    loaded = set(os.environ[local_settings.LOADED_ENV].split(","))
    assert {"PICARX_SSH_HOST", "GEMINI_API_KEY"} <= loaded and "ROBOT_BASE_URL" not in loaded


def test_values_loaded_by_a_parent_process_are_not_locked(monkeypatch):
    # ランチャーが設定から入れた値を、Control Center が「OS の環境変数」と取り違えない
    monkeypatch.setattr(local_settings, "_STARTUP_ENV", None)
    monkeypatch.setenv("PICARX_SSH_HOST", "rpi")
    monkeypatch.setenv("ROBOT_BASE_URL", "http://os:2")
    monkeypatch.setenv(local_settings.LOADED_ENV, "PICARX_SSH_HOST")
    local_settings.remember_startup_environ()
    assert local_settings._startup_environ() == {"ROBOT_BASE_URL": "http://os:2"}


def test_secret_store_can_be_turned_off(monkeypatch):
    monkeypatch.setenv(local_settings.SECRET_STORE_ENV, "off")
    assert not local_settings.SecretStore().available
