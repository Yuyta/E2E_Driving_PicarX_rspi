"""NeuraCPU の検索サーバーとの約束（HTTP の形・起動・失敗の理由）のテスト。

応答の形は NeuraCPU の neuracpu/search_server.py（2026-12 時点）に合わせている。
NeuraCPU 側の形を変える時は、ここも合わせて直す。
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from src.neuracpu import errors
from src.neuracpu import launcher as launcher_module
from src.neuracpu.client import (
    API_MAJOR,
    NeuraCPUClient,
    SearchClient,
    client_from_settings,
)
from src.neuracpu.errors import SearchServiceError
from src.neuracpu.launcher import INDEX_CACHE, LocalLauncher

BASE = "http://127.0.0.1:18765"
# 今の NeuraCPU が返す /health（API の版はまだ返さない）
HEALTH_NOW = {
    "ok": True,
    "chunks": 25,
    "sources": ["manual.html"],
    "web": "wikipedia",
    "index_seconds": 1.2,
}
SEARCH_NOW = {
    "ok": True,
    "provider": "local",
    "results": [
        {
            "title": "manual.html",
            "source": "manual.html",
            "locator": "L10-L14",
            "url": "",
            "text": "▲を押すと1秒進みます。",
            "score": 0.8,
            "sparse": 12.0,
            "dense": 0.6,
        }
    ],
    "ms": 12.3,
}


class FakeLauncher:
    """起動の代わり。start() の後は health の応答を ok にする"""

    def __init__(self, mock=None, comes_up=True, dies=False):
        self.mock = mock
        self.comes_up = comes_up
        self.dies = dies
        self.started = 0
        self.closed = 0
        self.log_file = Path("sidecar.log")

    def running(self):
        return self.started > 0 and not self.dies

    def exited(self):
        return self.started > 0 and self.dies

    def start(self):
        self.started += 1
        if self.comes_up and self.mock is not None:
            self.mock.get("/health").respond(json=HEALTH_NOW)

    def close(self):
        self.closed += 1


def down(mock):
    mock.get("/health").mock(side_effect=httpx.ConnectError("refused"))


# ------------------------------------------------------------------ /health


@pytest.mark.respx(base_url=BASE)
def test_health_reads_the_current_neuracpu_without_api_version(respx_mock):
    respx_mock.get("/health").respond(json=HEALTH_NOW)
    info = SearchClient(BASE).health()
    assert info.api == API_MAJOR
    assert info.chunks == 25 and info.sources == ("manual.html",) and info.web == "wikipedia"


@pytest.mark.respx(base_url=BASE)
@pytest.mark.parametrize("api", [1, "1", "1.4"])
def test_health_accepts_the_same_major_version_and_new_fields(respx_mock, api):
    respx_mock.get("/health").respond(json={**HEALTH_NOW, "api": api, "features": ["profile"]})
    info = SearchClient(BASE).health()
    assert info.api == 1 and info.features == ("profile",)


@pytest.mark.respx(base_url=BASE)
@pytest.mark.parametrize("api", [2, "2.0", "x"])
def test_health_refuses_other_major_versions(respx_mock, api):
    respx_mock.get("/health").respond(json={**HEALTH_NOW, "api": api})
    with pytest.raises(SearchServiceError) as error:
        SearchClient(BASE).health()
    assert error.value.kind == errors.INCOMPATIBLE


@pytest.mark.respx(base_url=BASE)
@pytest.mark.parametrize(
    "response",
    [httpx.Response(404, json={"ok": False}), httpx.Response(200, text="<html>other app</html>")],
)
def test_health_from_another_program_on_the_port_is_incompatible(respx_mock, response):
    respx_mock.get("/health").mock(return_value=response)
    with pytest.raises(SearchServiceError) as error:
        SearchClient(BASE).health()
    assert error.value.kind == errors.INCOMPATIBLE


@pytest.mark.respx(base_url=BASE)
def test_health_when_stopped_is_unavailable(respx_mock):
    down(respx_mock)
    with pytest.raises(SearchServiceError) as error:
        SearchClient(BASE).health()
    assert error.value.kind == errors.UNAVAILABLE


# ------------------------------------------------------------------ /search


@pytest.mark.respx(base_url=BASE)
async def test_search_sends_the_contract_and_reads_results(respx_mock):
    route = respx_mock.post("/search").respond(json=SEARCH_NOW)
    result = await SearchClient(BASE).search("local", "▲は何秒？", 700)

    assert json.loads(route.calls.last.request.content) == {
        "kind": "local",
        "query": "▲は何秒？",
        "max_chars": 700,
    }
    assert result.ok and result.provider == "local" and result.error_kind == ""
    [source] = result.sources
    assert source.title == "manual.html" and source.locator == "L10-L14"
    assert source.text == "▲を押すと1秒進みます。"


@pytest.mark.respx(base_url=BASE)
async def test_search_with_no_results_is_ok_and_empty(respx_mock):
    respx_mock.post("/search").respond(json={"ok": True, "provider": "local", "results": []})
    result = await SearchClient(BASE).search("local", "x")
    assert result.ok and result.sources == []


@pytest.mark.respx(base_url=BASE)
@pytest.mark.parametrize(
    "outcome, kind",
    [
        (httpx.Response(200, json={"ok": False, "error": "ValueError: bad"}), errors.SERVER_ERROR),
        (httpx.Response(404, json={"ok": False}), errors.INCOMPATIBLE),
        (httpx.Response(200, text="not json"), errors.INCOMPATIBLE),
        (httpx.ReadTimeout("slow"), errors.TIMEOUT),
        (httpx.ConnectError("refused"), errors.UNAVAILABLE),
    ],
)
async def test_search_failures_are_told_apart(respx_mock, outcome, kind):
    route = respx_mock.post("/search")
    if isinstance(outcome, httpx.Response):
        route.mock(return_value=outcome)
    else:
        route.mock(side_effect=outcome)
    result = await SearchClient(BASE).search("web", "x")
    assert not result.ok and result.error_kind == kind and result.error


# ------------------------------------------------------------------ 起動と接続


@pytest.mark.respx(base_url=BASE)
async def test_starts_the_server_when_it_is_not_running(respx_mock):
    down(respx_mock)
    respx_mock.post("/search").respond(json=SEARCH_NOW)
    launcher = FakeLauncher(respx_mock)
    client = NeuraCPUClient(BASE, launcher=launcher, poll_interval=0.01)

    result = await client.search("local", "x")

    assert result.ok and launcher.started == 1
    client.close()
    assert launcher.closed == 1


@pytest.mark.respx(base_url=BASE)
async def test_does_not_start_again_when_already_running(respx_mock):
    respx_mock.get("/health").respond(json=HEALTH_NOW)
    respx_mock.post("/search").respond(json=SEARCH_NOW)
    launcher = FakeLauncher(respx_mock)
    result = await NeuraCPUClient(BASE, launcher=launcher).search("local", "x")
    assert result.ok and launcher.started == 0


@pytest.mark.respx(base_url=BASE, assert_all_called=False)
async def test_url_only_mode_never_starts_anything(respx_mock):
    down(respx_mock)
    search = respx_mock.post("/search")
    result = await NeuraCPUClient(BASE, launcher=None).search("local", "x")
    assert not result.ok and result.error_kind == errors.UNAVAILABLE
    assert not search.called


@pytest.mark.respx(base_url=BASE)
async def test_another_program_on_the_port_is_not_replaced(respx_mock):
    respx_mock.get("/health").respond(404)
    launcher = FakeLauncher(respx_mock)
    result = await NeuraCPUClient(BASE, launcher=launcher).search("local", "x")
    assert result.error_kind == errors.INCOMPATIBLE and launcher.started == 0


@pytest.mark.respx(base_url=BASE)
async def test_server_that_exits_while_starting_is_a_start_failure(respx_mock):
    down(respx_mock)
    launcher = FakeLauncher(respx_mock, comes_up=False, dies=True)
    client = NeuraCPUClient(BASE, launcher=launcher, poll_interval=0.01)
    result = await client.search("local", "x")
    assert result.error_kind == errors.START_FAILED and "終了" in result.error


@pytest.mark.respx(base_url=BASE)
async def test_server_that_never_gets_ready_is_a_start_failure(respx_mock):
    down(respx_mock)
    launcher = FakeLauncher(respx_mock, comes_up=False)
    client = NeuraCPUClient(BASE, launcher=launcher, start_timeout=0.05, poll_interval=0.01)
    result = await client.search("local", "x")
    assert result.error_kind == errors.START_FAILED and "時間内" in result.error


async def test_config_error_is_reported_without_network():
    result = await NeuraCPUClient(BASE, config_error="設定がありません").search("local", "x")
    assert result.error_kind == errors.NOT_CONFIGURED and result.error == "設定がありません"


def settings_like(url="", root=Path("C:/nowhere/NeuraCPU"), port=18765, sources=()):
    return SimpleNamespace(
        neuracpu_url=url, neuracpu_root=root, neuracpu_port=port, neuracpu_sources=sources
    )


def test_settings_without_url_start_neuracpu_from_its_folder():
    client = client_from_settings(settings_like(port=19999, sources=(Path("manual.html"),)))
    assert client.base_url == "http://127.0.0.1:19999"
    assert isinstance(client.launcher, LocalLauncher) and client.launcher.port == 19999
    assert not client.config_error


@pytest.mark.parametrize("url", ["http://127.0.0.1:18800", "http://localhost:18800/"])
def test_settings_with_a_local_url_only_connect(url):
    client = client_from_settings(settings_like(url=url))
    assert client.launcher is None and not client.config_error
    assert client.base_url == url.rstrip("/")


@pytest.mark.parametrize("url", ["http://192.168.1.5:18765", "ftp://127.0.0.1:1", "http://[::1"])
def test_settings_with_a_url_outside_this_pc_are_refused(url):
    client = client_from_settings(settings_like(url=url))
    assert client.launcher is None and "127.0.0.1" in client.config_error


# ------------------------------------------------------------------ 起動の約束


@pytest.fixture(autouse=True)
def log_in_tmp(tmp_path, monkeypatch):
    """起動のテストで、リポジトリの data/ に記録を書かない"""
    monkeypatch.setattr(launcher_module, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(launcher_module, "LOG_FILE", tmp_path / "data" / "sidecar.log")


def fake_neuracpu(tmp_path) -> Path:
    root = tmp_path / "NeuraCPU"
    scripts = "Scripts" if sys.platform == "win32" else "bin"
    python = "python.exe" if sys.platform == "win32" else "python"
    (root / ".venv" / scripts).mkdir(parents=True)
    (root / ".venv" / scripts / python).write_text("")
    (root / "search_server.py").write_text("")
    return root


def test_launcher_passes_port_cache_and_sources(tmp_path):
    root = fake_neuracpu(tmp_path)
    launcher = LocalLauncher(root, 18800, [tmp_path / "a.md", tmp_path / "docs"])
    calls = []

    class Process:
        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout):
            return 0

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return Process()

    launcher.start(popen=popen)
    command, kwargs = calls[0]
    assert command[0] == str(launcher.python) and command[3] == str(root / "search_server.py")
    assert command[command.index("--port") + 1] == "18800"
    assert command[command.index("--cache-file") + 1] == str(INDEX_CACHE)
    assert [command[i + 1] for i, a in enumerate(command) if a == "--source"] == [
        str(tmp_path / "a.md"),
        str(tmp_path / "docs"),
    ]
    assert kwargs["cwd"] == str(root) and kwargs["stderr"] == subprocess.STDOUT
    assert launcher.running()
    launcher.close()
    assert "terminate" in calls and not launcher.running()


def test_launcher_without_the_folder_is_not_configured(tmp_path):
    with pytest.raises(SearchServiceError) as error:
        LocalLauncher(tmp_path / "missing", 18765, []).start()
    assert error.value.kind == errors.NOT_CONFIGURED


def test_launcher_without_the_venv_is_a_start_failure(tmp_path):
    (tmp_path / "NeuraCPU").mkdir()
    with pytest.raises(SearchServiceError) as error:
        LocalLauncher(tmp_path / "NeuraCPU", 18765, []).start()
    assert error.value.kind == errors.START_FAILED and "uv sync" in str(error.value)


def test_launcher_that_cannot_spawn_is_a_start_failure(tmp_path):
    root = fake_neuracpu(tmp_path)

    def popen(*_, **__):
        raise PermissionError("denied")

    launcher = LocalLauncher(root, 18765, [])
    with pytest.raises(SearchServiceError) as error:
        launcher.start(popen=popen)
    assert error.value.kind == errors.START_FAILED and not launcher.running()
