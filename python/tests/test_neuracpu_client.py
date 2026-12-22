"""NeuraCPU の検索サーバーとの約束（HTTP の形・起動・失敗の理由）のテスト。

応答の形は NeuraCPU の neuracpu/search_server.py（2026-12 時点）に合わせている。
NeuraCPU 側の形を変える時は、ここも合わせて直す。
"""

import json
import os
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from src.neuracpu import errors, search_profile, service_command
from src.neuracpu import launcher as launcher_module
from src.neuracpu.client import (
    API_MAJOR,
    EMBED_BATCH,
    WARM_QUERY,
    WEB_MIN_DENSE,
    NeuraCPUClient,
    SearchClient,
    client_from_settings,
)
from src.neuracpu.errors import SearchServiceError
from src.neuracpu.launcher import LocalLauncher
from src.neuracpu.search_profile import DEFAULT_PROFILE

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

    def __init__(self, mock=None, comes_up=True, dies=False, reason=""):
        self.mock = mock
        self.comes_up = comes_up
        self.dies = dies
        self.reason = reason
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

    def exit_reason(self):
        return self.reason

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
def test_health_reads_the_profile_in_use_from_api_1_1(respx_mock):
    health = {**HEALTH_NOW, "api": "1.1", "features": ["profile"], "profile": "a1b2c3d4e5"}
    respx_mock.get("/health").respond(json=health)
    info = SearchClient(BASE).health()
    assert info.profile == "a1b2c3d4e5" and "profile" in info.features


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
async def test_why_the_server_exited_is_shown(respx_mock):
    down(respx_mock)
    launcher = FakeLauncher(respx_mock, comes_up=False, dies=True, reason="NeuraCPU が古く")
    client = NeuraCPUClient(BASE, launcher=launcher, poll_interval=0.01)
    result = await client.search("local", "x")
    assert result.error_kind == errors.START_FAILED and "NeuraCPU が古く" in result.error


@pytest.mark.respx(base_url=BASE)
async def test_server_that_never_gets_ready_is_a_start_failure(respx_mock):
    down(respx_mock)
    launcher = FakeLauncher(respx_mock, comes_up=False)
    client = NeuraCPUClient(BASE, launcher=launcher, start_timeout=0.05, poll_interval=0.01)
    result = await client.search("local", "x")
    assert result.error_kind == errors.START_FAILED and "以内に準備できません" in result.error


@pytest.mark.respx(base_url=BASE)
async def test_question_does_not_wait_for_a_slow_first_start(respx_mock):
    """索引を作っている間の質問は「準備中」で返し、準備は背景で続ける"""
    down(respx_mock)
    launcher = FakeLauncher(respx_mock, comes_up=False)
    client = NeuraCPUClient(BASE, launcher=launcher, poll_interval=0.01, ask_wait=0.05)
    assert not client.preparing()  # まだ起動していない

    first = await client.search("local", "x")
    assert first.error_kind == errors.STARTING and "準備中" in first.error
    # 待たずに分かる（会話の Agent は、次の質問で20秒待たずに「あとで答える」にできる）
    assert client.preparing()

    # 準備ができたら、起動し直さずに使う
    respx_mock.get("/health").respond(json=HEALTH_NOW)
    respx_mock.post("/search").respond(json=SEARCH_NOW)
    client.ask_wait = 5.0  # 最初の検索（_warm）が終わればすぐ返る
    second = await client.search("local", "x")
    assert second.ok and launcher.started == 1
    assert not client.preparing()


def searches_with_a_slow_warm_up(respx_mock):
    """最初の検索（WARM_QUERY）だけ release まで返らない /search。届いた語を順に残す"""
    release = threading.Event()
    queries = []

    def search(request):
        query = json.loads(request.content)["query"]
        queries.append(query)
        if query == WARM_QUERY:
            release.wait(5)
        return httpx.Response(200, json=SEARCH_NOW)

    respx_mock.post("/search").mock(side_effect=search)
    return release, queries


@pytest.mark.respx(base_url=BASE)
async def test_started_server_is_used_only_after_its_first_search(respx_mock):
    """NeuraCPU は最初の検索で埋め込みモデルを読む（2026-12-13 の実機で15秒を超えた）。
    起動した検索サーバーには一度検索させ、その間の質問は「準備中」で返す"""
    down(respx_mock)
    release, queries = searches_with_a_slow_warm_up(respx_mock)
    launcher = FakeLauncher(respx_mock)
    client = NeuraCPUClient(BASE, launcher=launcher, poll_interval=0.01, ask_wait=0.05)

    first = await client.search("local", "x")
    assert first.error_kind == errors.STARTING
    assert client.preparing()

    release.set()
    second = await client.search("local", "x")
    assert second.ok and not client.preparing()
    assert queries == [WARM_QUERY, "x"] and launcher.started == 1


@pytest.mark.respx(base_url=BASE)
async def test_failed_first_search_does_not_keep_the_server_preparing(respx_mock):
    down(respx_mock)
    launcher = FakeLauncher(respx_mock)
    respx_mock.post("/search").mock(
        side_effect=[httpx.ReadTimeout("slow"), httpx.Response(200, json=SEARCH_NOW)]
    )
    client = NeuraCPUClient(BASE, launcher=launcher, poll_interval=0.01, ask_wait=1)
    assert (await client.search("local", "x")).ok


@pytest.mark.respx(base_url=BASE)
async def test_server_already_running_is_not_searched_first(respx_mock):
    """自分で起動していない（前から動いている、URL だけの）検索サーバーには余計な検索をしない"""
    respx_mock.get("/health").respond(json=HEALTH_NOW)
    _, queries = searches_with_a_slow_warm_up(respx_mock)
    client = NeuraCPUClient(BASE, launcher=FakeLauncher(respx_mock))
    assert (await client.search("local", "x")).ok
    assert queries == ["x"]


@pytest.mark.respx(base_url=BASE)
async def test_still_starting_turns_into_failure_after_the_limit(respx_mock):
    down(respx_mock)
    launcher = FakeLauncher(respx_mock, comes_up=False)
    client = NeuraCPUClient(
        BASE, launcher=launcher, start_timeout=0.2, poll_interval=0.01, ask_wait=0.05
    )
    assert (await client.search("local", "x")).error_kind == errors.STARTING
    threading.Event().wait(0.25)
    result = await client.search("local", "x")
    assert result.error_kind == errors.START_FAILED and launcher.started == 1


@pytest.mark.respx(base_url=BASE)
async def test_warm_up_waiting_does_not_hold_back_a_question(respx_mock):
    """背景の準備が長く待っていても、質問は自分の待ち時間で返る"""
    down(respx_mock)
    launcher = FakeLauncher(respx_mock, comes_up=False)
    client = NeuraCPUClient(
        BASE, launcher=launcher, start_timeout=5, poll_interval=0.01, ask_wait=0.05
    )
    warmed = []
    warm = threading.Thread(target=lambda: warmed.append(client.ensure_started()))
    warm.start()
    try:
        began = time.monotonic()
        result = await client.search("local", "x")
        assert result.error_kind == errors.STARTING
        assert time.monotonic() - began < 2
        assert launcher.started == 1
    finally:
        respx_mock.get("/health").respond(json=HEALTH_NOW)
        warm.join(timeout=5)
    # 背景の準備は待ち続け、準備ができた所で使える状態になる
    assert warmed and warmed[0].chunks == HEALTH_NOW["chunks"]


async def test_config_error_is_reported_without_network():
    result = await NeuraCPUClient(BASE, config_error="設定がありません").search("local", "x")
    assert result.error_kind == errors.NOT_CONFIGURED and result.error == "設定がありません"


def settings_like(url="", root=Path("C:/nowhere/NeuraCPU"), port=18765, sources=()):
    return SimpleNamespace(
        neuracpu_url=url,
        neuracpu_root=root,
        neuracpu_port=port,
        neuracpu_profile=DEFAULT_PROFILE,
        neuracpu_sources=sources,
    )


def test_settings_without_url_start_neuracpu_from_its_folder():
    client = client_from_settings(settings_like(port=19999, sources=(Path("manual.html"),)))
    assert client.base_url == "http://127.0.0.1:19999"
    assert isinstance(client.launcher, LocalLauncher) and client.launcher.port == 19999
    assert client.launcher.profile_path == DEFAULT_PROFILE
    assert client.launcher.source_override == [Path("manual.html")]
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
    monkeypatch.setattr(
        launcher_module, "SERVER_PROFILE", tmp_path / "data" / "search_profile.toml"
    )
    # テストの偽のプロセスに taskkill / killpg を送らない
    monkeypatch.setattr(service_command, "stop_process_tree", lambda process: process.terminate())


UV = str(Path("C:/tools/uv.exe"))


def fake_neuracpu(tmp_path) -> Path:
    root = tmp_path / "NeuraCPU"
    scripts = "Scripts" if sys.platform == "win32" else "bin"
    python = "python.exe" if sys.platform == "win32" else "python"
    (root / ".venv" / scripts).mkdir(parents=True)
    (root / ".venv" / scripts / python).write_text("")
    return root


def write_profile(tmp_path, text=None) -> Path:
    path = tmp_path / "knowledge_search.toml"
    path.write_text(
        text
        if text is not None
        else 'sources = ["a.md", "docs"]\n[search]\nchunk_chars = 250\nmin_sparse = 11.0\n',
        encoding="utf-8",
    )
    return path


def run_launcher(launcher, uv=UV):
    """起動して、渡したコマンドと引数を返す（プロセスは作らない）"""
    calls = []

    class Process:
        pid = 4321

        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout):
            return 0

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return Process()

    launcher.start(popen=popen, uv=uv)
    return calls


def sources_in(command) -> list:
    return [command[i + 1] for i, a in enumerate(command) if a == "--source"]


def test_launcher_uses_the_neuracpu_serve_command(tmp_path, monkeypatch):
    """NeuraCPU の SPEC.md 4.3 の起動コマンド。.venv の場所は渡さない"""
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "picarx-venv"))
    root = fake_neuracpu(tmp_path)
    launcher = LocalLauncher(
        root, 18800, write_profile(tmp_path), sources=[tmp_path / "a.md", tmp_path / "docs"]
    )
    calls = run_launcher(launcher)
    command, kwargs = calls[0]
    assert command[:10] == [
        UV,
        "run",
        "--project",
        str(root),
        "--no-sync",
        "python",
        "-X",
        "utf8",
        "-m",
        "neuracpu",
    ]
    assert command[10] == "serve"
    assert command[command.index("--port") + 1] == "18800"
    assert command[command.index("--instance") + 1] == "picarx"
    assert command[command.index("--profile") + 1] == str(launcher_module.SERVER_PROFILE)
    assert command[command.index("--owner-pid") + 1] == str(os.getpid())
    assert command[command.index("--batch-threads") + 1] == "auto"
    assert "--cache-file" not in command
    assert not any(".venv" in part for part in command)
    assert sources_in(command) == [str(tmp_path / "a.md"), str(tmp_path / "docs")]
    assert kwargs["cwd"] == str(root) and kwargs["stderr"] == subprocess.STDOUT
    assert "VIRTUAL_ENV" not in kwargs["env"]
    assert launcher.running()
    launcher.close()
    assert "terminate" in calls and not launcher.running()


def test_an_old_neuracpu_that_rejects_auto_threads_is_named_as_old():
    output = "neuracpu serve: error: argument --batch-threads: invalid int value: 'auto'"
    assert "新しく" in service_command.setup_problem(output, "serve")


def test_launcher_without_uv_is_a_start_failure(tmp_path, monkeypatch):
    # 従来の起動（.venv の Python で search_server.py）へは戻らない
    monkeypatch.setattr(service_command, "find_uv", lambda: None)
    launcher = LocalLauncher(fake_neuracpu(tmp_path), 18765, write_profile(tmp_path))
    with pytest.raises(SearchServiceError) as error:
        run_launcher(launcher, uv=None)
    assert error.value.kind == errors.START_FAILED and "uv sync" in str(error.value)


def test_launcher_without_the_folder_is_not_configured(tmp_path):
    with pytest.raises(SearchServiceError) as error:
        LocalLauncher(tmp_path / "missing", 18765).start()
    assert error.value.kind == errors.NOT_CONFIGURED


def test_launcher_that_cannot_spawn_is_a_start_failure(tmp_path):
    root = fake_neuracpu(tmp_path)

    def popen(*_, **__):
        raise PermissionError("denied")

    launcher = LocalLauncher(root, 18765)
    with pytest.raises(SearchServiceError) as error:
        launcher.start(popen=popen)
    assert error.value.kind == errors.START_FAILED and not launcher.running()


def test_launcher_hands_the_search_settings_to_neuracpu(tmp_path):
    """プロファイルの [search] だけを、型を保って NeuraCPU の --profile へ書き出す"""
    root = fake_neuracpu(tmp_path)
    profile = write_profile(
        tmp_path,
        'sources = ["docs"]\n[search]\nchunk_chars = 250\nmin_sparse = 11.0\ntable_cells = false\n',
    )
    command, _ = run_launcher(LocalLauncher(root, 18765, profile))[0]
    written = Path(command[command.index("--profile") + 1])
    assert tomllib.loads(written.read_text(encoding="utf-8")) == {
        "chunk_chars": 250,
        "min_sparse": 11.0,
        "table_cells": False,
    }
    assert isinstance(tomllib.loads(written.read_text(encoding="utf-8"))["min_sparse"], float)


def test_launcher_uses_the_profile_sources_from_the_picarx_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(search_profile, "PROJECT_ROOT", tmp_path)
    root = fake_neuracpu(tmp_path)
    profile = write_profile(tmp_path)
    command, _ = run_launcher(LocalLauncher(root, 18765, profile))[0]
    # 相対パスは PiCarX のフォルダ（load_profile の base の既定）から解決する
    assert sources_in(command) == [
        str(search_profile.PROJECT_ROOT / "a.md"),
        str(search_profile.PROJECT_ROOT / "docs"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "sources = [",  # TOML として読めない
        'sources = "docs"\n',  # 並びでない
        'paths = ["docs"]\n',  # 知らない項目
        "[search]\nthresholds = [0.5, 0.6]\n",  # 文字・数・真偽でない
        "[search]\nmin_dense = nan\n",
    ],
)
def test_launcher_with_a_broken_profile_is_not_configured(tmp_path, text):
    root = fake_neuracpu(tmp_path)
    launcher = LocalLauncher(root, 18765, write_profile(tmp_path, text))
    with pytest.raises(SearchServiceError) as error:
        run_launcher(launcher)
    assert error.value.kind == errors.NOT_CONFIGURED and "NEURACPU_PROFILE" in str(error.value)
    assert not launcher.running()


def test_launcher_without_the_profile_is_not_configured(tmp_path):
    root = fake_neuracpu(tmp_path)
    with pytest.raises(SearchServiceError) as error:
        run_launcher(LocalLauncher(root, 18765, tmp_path / "missing.toml"))
    assert error.value.kind == errors.NOT_CONFIGURED


def test_picarx_profile_keeps_the_measured_search_settings():
    """PiCar-X の資料で決めた値を、NeuraCPU の既定値に頼らず明示している"""
    profile = search_profile.load_profile(DEFAULT_PROFILE)
    assert profile.search == {
        "chunk_chars": 250,
        "chunk_overlap": 60,
        "min_dense": 0.5,
        "min_sparse": 11.0,
        "strong_dense": 0.62,
        "table_cells": False,
    }
    root = search_profile.PROJECT_ROOT
    assert profile.sources == (
        root / "python" / "src" / "agents" / "knowledge",
        root / "python" / "src" / "gui" / "web" / "static" / "manual.html",
        root / "python" / "data" / "knowledge",
    )


def started_launcher(tmp_path, log_before=""):
    """起動した後の LocalLauncher（プロセスは作らない）。log_before は前の起動の記録"""
    root = fake_neuracpu(tmp_path)
    launcher_module.DATA_DIR.mkdir(parents=True, exist_ok=True)
    launcher_module.LOG_FILE.write_text(log_before, encoding="utf-8")
    launcher = LocalLauncher(root, 18765, write_profile(tmp_path))
    run_launcher(launcher)
    return launcher


def write_log(text):
    with open(launcher_module.LOG_FILE, "a", encoding="utf-8") as log:
        log.write(text)


def test_profile_refused_by_neuracpu_points_at_picarx_profile(tmp_path):
    launcher = started_launcher(tmp_path)
    write_log(
        "[neuracpu] error: 検索プロファイルを読み込めません: "
        "min_dense は0〜1で指定してください\n"
    )
    reason = launcher.exit_reason()
    assert "min_dense は0〜1" in reason and str(launcher.profile_path) in reason


def test_exit_reason_ignores_earlier_runs(tmp_path):
    old = "No module named neuracpu.__main__\n"
    launcher = started_launcher(tmp_path, log_before=old)
    write_log("Traceback (most recent call last):\nMemoryError\n")
    assert launcher.exit_reason() == ""


def test_old_neuracpu_without_serve_is_explained(tmp_path):
    launcher = started_launcher(tmp_path)
    write_log(
        "No module named neuracpu.__main__; 'neuracpu' is a package and cannot be directly "
        "executed\n"
    )
    assert "python -m neuracpu serve" in launcher.exit_reason()


def test_neuracpu_without_its_dependencies_asks_for_uv_sync(tmp_path):
    launcher = started_launcher(tmp_path)
    write_log(
        "[neuracpu] error: NeuraCPU の依存が入っていません（numpy）。"
        "NeuraCPU のフォルダで uv sync を実行してください\n"
    )
    assert "uv sync" in launcher.exit_reason()


# ------------------------------------------------------------------ api 1.2 の機能

HEALTH_1_2 = {
    **HEALTH_NOW,
    "api": "1.2",
    "features": ["heading", "embed", "web_score"],
    "embedding_id": "bge-m3-1",
}


@pytest.mark.respx(base_url=BASE)
async def test_web_results_far_from_the_question_are_left_out_when_supported(respx_mock):
    respx_mock.get("/health").respond(json=HEALTH_1_2)
    route = respx_mock.post("/search").respond(
        json={"ok": True, "provider": "wikipedia", "results": []}
    )
    client = NeuraCPUClient(BASE)
    await client.search("web", "新しい車を買おうか迷ってる")
    assert json.loads(route.calls.last.request.content)["min_dense"] == WEB_MIN_DENSE
    await client.search("local", "緊急停止は？")
    assert "min_dense" not in json.loads(route.calls.last.request.content)


@pytest.mark.respx(base_url=BASE)
async def test_old_neuracpu_is_asked_as_before(respx_mock):
    respx_mock.get("/health").respond(json=HEALTH_NOW)
    route = respx_mock.post("/search").respond(
        json={"ok": True, "provider": "wikipedia", "results": []}
    )
    client = NeuraCPUClient(BASE)
    await client.search("web", "富士山の高さは？")
    assert "min_dense" not in json.loads(route.calls.last.request.content)
    assert client.embedding_id() == "" and client.embed(["こんにちは"]) is None


@pytest.mark.respx(base_url=BASE)
async def test_headings_and_closeness_are_read(respx_mock):
    item = {"title": "manual.html", "text": "…", "dense": 0.61, "heading": "データ"}
    respx_mock.post("/search").respond(
        json={"ok": True, "provider": "local", "results": [{**item, "heading_id": "cc-data"}]}
    )
    (source,) = (await SearchClient(BASE).search("local", "データは？")).sources
    assert (source.dense, source.heading, source.heading_id) == (0.61, "データ", "cc-data")


@pytest.mark.respx(base_url=BASE)
def test_embedding_is_sent_in_batches(respx_mock):
    respx_mock.get("/health").respond(json=HEALTH_1_2)

    def answer(request):
        texts = json.loads(request.content)["texts"]
        vectors = [[float(t), 0.0] for t in texts]
        return httpx.Response(
            200, json={"ok": True, "embedding_id": "bge-m3-1", "vectors": vectors}
        )

    route = respx_mock.post("/embed").mock(side_effect=answer)
    client = NeuraCPUClient(BASE)
    assert client.embed(["1"]) is None  # まだ準備していない。このために起動もしない
    client.ensure_started()
    made = client.embed([str(i) for i in range(EMBED_BATCH + 3)])
    assert route.call_count == 2 and [v[0] for v in made.vectors] == list(range(EMBED_BATCH + 3))


@pytest.mark.respx(base_url=BASE)
@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, json={"ok": False, "error": "x"}),
        httpx.Response(404),
        httpx.Response(200, json={"ok": True, "embedding_id": "a", "vectors": []}),
    ],
)
def test_embedding_failures_are_quiet(respx_mock, reply):
    respx_mock.get("/health").respond(json=HEALTH_1_2)
    respx_mock.post("/embed").mock(return_value=reply)
    client = NeuraCPUClient(BASE)
    client.ensure_started()
    assert client.embed(["1"]) is None
