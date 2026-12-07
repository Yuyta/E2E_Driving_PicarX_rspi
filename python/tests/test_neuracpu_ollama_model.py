"""会話のモデルの登録を NeuraCPU の登録コマンドに任せるテスト。

コマンドは python -m neuracpu ollama-register。

約束は NeuraCPU の SPEC.md「4.3」。PiCar-X は GGUF のパスや Modelfile を持たない。
"""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from src.neuracpu import ollama_model
from src.neuracpu.ollama_model import ensure_ollama_model, parse_register_output

OLLAMA = "http://127.0.0.1:11434"
UV = str(Path("C:/tools/uv.exe"))


@pytest.fixture(autouse=True)
def fake_settings(monkeypatch, tmp_path):
    (tmp_path / "NeuraCPU").mkdir()
    monkeypatch.setattr(
        ollama_model,
        "settings",
        SimpleNamespace(
            neuracpu_model="neuracpu-qwen2.5-3b",
            neuracpu_model_key="qwen-3b",
            neuracpu_root=tmp_path / "NeuraCPU",
            ollama_base_url=OLLAMA,
        ),
    )


def tags(respx_mock, *names):
    respx_mock.get(f"{OLLAMA}/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": n} for n in names]})
    )


def recorder(stdout="", stderr="", returncode=0):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    return run, calls


@pytest.mark.parametrize("name", ["neuracpu-qwen2.5-3b", "neuracpu-qwen2.5-3b:latest"])
def test_existing_model_does_not_call_neuracpu(respx_mock, name):
    tags(respx_mock, name)
    run, calls = recorder()
    result = ensure_ollama_model(run=run, uv=UV)
    assert result.ok and result.status == "exists" and calls == []


def test_missing_model_is_registered_by_the_neuracpu_command(respx_mock, tmp_path, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "picarx-venv"))
    tags(respx_mock, "qwen3.5:4b")
    line = {"ok": True, "status": "created", "name": "neuracpu-qwen2.5-3b", "message": ""}
    run, calls = recorder(stdout="creating...\n" + json.dumps(line) + "\n")
    result = ensure_ollama_model(run=run, uv=UV)
    assert result.ok and result.status == "created"
    command, kwargs = calls[0]
    root = tmp_path / "NeuraCPU"
    assert command == [
        UV, "run", "--project", str(root), "--no-sync", "python", "-X", "utf8", "-m", "neuracpu",
        "ollama-register", "--model", "qwen-3b", "--name", "neuracpu-qwen2.5-3b",
        "--ollama-url", OLLAMA,
    ]  # fmt: skip
    assert not any(".gguf" in part or "Modelfile" in part for part in command)
    assert kwargs["cwd"] == str(root) and "VIRTUAL_ENV" not in kwargs["env"]


def test_ollama_down_is_reported_without_calling_neuracpu(respx_mock):
    respx_mock.get(f"{OLLAMA}/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    run, calls = recorder()
    result = ensure_ollama_model(run=run, uv=UV)
    assert not result and result.status == "ollama_unavailable" and calls == []


def test_without_uv_the_user_is_told_what_to_do(respx_mock, monkeypatch):
    tags(respx_mock)
    monkeypatch.setattr(ollama_model.service_command, "find_uv", lambda: None)
    run, calls = recorder()
    result = ensure_ollama_model(run=run)
    assert result.status == "no_uv" and "uv" in result.message and calls == []


@pytest.mark.parametrize("status", ["missing_model", "ollama_unavailable", "failed"])
def test_neuracpu_failures_keep_their_status(status):
    line = json.dumps({"ok": False, "status": status, "name": "x", "message": "理由"})
    result = parse_register_output(1, line + "\n")
    assert not result and result.status == status and result.message == "理由"


def test_old_neuracpu_without_the_command_is_explained():
    stderr = (
        "No module named neuracpu.__main__; 'neuracpu' is a package and cannot be directly "
        "executed\n"
    )
    result = parse_register_output(1, "", stderr)
    assert result.status == "too_old" and "新しく" in result.message


def test_neuracpu_without_dependencies_asks_for_uv_sync():
    stderr = (
        "[neuracpu] error: NeuraCPU の依存が入っていません（numpy）。uv sync を実行してください\n"
    )
    result = parse_register_output(3, "", stderr)
    assert result.status == "failed" and "uv sync" in result.message


def test_unreadable_output_is_a_failure_with_its_last_line():
    result = parse_register_output(1, "", "Traceback ...\nRuntimeError: boom\n")
    assert result.status == "failed" and "RuntimeError: boom" in result.message
