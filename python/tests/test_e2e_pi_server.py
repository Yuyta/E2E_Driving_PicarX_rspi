"""Pi の走行サーバーを PC から起動、停止、確認する（ssh で送る sh の中身と、接続先）"""

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.e2e.deploy import pi, pi_server


class Recorder:
    def __init__(self, code=0):
        self.calls = []
        self.code = code

    def __call__(self, cmd, **_kwargs):
        self.calls.append(cmd)
        return SimpleNamespace(returncode=self.code)


@pytest.fixture(autouse=True)
def no_dotenv(tmp_path, monkeypatch):
    """利用者の python/.env の接続先を読まない"""
    monkeypatch.setattr(pi, "DOTENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv(pi.HOST_ENV, raising=False)


def test_remote_paths_expand_the_home_directory_outside_quotes():
    assert pi_server.remote_path("~/picar-x-rust") == '"$HOME"/picar-x-rust'
    assert pi_server.remote_path("~/a b") == "\"$HOME\"/'a b'"
    assert pi_server.remote_path("/opt/picar-x-rust") == "/opt/picar-x-rust"


def test_start_runs_in_the_background_next_to_its_env_file():
    script = pi_server.start_script("~/picar-x-rust", no_cliff_guard=False)
    assert "NAME=picar-x-rust" in script
    assert 'cd "$(dirname "$BIN")"' in script  # .env を同じフォルダから読む
    assert 'setsid nohup "$BIN" > "$LOG" 2>&1 < /dev/null &' in script
    assert "PICARX_DISABLE_CLIFF_GUARD=1 setsid" not in script
    assert "もう動いています" in script  # 二重に起動しない
    floor = pi_server.start_script("~/picar-x-rust", no_cliff_guard=True)
    assert "PICARX_DISABLE_CLIFF_GUARD=1 setsid nohup" in floor


def test_stop_uses_sigterm_so_the_server_stops_the_autopilot_first():
    script = pi_server.stop_script("~/picar-x-rust")
    assert 'pkill -TERM -x "$NAME"' in script
    assert "-KILL" not in script


def test_an_installed_service_is_used_and_its_floor_setting_is_not_kept():
    normal = pi_server.start_script("~/picar-x-rust", no_cliff_guard=False)
    assert "sudo -n systemctl start picarx.service" in normal
    assert "echo '' > \"$LOG_DIR\"/server.env" in normal
    floor = pi_server.start_script("~/picar-x-rust", no_cliff_guard=True)
    assert "echo 'PICARX_DISABLE_CLIFF_GUARD=1' > \"$LOG_DIR\"/server.env" in floor
    assert "sudo -n systemctl stop picarx.service" in pi_server.stop_script("~/picar-x-rust")


@pytest.mark.skipif(shutil.which("sh") is None, reason="sh がない")
def test_the_scripts_are_valid_shell():
    scripts = [
        pi_server.start_script("~/picar-x-rust", no_cliff_guard=flag) for flag in (True, False)
    ]
    scripts.append(pi_server.stop_script("~/picar-x-rust"))
    scripts.append(pi_server.status_script("~/picar-x-rust"))
    scripts.append(pi_server.ready_script("~/picar-x-rust"))
    scripts.append(pi_server.install_script("~/picar-x-rust", "0" * 64))
    scripts.append(pi_server.rollback_script("~/picar-x-rust", "abcd"))
    scripts.append(pi_server.versions_script("~/picar-x-rust"))
    for script in scripts:
        checked = subprocess.run(["sh", "-n", "-c", script], capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr


def test_the_service_can_only_write_the_records_it_makes():
    root = Path(__file__).parents[2]
    unit = (root / "scripts/pi/picarx.service").read_text("utf-8")
    assert "ProtectHome=read-only" in unit and "ProtectSystem=strict" in unit
    lines = [line for line in unit.splitlines() if line.startswith("ReadWritePaths=")]
    writable = lines[0].removeprefix("ReadWritePaths=").split()
    # 走行サーバーが使うフォルダ（home_dir("runs") など）から、読むだけの物を除いたもの。
    # 足りないと、サービスにした時だけ保存に失敗する
    read_only = {"models", "voice"}
    sources = "".join(p.read_text("utf-8") for p in (root / "rust/src").rglob("*.rs"))
    used = set(re.findall(r'home_dir\("(\w+)"\)', sources))
    assert read_only | {"runs", "clips", "surveys"} <= used
    assert len(lines) == 1
    assert set(writable) == {f"@HOME@/picarx/{name}" for name in used - read_only}
    # フォルダがないとサービスが起動しないので、設置の時に作る
    script = (root / "scripts/pi/install-service.sh").read_text("utf-8")
    for name in used - read_only:
        assert f'"$HOME_DIR/picarx/{name}"' in script


def test_ssh_never_waits_for_a_password(monkeypatch):
    run = Recorder()
    monkeypatch.setattr(pi_server.subprocess, "run", run)
    assert pi_server.main(["--host", "rspi", "status"]) == 0
    cmd = run.calls[0]
    assert cmd[0] == "ssh" and "BatchMode=yes" in cmd and cmd[-2] == "rspi"
    assert "pgrep" in cmd[-1]


def test_host_can_come_from_python_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("PICARX_SSH_HOST=rspi\n", encoding="utf-8")
    monkeypatch.setattr(pi, "DOTENV_PATH", env)
    run = Recorder()
    monkeypatch.setattr(pi_server.subprocess, "run", run)
    assert pi_server.main(["stop"]) == 0
    assert run.calls[0][-2] == "rspi"


def test_a_missing_host_is_an_error():
    with pytest.raises(SystemExit):
        pi_server.main(["status"])


def test_ssh_failure_explains_the_key_setup(monkeypatch, capsys):
    monkeypatch.setattr(pi_server.subprocess, "run", Recorder(code=255))
    assert pi_server.main(["--host", "rspi", "start"]) == 255
    assert "鍵でパスワードなしに入れるか" in capsys.readouterr().err


REAL_RUN = subprocess.run


class FakePi:
    """Pi の代わりのフォルダ。ssh で送る sh を、この PC の sh で本当に動かす"""

    def __init__(self, root: Path, monkeypatch):
        self.home = root / "home"
        self.tools = root / "tools"
        self.upload = root / "upload"
        self.home.mkdir()
        self.tools.mkdir()
        self.bin = self.home / "picar-x-rust"
        self.old = self.home / "picar-x-rust.old"
        self.set_running(False)
        monkeypatch.setattr(pi_server, "REMOTE_UPLOAD", self.upload.as_posix())

    def set_running(self, running: bool):
        pgrep = self.tools / "pgrep"
        answer = "echo 42" if running else "exit 1"
        pgrep.write_text(f"#!/bin/sh\n{answer}\n", encoding="utf-8", newline="\n")
        pgrep.chmod(0o755)

    def sh(self, script: str):
        path = f"{self.tools}{os.pathsep}{os.environ['PATH']}"
        env = {**os.environ, "HOME": self.home.as_posix(), "PATH": path}
        done = REAL_RUN(["sh", "-c", script], env=env, capture_output=True, timeout=60)
        return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")

    def send(self, name: str, works: bool = True) -> str:
        """新しい実行ファイル（の代わりのスクリプト）を送った所まで。中身のハッシュを返す"""
        body = f"#!/bin/sh\n# {name}\nexit {0 if works else 1}\n".encode()
        self.upload.write_bytes(body)
        return hashlib.sha256(body).hexdigest()

    def install(self, name: str, works: bool = True):
        return self.sh(pi_server.install_script("~/picar-x-rust", self.send(name, works)))

    def current(self) -> str:
        return self.bin.read_text(encoding="utf-8").splitlines()[1].removeprefix("# ")

    def kept(self):
        return {p.read_text(encoding="utf-8").splitlines()[1][2:] for p in self.old.iterdir()}


@pytest.fixture
def fake_pi(tmp_path, monkeypatch):
    if shutil.which("sh") is None:
        pytest.skip("sh がない")
    return FakePi(tmp_path, monkeypatch)


def test_installing_keeps_the_old_server_and_rollback_brings_it_back(fake_pi):
    assert fake_pi.install("first")[0] == 0
    code, out = fake_pi.install("second")
    assert code == 0 and "入れ替えました" in out
    assert fake_pi.current() == "second" and fake_pi.kept() == {"first"}
    assert not fake_pi.upload.exists()

    rollback = pi_server.rollback_script("~/picar-x-rust")
    assert fake_pi.sh(rollback)[0] == 0
    assert fake_pi.current() == "first"
    # もう一度行うと、戻す前の版になる
    assert fake_pi.sh(rollback)[0] == 0
    assert fake_pi.current() == "second"


def test_a_server_that_does_not_run_on_this_pi_is_not_installed(fake_pi):
    fake_pi.install("good")
    code, out = fake_pi.install("broken", works=False)
    assert code == 1 and "この Pi では動かない" in out
    assert fake_pi.current() == "good" and not fake_pi.old.exists()


def test_a_damaged_upload_is_not_installed(fake_pi):
    fake_pi.install("good")
    digest = fake_pi.send("new")
    fake_pi.upload.write_bytes(fake_pi.upload.read_bytes()[:-3])
    code, out = fake_pi.sh(pi_server.install_script("~/picar-x-rust", digest))
    assert code == 1 and "送る途中で" in out
    assert fake_pi.current() == "good"


def test_nothing_is_replaced_while_the_server_runs(fake_pi):
    """古い版が動いたまま、入れ替えたつもりになったことがある（2026-11-15）"""
    fake_pi.install("first")
    fake_pi.install("second")
    fake_pi.set_running(True)
    assert fake_pi.sh(pi_server.ready_script("~/picar-x-rust"))[0] == 1
    assert fake_pi.install("third")[0] == 1
    assert fake_pi.sh(pi_server.rollback_script("~/picar-x-rust"))[0] == 1
    assert fake_pi.current() == "second"


def test_installing_the_same_server_again_keeps_the_old_one(fake_pi):
    fake_pi.install("first")
    fake_pi.install("second")
    code, out = fake_pi.install("second")
    assert code == 0 and "同じ版" in out
    assert fake_pi.kept() == {"first"}


def test_an_older_server_can_be_chosen_and_versions_lists_them(fake_pi):
    first = fake_pi.send("first")[:12]
    fake_pi.install("first")
    for name in ("second", "third"):
        fake_pi.install(name)
    code, out = fake_pi.sh(pi_server.versions_script("~/picar-x-rust"))
    lines = out.splitlines()
    assert code == 0 and len(lines) == 3 and lines[0].startswith("* ")
    assert any(line.startswith(f"  {first}") for line in lines[1:])
    assert fake_pi.sh(pi_server.rollback_script("~/picar-x-rust", first[:6]))[0] == 0
    assert fake_pi.current() == "first"
    # 戻した後は、今の版の写しが残した方にもある。戻せる版としては出さない
    lines = fake_pi.sh(pi_server.versions_script("~/picar-x-rust"))[1].splitlines()
    assert len(lines) == 3 and sum(first in line for line in lines) == 1


def test_only_the_newest_old_servers_are_kept_and_other_files_stay(fake_pi, monkeypatch):
    monkeypatch.setattr(pi_server, "KEEP_OLD", 2)
    fake_pi.install("v0")
    fake_pi.old.mkdir()
    note = fake_pi.old / "memo.txt"
    note.write_text("x\n# 人が置いたファイル\n", encoding="utf-8")
    for i in range(1, 5):
        assert fake_pi.install(f"v{i}")[0] == 0
    assert fake_pi.kept() == {"v2", "v3", "人が置いたファイル"}


def test_rollback_without_an_old_server_changes_nothing(fake_pi):
    fake_pi.install("only")
    code, out = fake_pi.sh(pi_server.rollback_script("~/picar-x-rust"))
    assert code == 1 and "戻せる版がありません" in out
    assert fake_pi.current() == "only"


def arm_binary(path: Path, machine: int = 183) -> Path:
    path.write_bytes(b"\x7fELF" + bytes(14) + machine.to_bytes(2, "little") + b"rest")
    return path


def test_install_checks_then_sends_then_swaps(tmp_path):
    binary = arm_binary(tmp_path / "picar-x-rust")
    run = Recorder()
    assert pi_server.install("rspi", binary, "~/picar-x-rust", run=run) == 0
    assert [cmd[0] for cmd in run.calls] == ["ssh", "scp", "ssh"]
    assert run.calls[1][-1] == f"rspi:{pi_server.REMOTE_UPLOAD}"
    assert all("BatchMode=yes" in cmd for cmd in run.calls)
    assert hashlib.sha256(binary.read_bytes()).hexdigest() in run.calls[2][-1]
    # 断られたら送らない
    refused = Recorder(code=1)
    assert pi_server.install("rspi", binary, "~/picar-x-rust", run=refused) == 1
    assert len(refused.calls) == 1


def test_only_a_pi_binary_is_sent(tmp_path, capsys):
    run = Recorder()
    x86 = arm_binary(tmp_path / "x86", machine=62)
    for path in (x86, tmp_path / "missing"):
        assert pi_server.install("rspi", path, "~/picar-x-rust", run=run) == 1
    assert run.calls == []
    assert "64bit ARM" in capsys.readouterr().err


def test_the_version_to_go_back_to_must_look_like_one():
    with pytest.raises(SystemExit):
        pi_server.main(["--host", "rspi", "rollback", "--to", "'; rm -rf ~"])


def test_the_commands_swap_and_restore_the_server_end_to_end(fake_pi, tmp_path, monkeypatch):
    """`install` と `rollback` のコマンドを、ssh と scp の代わりに手元の sh とコピーで通す"""

    def run(cmd, **_kwargs):
        if cmd[0] == "scp":
            shutil.copy(cmd[-2], fake_pi.upload)
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=fake_pi.sh(cmd[-1])[0])

    monkeypatch.setattr(pi_server.subprocess, "run", run)
    # 手元で動かせるスクリプトを送るので、機種の確かめだけ外す（単独の試験は上にある）
    monkeypatch.setattr(pi_server, "check_binary", lambda path: None)
    binary = tmp_path / "picar-x-rust"
    for name in ("first", "second"):
        binary.write_bytes(f"#!/bin/sh\n# {name}\nexit 0\n".encode())
        assert pi_server.main(["--host", "rspi", "install", "--binary", str(binary)]) == 0
        assert fake_pi.current() == name
    assert pi_server.main(["--host", "rspi", "rollback"]) == 0
    assert fake_pi.current() == "first"
