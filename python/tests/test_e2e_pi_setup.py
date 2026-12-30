"""Pi の1回だけの設定（サービスの設置と、入口を絞ること）"""

import shutil
import subprocess
import threading
from types import SimpleNamespace

import pytest

from src.e2e.deploy import pi_setup


class FakeSsh:
    """ssh の代わり。Pi が待ち始めるまでは、確かめの接続を失敗させる"""

    def __init__(self, ready_after=2, sudo_code=0):
        self.scripts, self.inputs = [], {}
        self.tries, self.ready_after, self.sudo_code = 0, ready_after, sudo_code
        self.confirmed = threading.Event()

    def __call__(self, cmd, **kwargs):
        assert cmd[0] == "ssh" and "BatchMode=yes" in cmd
        script = cmd[-1]
        self.scripts.append(script)
        if "cat >" in script:
            self.inputs[script.rsplit("/", 1)[1]] = kwargs["input"]
        elif "touch" in script:
            self.tries += 1
            if self.tries < self.ready_after:
                return SimpleNamespace(returncode=1)
            self.confirmed.set()
        elif "sudo" in script:
            assert "-t" in cmd, "パスワードを聞けない"
            if "undo" not in script:
                assert self.confirmed.wait(5), "入り直せたと知らせていない"
            return SimpleNamespace(returncode=self.sudo_code)
        return SimpleNamespace(returncode=0)


def run(monkeypatch, fake, *args):
    monkeypatch.setattr(pi_setup.subprocess, "run", fake)
    monkeypatch.setattr(pi_setup, "POLL_SEC", 0.01)
    monkeypatch.setattr(pi_setup.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    return pi_setup.main(["--host", "car", *args])


def test_setup_sends_the_files_and_confirms_with_a_new_connection(monkeypatch):
    fake = FakeSsh()
    assert run(monkeypatch, fake) == 0
    assert set(fake.inputs) == set(pi_setup.FILES)
    # Windows の改行のままだと、sh が読めない
    assert all(b"\r" not in data and data for data in fake.inputs.values())
    sudo = next(script for script in fake.scripts if "sudo" in script)
    assert sudo.index("install-service.sh") < sudo.index("install-lockdown.sh")
    assert fake.tries == 2
    assert fake.scripts[-1] == f"rm -rf {pi_setup.REMOTE}"


def test_undo_does_not_wait_for_a_connection(monkeypatch):
    fake = FakeSsh()
    assert run(monkeypatch, fake, "--undo_lockdown") == 0
    assert fake.tries == 0
    assert not any("install-service.sh &&" in script for script in fake.scripts)


def test_the_result_on_the_pi_is_reported(monkeypatch):
    assert run(monkeypatch, FakeSsh(sudo_code=1)) == 1


def test_it_refuses_to_run_where_a_password_cannot_be_typed(monkeypatch):
    fake = FakeSsh()
    monkeypatch.setattr(pi_setup.subprocess, "run", fake)
    monkeypatch.setattr(pi_setup.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert pi_setup.main(["--host", "car"]) == 2
    assert fake.scripts == []


@pytest.mark.skipif(shutil.which("sh") is None, reason="sh がない")
@pytest.mark.parametrize("name", [n for n in pi_setup.FILES if n.endswith(".sh")])
def test_the_scripts_are_valid_shell(name):
    data = (pi_setup.SCRIPTS / name).read_bytes().replace(b"\r\n", b"\n")
    checked = subprocess.run(["sh", "-n"], input=data, capture_output=True)
    assert checked.returncode == 0, checked.stderr


def test_the_lockdown_cannot_shut_the_owner_out():
    script = (pi_setup.SCRIPTS / "install-lockdown.sh").read_text("utf-8")
    # 鍵がなければ始めない。確かめるまで自動起動にしない。先に読まれる名前で置く
    assert script.index("authorized_keys") < script.index("PasswordAuthentication no")
    assert script.index('while [ ! -e "$HERE/ok" ]') < script.index("systemctl enable")
    assert "/etc/ssh/sshd_config.d/10-picarx.conf" in script
    rules = (pi_setup.SCRIPTS / "lan-only.nft").read_text("utf-8")
    assert "policy drop" in rules and "ct state established,related accept" in rules
