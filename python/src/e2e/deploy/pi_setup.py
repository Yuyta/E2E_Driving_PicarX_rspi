"""Pi の設定を1回だけ行う: 走行サーバーのサービスの設置と、入口を絞ること（ssh、利用者が実行する）

管理者のパスワードが要るので、ターミナルで利用者が実行する。パスワードは Pi の sudo が聞き、
この道具は読まない。Control Center のジョブからは使えない。

- `scripts/pi/install-service.sh`: 走行サーバーを systemd のサービスにする（モデルは読み取りだけ）
- `scripts/pi/install-lockdown.sh`: SSH を鍵だけにし、家の LAN の外からの接続を断つ

入口を絞った後、この道具が新しい接続で入り直せた時だけ本採用にする。入り直せなければ、Pi が60秒で
元に戻す。

使い方:
    uv run python -m src.e2e.deploy.pi_setup
    uv run python -m src.e2e.deploy.pi_setup --undo_lockdown
"""

import argparse
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, Optional

try:
    from .pi import resolve_host
    from .pi_server import SSH_OPTIONS
except ImportError:
    from src.e2e.deploy.pi import resolve_host
    from src.e2e.deploy.pi_server import SSH_OPTIONS

SCRIPTS = Path(__file__).resolve().parents[4] / "scripts/pi"
FILES = ("install-service.sh", "picarx.service", "install-lockdown.sh", "lan-only.nft")
REMOTE = "~/picarx/setup"
POLL_SEC = 1.0


def ssh(host: str, script: str, *options: str) -> List[str]:
    return ["ssh", *SSH_OPTIONS, *options, host, script]


def send(host: str) -> None:
    for name in FILES:
        data = (SCRIPTS / name).read_bytes().replace(b"\r\n", b"\n")
        script = f"mkdir -p {REMOTE} && cat > {REMOTE}/{name}"
        subprocess.run(ssh(host, script), input=data, check=True)


def confirm(host: str, stop: threading.Event) -> None:
    """Pi が待っている間に、新しい接続で入れたら知らせる。前からの接続では確かめたことにならない"""
    script = f"test -e {REMOTE}/waiting && touch {REMOTE}/ok"
    while not stop.wait(POLL_SEC):
        done = subprocess.run(ssh(host, script), stdin=subprocess.DEVNULL, capture_output=True)
        if done.returncode == 0:
            return


def setup(host: str, undo: bool) -> int:
    send(host)
    if undo:
        steps = "sh install-lockdown.sh undo"
    else:
        steps = "sh install-service.sh && sh install-lockdown.sh"
    print("Pi の管理者のパスワードを聞かれたら入力してください（入力しても画面には出ません）")
    stop = threading.Event()
    if not undo:
        threading.Thread(target=confirm, args=(host, stop), daemon=True).start()
    try:
        done = subprocess.run(ssh(host, f'cd {REMOTE} && sudo sh -c "{steps}"', "-t"))
    finally:
        stop.set()
    subprocess.run(ssh(host, f"rm -rf {REMOTE}"), stdin=subprocess.DEVNULL)
    return done.returncode


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="One-time setup of the Pi (asks for its password)")
    parser.add_argument("--host", help="ssh destination (default: PICARX_SSH_HOST)")
    parser.add_argument("--undo_lockdown", action="store_true", help="Undo install-lockdown.sh")
    args = parser.parse_args(argv)
    if not sys.stdin.isatty():
        print("パスワードを入力できるターミナルで実行してください", file=sys.stderr)
        return 2
    try:
        return setup(resolve_host(args.host), args.undo_lockdown)
    except (subprocess.CalledProcessError, OSError, ValueError) as error:
        print(f"設定できませんでした: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
