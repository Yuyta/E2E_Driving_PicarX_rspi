"""Pi の走行サーバー（picar-x-rust）を PC から入れ替え、起動、停止、確認する（ssh）

ターミナルで `ssh <Pi の接続先>` してから `./picar-x-rust` を実行していた操作を、
1つのコマンドにする。
Control Center とランチャーのツールからも使う。

- `start`: 走行サーバーを Pi の上で後ろで動かす（ssh を切っても動き続ける）。出力は
  `~/picarx/server.log` に書き、前の記録は `server.log.1` に残す。動いていれば何もしない。
  `--no_cliff_guard` は段差の検知を切る（`PICARX_DISABLE_CLIFF_GUARD=1`。床で走らせる時だけ）
- `stop`: SIGTERM で止める。走行サーバーは自律走行を止めてから終わる
- `status`: 動いているか、段差の検知が有効か、出力の最後の数行
- `log`: 出力の最後の行
- `install`: PC の実行ファイル（既定は `rust/target` の Pi 用のビルド）へ入れ替える。送った中身の
  ハッシュが合い、その Pi で動くと分かってから入れ替え、今までの版は `~/picar-x-rust.old/` に残す。
  走行サーバーが動いている間は断る（古い版が動いたまま、入れ替えたつもりになるのを防ぐ）
- `rollback`: 1つ前の版へ戻す（もう一度行うと、戻す前の版になる）。`--to <版>` で選べる
- `versions`: 今の版と、残してある版（版の名前は、実行ファイルのハッシュの先頭12文字）

Pi に systemd のサービスを設置してあれば（`scripts/pi/install-service.sh`）、`start` と `stop` は
そのサービスを使う。モデルのフォルダが読み取りだけになり、異常終了した時に起動し直す。

ssh はパスワードを聞かない（BatchMode）。Control Center のジョブはパスワードを入力できないので、
鍵でパスワードなしに入れるようにしておく。接続先は `--host`、`PICARX_SSH_HOST`（環境変数か、
Control Center の「設定」で入れた `python/.env`）の順。

使い方:
    uv run python -m src.e2e.deploy.pi_server start
    uv run python -m src.e2e.deploy.pi_server start --no_cliff_guard
    uv run python -m src.e2e.deploy.pi_server stop
    uv run python -m src.e2e.deploy.pi_server install
    uv run python -m src.e2e.deploy.pi_server rollback
    uv run python -m src.e2e.deploy.pi_server --host pi@raspberrypi.local status
"""

import argparse
import posixpath
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

try:
    from .bundle import sha256_file
    from .pi import PI_BIN_ENV, resolve_host, resolve_pi_bin
except ImportError:
    from src.e2e.deploy.bundle import sha256_file
    from src.e2e.deploy.pi import PI_BIN_ENV, resolve_host, resolve_pi_bin

CLIFF_ENV = "PICARX_DISABLE_CLIFF_GUARD"
LOG_DIR = "~/picarx"
LOG_NAME = "server.log"
# パスワードを聞いて止まらないように。X11 の転送は使わない（~/.ssh/config で有効でも警告を出さない）
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ForwardX11=no"]
STOP_WAIT_S = 10
START_WAIT_S = 2
SERVICE = "picarx.service"
# rust/build の `make build` と、CI の成果物 picar-x-rust-pi5 を置く場所
DEFAULT_BINARY = (
    Path(__file__).resolve().parents[4]
    / "rust/target/aarch64-unknown-linux-gnu/release/picar-x-rust"
)
REMOTE_UPLOAD = "/tmp/picar-x-rust.upload"
# 残しておく前の版の数（1つ約19MB）
KEEP_OLD = 5
VERSION_RE = re.compile(r"[0-9a-f]{4,12}")


def remote_path(path: str) -> str:
    """Pi の上のパスを sh の引数にする。先頭の ~/ は $HOME にする（引用符の中では広がらない）"""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def _common(pi_bin: str) -> str:
    """どの操作でも使う変数。NAME は pgrep で探す名前（実行ファイルの名前）"""
    name = posixpath.basename(pi_bin.rstrip("/"))
    return (
        f"BIN={remote_path(pi_bin)}; NAME={shlex.quote(name)}; "
        f'LOG_DIR={remote_path(LOG_DIR)}; LOG="$LOG_DIR"/{LOG_NAME}; '
        f"has_service() {{ systemctl cat {SERVICE} > /dev/null 2>&1; }}; "
        # 段差の検知の状態は、動いている走行サーバーの環境変数から読む
        "cliff_state() { if tr '\\0' '\\n' < /proc/$1/environ 2>/dev/null "
        f"| grep -qx '{CLIFF_ENV}=1'; then echo '段差の検知: 無効（床用）'; "
        "else echo '段差の検知: 有効'; fi; }; "
        # 走行サーバーが起動の時に出すビルドの印（どのコミットの版が動いているか）
        "build_line() { grep 'Build:' \"$LOG\" 2>/dev/null | tail -n 1; }; "
    )


def start_script(pi_bin: str, no_cliff_guard: bool, settings: Sequence[str] = ()) -> str:
    """`settings` は、今回の起動だけに渡す環境変数（`名前=値`）。Pi の `.env` は変えない"""
    values = [*([f"{CLIFF_ENV}=1"] if no_cliff_guard else []), *settings]
    env = "".join(f"{value} " for value in values)
    env_file = "\n".join(values)
    return _common(pi_bin) + (
        'PID=$(pgrep -x "$NAME" | head -n 1); '
        'if [ -n "$PID" ]; then echo "走行サーバーはもう動いています (pid $PID)"; '
        'cliff_state "$PID"; build_line; '
        'echo "設定を変えるには、止めてから起動し直してください"; exit 0; fi; '
        'if [ ! -x "$BIN" ]; then echo "走行サーバーがありません: $BIN" >&2; exit 1; fi; '
        'mkdir -p "$LOG_DIR"; [ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"; '
        # 毎回書き直す。前に床用で起動した設定を、次の起動へ持ち越さない
        f"if has_service; then echo '{env_file}' > \"$LOG_DIR\"/server.env; "
        f"sudo -n systemctl start {SERVICE}; else "
        # .env（PICARX_API_TOKEN）は実行ファイルと同じフォルダから読むので、そこへ移ってから起動する
        'cd "$(dirname "$BIN")" || exit 1; '
        f'{env}setsid nohup "$BIN" > "$LOG" 2>&1 < /dev/null & '
        "fi; "
        f"sleep {START_WAIT_S}; "
        'PID=$(pgrep -x "$NAME" | head -n 1); '
        'if [ -n "$PID" ]; then echo "走行サーバーを起動しました (pid $PID)"; cliff_state "$PID"; '
        'build_line; tail -n 5 "$LOG"; exit 0; fi; '
        'echo "走行サーバーが起動しませんでした。出力:" >&2; tail -n 30 "$LOG" >&2; '
        '[ -d "$BIN.old" ] && echo "入れ替えた直後なら、rollback で前の版に戻せます" >&2; '
        "exit 1"
    )


def stop_script(pi_bin: str) -> str:
    return _common(pi_bin) + (
        'if ! pgrep -x "$NAME" > /dev/null; then echo "走行サーバーは動いていません"; exit 0; fi; '
        # サービスでない起動の仕方で動いている時もあるので、残っていれば直接止める
        f'if has_service; then sudo -n systemctl stop {SERVICE}; fi; pkill -TERM -x "$NAME"; '
        f'i=0; while pgrep -x "$NAME" > /dev/null && [ $i -lt {STOP_WAIT_S * 2} ]; do '
        "sleep 0.5; i=$((i + 1)); done; "
        'if pgrep -x "$NAME" > /dev/null; then echo "走行サーバーが止まりません" >&2; exit 1; fi; '
        'echo "走行サーバーを止めました"; tail -n 3 "$LOG" 2>/dev/null; exit 0'
    )


def status_script(pi_bin: str, lines: int = 10) -> str:
    return _common(pi_bin) + (
        'PID=$(pgrep -x "$NAME" | head -n 1); '
        'if [ -n "$PID" ]; then echo "走行サーバー: 動いています (pid $PID、'
        '起動 $(ps -o lstart= -p "$PID"))"; cliff_state "$PID"; build_line; '
        'else echo "走行サーバー: 動いていません"; fi; '
        f'if [ -f "$LOG" ]; then echo "--- $LOG の最後の {int(lines)} 行"; '
        f'tail -n {int(lines)} "$LOG"; fi; exit 0'
    )


def log_script(pi_bin: str, lines: int) -> str:
    return _common(pi_bin) + (
        f'if [ -f "$LOG" ]; then tail -n {int(lines)} "$LOG"; '
        'else echo "まだ出力の記録がありません ($LOG)"; fi'
    )


def _swap_common(pi_bin: str) -> str:
    """入れ替えと戻しで使う変数と関数。前の版は `<実行ファイル>.old/<ハッシュの先頭12文字>`"""
    return _common(pi_bin) + (
        'OLD="$BIN.old"; NEW="$BIN.new"; '
        'sha_of() { sha256sum "$1" | cut -c 1-12; }; '
        # 新しく残した順。ほかの名前のファイルには触らない
        "olds() { ls -1t \"$OLD\" 2>/dev/null | grep -xE '[0-9a-f]{12}'; }; "
        # 途中で切れた写しを前の版として残さないよう、別の名前で写してから付け替える
        'keep() { [ -f "$BIN" ] || return 0; CUR=$(sha_of "$BIN"); mkdir -p "$OLD" && '
        'cp "$BIN" "$OLD/$CUR.tmp" && chmod 755 "$OLD/$CUR.tmp" && '
        'mv -f "$OLD/$CUR.tmp" "$OLD/$CUR"; }; '
        f"trim() {{ olds | tail -n +{KEEP_OLD + 1} | while read -r f; do "
        'rm -f "$OLD/$f"; echo "一番古い版を消しました: $f"; done; }; '
        # 今の版を残せた時だけ入れ替える。付け替えなので、途中で切れても半端な実行ファイルにならない
        'swap() { if ! keep; then rm -f "$NEW"; '
        'echo "今の版を残せないので、入れ替えませんでした。SD カードの空きを確かめてください" '
        '>&2; exit 1; fi; mv -f "$NEW" "$BIN" || exit 1; trim; }; '
    )


def _refuse_while_running() -> str:
    return (
        'if pgrep -x "$NAME" > /dev/null; then '
        'echo "走行サーバーが動いています。先に止めてください（pi_server stop）" >&2; exit 1; fi; '
    )


def ready_script(pi_bin: str) -> str:
    """送る前に、入れ替えてよいかだけを確かめる"""
    return _common(pi_bin) + _refuse_while_running() + "exit 0"


def install_script(pi_bin: str, digest: str) -> str:
    return (
        _swap_common(pi_bin)
        + f"UP={REMOTE_UPLOAD}; "
        + _refuse_while_running()
        + f'if [ "$(sha256sum "$UP" | cut -c 1-64)" != {shlex.quote(digest)} ]; then rm -f "$UP"; '
        'echo "送る途中で中身が変わりました。入れ替えませんでした" >&2; exit 1; fi; '
        # 同じ版をもう一度入れても、残してある前の版を押し出さない
        'if [ -f "$BIN" ] && cmp -s "$UP" "$BIN"; then rm -f "$UP"; '
        'echo "同じ版がもう入っています ($(sha_of "$BIN"))"; exit 0; fi; '
        'cp "$UP" "$NEW" && chmod 755 "$NEW" || { rm -f "$NEW" "$UP"; exit 1; }; rm -f "$UP"; '
        # サーバーを起動しない `model list` で、この Pi で動くか（機種とライブラリの版）を確かめる
        'if ! timeout 20 "$NEW" model list > /dev/null; then rm -f "$NEW"; '
        'echo "この Pi では動かない実行ファイルです。入れ替えませんでした" >&2; exit 1; fi; '
        'CUR=""; swap; echo "走行サーバーを入れ替えました: ${CUR:-なし} → $(sha_of "$BIN")"; '
        'echo "起動した時の Build の行で、動いている版を確かめてください"; exit 0'
    )


def rollback_script(pi_bin: str, to: str = "") -> str:
    return (
        _swap_common(pi_bin)
        + _refuse_while_running()
        + 'CUR=none; [ -f "$BIN" ] && CUR=$(sha_of "$BIN"); '
        + f"T=$(olds | grep -vx \"$CUR\" | grep '^{to}' | head -n 1); "
        'if [ -z "$T" ]; then echo "戻せる版がありません。versions で確かめてください" >&2; '
        'exit 1; fi; cp "$OLD/$T" "$NEW" && chmod 755 "$NEW" || { rm -f "$NEW"; exit 1; }; '
        'if [ "$(sha_of "$NEW")" != "$T" ]; then rm -f "$NEW"; '
        'echo "残してある版が壊れています: $T。戻しませんでした" >&2; exit 1; fi; '
        'swap; echo "走行サーバーを戻しました: $CUR → $T"; exit 0'
    )


def versions_script(pi_bin: str) -> str:
    return _swap_common(pi_bin) + (
        'CUR=none; if [ -f "$BIN" ]; then CUR=$(sha_of "$BIN"); '
        'echo "* $(sha_of "$BIN")  $(date -r "$BIN" \'+%Y-%m-%d %H:%M\') に入れた（今の版）"; '
        'else echo "走行サーバーがありません: $BIN"; fi; '
        # 戻した後は、今の版と同じ物が残した方にもある。戻せる版だけを出す
        'olds | grep -vx "$CUR" | while read -r f; do '
        'echo "  $f  $(date -r "$OLD/$f" \'+%Y-%m-%d %H:%M\') まで使った"; done; exit 0'
    )


def check_binary(path: Path) -> Optional[str]:
    """送ってよい実行ファイルでなければ、その理由。Pi 用（64bit ARM の ELF）だけを送る"""
    if not path.is_file():
        return (
            f"Pi 用の実行ファイルがありません: {path}\n"
            "rust/build で make build MODEL=5 をするか、CI の成果物 picar-x-rust-pi5 をここへ置く"
        )
    with path.open("rb") as f:
        head = f.read(20)
    # ELF の 18〜19 バイト目が機種（183 = AArch64）
    if head[:4] != b"\x7fELF" or int.from_bytes(head[18:20], "little") != 183:
        return f"Pi 用（64bit ARM）の実行ファイルではありません: {path}"
    return None


def install(host: str, binary: Path, pi_bin: str, run=None) -> int:
    run = run or subprocess.run
    problem = check_binary(binary)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    digest = sha256_file(binary)
    print(f"送る実行ファイル: {binary} ({digest[:12]})")
    code = run_remote(host, ready_script(pi_bin), run)
    if code != 0:
        return code
    print(f"$ scp {binary} {host}:{REMOTE_UPLOAD}")
    if run(["scp", *SSH_OPTIONS, str(binary), f"{host}:{REMOTE_UPLOAD}"]).returncode != 0:
        print("送れませんでした。Pi の走行サーバーは変えていません。", file=sys.stderr)
        return 1
    return run_remote(host, install_script(pi_bin, digest), run)


def _version(text: str) -> str:
    if not VERSION_RE.fullmatch(text):
        raise argparse.ArgumentTypeError("versions に出る版の名前（先頭の4文字以上）")
    return text


def ssh_command(host: str, script: str) -> List[str]:
    return ["ssh", *SSH_OPTIONS, host, script]


def run_remote(host: str, script: str, run=None) -> int:
    run = run or subprocess.run
    print(f"$ ssh {host} …")
    result = run(ssh_command(host, script))
    if result.returncode == 255:
        # ssh 自体の失敗（つながらない、鍵で入れない）
        print(
            f"Pi ({host}) へ ssh で入れませんでした。Pi の電源と Wi-Fi、"
            "鍵でパスワードなしに入れるか（ssh -o BatchMode=yes <接続先> true）を"
            "確かめてください。",
            file=sys.stderr,
        )
    return result.returncode


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Start, stop and check the Pi driving server")
    parser.add_argument("--host", help="ssh destination (default: PICARX_SSH_HOST)")
    parser.add_argument("--pi_bin", help=f"picar-x-rust on the Pi (default: ${PI_BIN_ENV})")
    sub = parser.add_subparsers(dest="command", required=True)
    p_start = sub.add_parser("start", help="Start the server in the background")
    p_start.add_argument(
        "--no_cliff_guard",
        action="store_true",
        help=f"Disable the cliff guard ({CLIFF_ENV}=1). Only for driving on the floor",
    )
    sub.add_parser("stop", help="Stop the server (SIGTERM)")
    p_status = sub.add_parser("status", help="Is it running, cliff guard, last log lines")
    p_status.add_argument("--lines", type=int, default=10)
    p_log = sub.add_parser("log", help="Last lines of the server output")
    p_log.add_argument("--lines", type=int, default=50)
    p_install = sub.add_parser("install", help="Replace the server binary, keeping the old one")
    p_install.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    p_rollback = sub.add_parser("rollback", help="Go back to the server binary used before")
    p_rollback.add_argument("--to", type=_version, help="A name shown by versions")
    sub.add_parser("versions", help="The binary in use and the ones kept")
    args = parser.parse_args(argv)
    args.pi_bin = resolve_pi_bin(args.pi_bin)

    host = resolve_host(args.host)
    if args.command == "install":
        return install(host, args.binary, args.pi_bin)
    if args.command == "start":
        if args.no_cliff_guard:
            print("段差の検知を切って起動します。机の上では走らせないでください。")
        script = start_script(args.pi_bin, args.no_cliff_guard)
    elif args.command == "stop":
        script = stop_script(args.pi_bin)
    elif args.command == "status":
        script = status_script(args.pi_bin, args.lines)
    elif args.command == "rollback":
        script = rollback_script(args.pi_bin, args.to or "")
    elif args.command == "versions":
        script = versions_script(args.pi_bin)
    else:
        script = log_script(args.pi_bin, args.lines)
    return run_remote(host, script)


if __name__ == "__main__":
    sys.exit(main())
