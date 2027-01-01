"""Pi の走行モデルの配置と、走行の記録の取り込み（ssh と scp を使う）

- `push`: ゲート試験（`src.e2e.evaluation.gate`）に合格したモデルだけ、バンドルを作って Pi へ送り、
  Pi の `picar-x-rust model install --activate` で確かめてから使用中にする。次の自律走行の開始から
  使われる。合格しないモデルは理由を表示して送らない。人が `--skip_gate "<理由>"` で明示すれば送れ、
  その理由を配置の記録に残す
- `rollback`: Pi で1つ前に使っていた版へ戻す（1回の操作）
- `list`: Pi にある版の一覧
- `pull-runs`: Pi の走行の記録（`~/picarx/runs`）を `data/runs` へ持ってくる。PC の
  `src.e2e.evaluation.interventions` でモデル別の介入率を集計できる
- `pull-clips`: 安全停止や介入の前後の画像とセンサー値（`~/picarx/clips`）を `data/clips` へ
  持ってくる。室内の写真なので git に入れない（`python/data/` は除外済み）

ssh の接続先は `--host`（例: pi@raspberrypi.local）か、環境変数 `PICARX_SSH_HOST`。ふだんは
Control Center の「設定」で決める（`python/.env` に入る）。パスワードを聞かれたら入力する。
Pi の実行ファイルの場所も `--pi_bin` か `PICARX_PI_BIN`（設定の画面）で変えられる。

使い方:
    uv run python -m src.e2e.deploy.pi push --model_dir models/v006
    uv run python -m src.e2e.deploy.pi push --model_dir models/v006 --skip_gate "<理由>"
    uv run python -m src.e2e.deploy.pi rollback
    uv run python -m src.e2e.deploy.pi pull-runs
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

try:
    from ..evaluation import gate
    from ..registry import machines
    from ..registry.stages import record_deployment
    from .bundle import BundleError, build_bundle
except ImportError:
    from src.e2e.deploy.bundle import BundleError, build_bundle
    from src.e2e.evaluation import gate
    from src.e2e.registry import machines
    from src.e2e.registry.stages import record_deployment

HOST_ENV = "PICARX_SSH_HOST"
PI_BIN_ENV = "PICARX_PI_BIN"
# Pi の実行ファイル（rust/build の make deploy の既定の置き場所）
DEFAULT_PI_BIN = "~/picar-x-rust"
DEFAULT_PI_RUNS = "~/picarx/runs"
DEFAULT_PI_CLIPS = "~/picarx/clips"
REMOTE_TMP = "/tmp/picarx-model-upload"


def _runner(run):
    # 既定値は呼ぶ時に決める（テストで subprocess.run を差し替えられるように）
    return run or subprocess.run


def remote(host: str, command: str, run=None) -> int:
    print(f"$ ssh {host} {command}")
    return _runner(run)(["ssh", host, command]).returncode


def push(host: str, model_dir, pi_bin: str, activate: bool = True, run=None) -> int:
    run = _runner(run)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = build_bundle(model_dir, tmp)
        version = bundle.name
        upload = f"{REMOTE_TMP}/{version}"
        steps: List[List[str]] = [
            ["ssh", host, f"rm -rf {shlex.quote(upload)} && mkdir -p {shlex.quote(REMOTE_TMP)}"],
            ["scp", "-r", str(bundle), f"{host}:{upload}"],
        ]
        for step in steps:
            print("$ " + " ".join(step))
            if run(step).returncode != 0:
                print("Failed. The Pi model was not changed.", file=sys.stderr)
                return 1
    install = f"{pi_bin} model install {shlex.quote(upload)}" + (" --activate" if activate else "")
    code = remote(host, f"{install}; status=$?; rm -rf {shlex.quote(upload)}; exit $status", run)
    if code == 0:
        print(f"Version {version} is on the Pi" + (" and in use." if activate else "."))
    return code


def pull_folder(host: str, pi_folder: str, local: Path, run=None) -> int:
    run = _runner(run)
    local.mkdir(parents=True, exist_ok=True)
    # 既にある記録も上書きする（走行中に途中まで書かれた run.json を最新にする）
    step = ["scp", "-r", f"{host}:{pi_folder}/*", str(local)]
    print("$ " + " ".join(step))
    return run(step).returncode


def check_machine(model_dir, host: str) -> Optional[str]:
    """学習した機体と送り先の機体が違えば、その説明。速さも曲がり方も違うので、飛ばす指定はない"""
    try:
        metadata = json.loads((Path(model_dir) / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # 記録のないモデルは、この後のゲート試験とバンドルが断る
    trained, target = machines.of_record(metadata.get("body")), machines.of_host(host)
    if trained == target:
        return None
    return f"{trained} のデータで学習したモデルは、{target} へ送れません"


def _record(action: str, version: Optional[str], ok: bool, detail: str = "") -> None:
    try:
        record_deployment(action, version, ok, detail=detail)
    except OSError as exc:
        print(f"Could not record the deployment: {exc}", file=sys.stderr)


def check_gate(model_dir, skip_reason: Optional[str], data_dirs, baseline) -> Tuple[bool, str]:
    """送ってよいか、配置の記録に残す説明。ゲート試験をして、結果を `gate.json` に残す"""
    if skip_reason is not None:
        reason = skip_reason.strip()
        if not reason:
            return False, "gate skip needs a reason"
        print(f"ゲート試験を飛ばします（理由: {reason}）", file=sys.stderr)
        return True, f"gate skipped: {reason}"
    try:
        report = gate.gate_model(model_dir, data_dirs, baseline)
    except gate.GateError as e:
        print(f"ゲート試験ができません: {e}", file=sys.stderr)
        return False, f"gate error: {e}"
    print("\n".join(gate.summary_lines(report)))
    if report["passed"]:
        return True, f"gate passed ({report['suite']['cases']} frames)"
    print(
        "ゲート試験に合格しないので Pi へ送りません。どうしても送る時は "
        '--skip_gate "<理由>" を付けてください。',
        file=sys.stderr,
    )
    return False, "gate failed: " + "; ".join(report["reasons"])


# 接続先を python/.env にも書ける（Control Center のジョブは起動した画面の環境変数を引き継ぐので、
# 毎回 --host を書かずに済むように）。テストで差し替えられるよう、置き場所は変数にする
DOTENV_PATH = Path(__file__).resolve().parents[3] / ".env"


def _dotenv_value(key: str) -> Optional[str]:
    if not DOTENV_PATH.is_file():
        return None
    from dotenv import dotenv_values

    return dotenv_values(DOTENV_PATH).get(key) or None


def resolve_host(host: Optional[str]) -> str:
    """接続先: --host、環境変数 PICARX_SSH_HOST、python/.env の PICARX_SSH_HOST の順"""
    host = host or os.environ.get(HOST_ENV) or _dotenv_value(HOST_ENV)
    if not host:
        raise SystemExit(
            f"Pi の ssh の接続先が決まっていません。Control Center の「設定」で {HOST_ENV} を"
            "入れるか、--host（例: pi@raspberrypi.local）を付けてください"
        )
    if host.startswith("-"):
        raise SystemExit(f"ssh の接続先が正しくありません: {host!r}")
    return host


def resolve_pi_bin(pi_bin: Optional[str]) -> str:
    """Pi の実行ファイル: --pi_bin、環境変数 PICARX_PI_BIN、python/.env、既定値の順"""
    return pi_bin or os.environ.get(PI_BIN_ENV) or _dotenv_value(PI_BIN_ENV) or DEFAULT_PI_BIN


def _local(host: str, folder: Optional[str], name: str) -> Path:
    """取り込む先。機体ごとに分け、PiCar-X は今までの data/ のまま"""
    return Path(folder) if folder else machines.data_dir(machines.of_host(host)) / name


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Deploy driving models to the Pi")
    parser.add_argument("--host", help=f"ssh destination (default: ${HOST_ENV})")
    parser.add_argument(
        "--pi_bin", help=f"picar-x-rust on the Pi (default: ${PI_BIN_ENV} or {DEFAULT_PI_BIN})"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_push = sub.add_parser("push", help="Send a model and make it the one in use")
    p_push.add_argument("--model_dir", required=True, help="models/<version>")
    p_push.add_argument("--no_activate", action="store_true", help="Only install it")
    p_push.add_argument(
        "--skip_gate",
        metavar="REASON",
        help="Send without passing the regression gate (the reason is recorded)",
    )
    p_push.add_argument(
        "--gate_data_dir",
        nargs="+",
        default=list(gate.DEFAULT_DATA_DIRS),
        help="Where the gate frames are (data viewer tags)",
    )
    p_push.add_argument(
        "--baseline",
        default="auto",
        help="Model to compare with in the gate: models/<version>, auto or none",
    )
    sub.add_parser("rollback", help="Go back to the version used before")
    sub.add_parser("list", help="List the versions on the Pi")
    p_pull = sub.add_parser("pull-runs", help="Copy the Pi run logs to data/runs")
    p_pull.add_argument("--pi_runs", default=DEFAULT_PI_RUNS)
    p_pull.add_argument("--runs_dir", help="Default: data/runs of the machine")
    p_clips = sub.add_parser("pull-clips", help="Copy the clips around safety stops")
    p_clips.add_argument("--pi_clips", default=DEFAULT_PI_CLIPS)
    p_clips.add_argument("--clips_dir", help="Default: data/clips of the machine")
    args = parser.parse_args(argv)
    args.pi_bin = resolve_pi_bin(args.pi_bin)

    host = resolve_host(args.host)
    if args.command == "push":
        # 来歴に残す（接続先は残さない）。使用中にしない送信は install として残す
        action = "install" if args.no_activate else "push"
        version = Path(args.model_dir).name
        baseline = None if args.baseline.lower() == "none" else args.baseline
        mismatch = check_machine(args.model_dir, host)
        if mismatch:
            print(mismatch, file=sys.stderr)
            _record(action, version, False, mismatch)
            return 1
        ok, gate_detail = check_gate(args.model_dir, args.skip_gate, args.gate_data_dir, baseline)
        if not ok:
            _record(action, version, False, gate_detail)
            return 1
        try:
            code = push(host, args.model_dir, args.pi_bin, activate=not args.no_activate)
        except BundleError as e:
            print(f"Error: {e}", file=sys.stderr)
            _record(action, version, False, f"{gate_detail}; {e}")
            return 1
        _record(action, version, code == 0, gate_detail)
        return code
    if args.command == "rollback":
        code = remote(host, f"{args.pi_bin} model rollback")
        _record("rollback", None, code == 0)
        return code
    if args.command == "list":
        return remote(host, f"{args.pi_bin} model list")
    if args.command == "pull-clips":
        return pull_folder(host, args.pi_clips, _local(host, args.clips_dir, "clips"))
    return pull_folder(host, args.pi_runs, _local(host, args.runs_dir, "runs"))


if __name__ == "__main__":
    sys.exit(main())
