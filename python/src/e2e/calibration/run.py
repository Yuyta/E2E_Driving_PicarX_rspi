"""機体に自分で校正させる（ROADMAP の M10 の4番）

始める前に人がすること: 平らな床に置き、前の平らな面へ向ける。両側と後ろが空いていることを見て、
終わるまで近くで見ている。柔らかい物と細い脚は、距離センサーに映らないことがある。

使い方:
    uv run python -m src.e2e.calibration.run                          # 手順書を見る（動かない）
    uv run python -m src.e2e.calibration.run --id sim-small-steer     # 模擬の機体で行う
    uv run python -m src.e2e.calibration.run --i-understand-the-car-will-move

結果は、機体のデータのフォルダの `calibrations/<日時>.json` に残る（模擬の機体は残さない）。
"""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src import local_settings
from src.e2e.calibration import causes
from src.e2e.calibration.procedures import (
    DONE,
    IMPROVED,
    MARGIN_CM,
    RUN_CM,
    Outcome,
    Session,
    calibrate,
    plan,
)
from src.e2e.calibration.trim import trim_for
from src.e2e.deploy.pi import resolve_host, resolve_pi_bin
from src.e2e.registry import machines
from src.e2e.registry.connect import connect, load_machine
from src.e2e.registry.machine import Machine, MachineError
from src.robot.port import RobotError

FARTHEST_CM = 145.0  # 前の平らな面までの、置いてよい一番遠い所
MOST_CAUSES = 3  # 画面に出す原因の数。残りは Control Center の「機体」で見る


def describe_plan(machine: Machine) -> str:
    lines = [f"{machine.name}（{machine.id}）の校正の手順書"]
    for number, (procedure, missing) in enumerate(plan(machine), 1):
        lines.append(f"{number}. {procedure.title}")
        lines.append(f"   合格: {procedure.passes}")
        lines.append(f"   行えない（足りない物: {missing}）" if missing else "   行える")
    if where := placement(machine):
        lines += ["", f"置き方: {where}"]
    return "\n".join(lines)


def placement(machine: Machine) -> str:
    """始める前の置き方。行える手順がなければ空"""
    front = machine.sensor("distance", "front")
    if not front or all(missing for _, missing in plan(machine)):
        return ""
    low = front.stop_cm + MARGIN_CM + RUN_CM + 10
    return f"前の平らな面まで {low:.0f}〜{FARTHEST_CM:.0f}cm。両側 40cm と後ろ 50cm に物を置かない"


def save_report(machine: Machine, session: Session, outcomes: List[Outcome]) -> Path:
    folder = machines.data_dir(machine.id) / "calibrations"
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = folder / f"{now:%Y%m%d_%H%M%S}.json"
    report = {
        "machine": machine.id,
        "at": now.isoformat(timespec="seconds"),
        "outcomes": [asdict(outcome) for outcome in outcomes],
        "runs": session.log,
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Let the machine calibrate itself (M10)")
    parser.add_argument("--id", help="Machine (default: the one in the settings)")
    parser.add_argument("--host", help="SSH host (default: the one in the settings)")
    parser.add_argument("--pi_bin", help="Driving server on the machine")
    parser.add_argument("--i-understand-the-car-will-move", action="store_true", dest="confirmed")
    args = parser.parse_args(argv)
    try:
        machine = load_machine(args.id or machines.current())
        print(describe_plan(machine))
        simulated = machine.adapter == "sim"
        if not simulated and not args.confirmed:
            print("\n機体を走らせるには --i-understand-the-car-will-move を付けてください")
            return 0
        if all(missing for _, missing in plan(machine)):
            print("\nこの機体で行える手順がありません", file=sys.stderr)
            return 1
        robot = connect(machine)
        host = pi_bin = None
        if simulated:
            robot.front_cm, robot.rear_cm = FARTHEST_CM - 5, 100.0  # 人の置き方と同じにする
        else:
            local_settings.load()
            host, pi_bin = resolve_host(args.host), resolve_pi_bin(args.pi_bin)
        trim = trim_for(machine, robot, host, pi_bin)
        # 前の起動で足した設定（直進の補正、段差の検知を切る）を残さない
        trim.restart()
        session = Session(machine, robot, trim)
        outcomes: List[Outcome] = []
        try:
            print("")
            outcomes = calibrate(session)
            symptom = causes.symptom_of({"outcomes": [asdict(outcome) for outcome in outcomes]})
            if symptom:
                print("\n" + causes.describe(machine, symptom, MOST_CAUSES))
            last = outcomes[-1]
            changed = last.numbers.get("trim_before") != last.numbers.get("trim_after")
            if last.status in (DONE, IMPROVED) and changed:
                for line in trim.keep(last.why):
                    print(line)
        finally:
            if not simulated:
                print(f"記録: {save_report(machine, session, outcomes)}")
            robot.close()
    except (MachineError, RobotError, ValueError, SystemExit) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0 if all(outcome.status == DONE for outcome in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
