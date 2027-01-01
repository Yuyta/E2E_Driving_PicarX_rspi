"""登録した機体に、機体の窓口でつなぐ。通信の仕方は構成表の `adapter` で決まる

使い方（様子を読むだけで、機体は動かない）:
    uv run python -m src.e2e.registry.connect
    uv run python -m src.e2e.registry.connect --id sim-two-wheel
"""

import argparse
import math
import sys
from typing import List, Optional

from src.e2e.registry import machines
from src.e2e.registry.machine import Machine, MachineError, load, parse
from src.robot import sim
from src.robot.picarx import PicarxRobot
from src.robot.port import Robot, RobotError, View

SIM = "sim-"


def load_machine(machine_id: str) -> Machine:
    name = machine_id.removeprefix(SIM)
    if machine_id.startswith(SIM) and name in sim.BODIES:
        return parse(sim.table(name))
    return load(machines.machine_file(machine_id))


def connect(machine: Machine) -> Robot:
    if machine.adapter == "sim":
        return sim.SimRobot(sim.BODIES[machine.id.removeprefix(SIM)])
    if machine.adapter == "picarx":
        if machine.id != machines.current():
            # 接続先は「設定」の1つだけなので、別の機体を動かしてしまう
            raise RobotError(f"今の接続先は {machine.id} ではありません")
        return PicarxRobot(machine.max_steer_deg)
    raise RobotError(f"{machine.name} を動かす窓口がまだありません（adapter: {machine.adapter}）")


def describe(machine: Machine, view: View) -> str:
    def number(value, unit):
        return (
            "読めない" if value is None else "遠い" if value == math.inf else f"{value:.1f}{unit}"
        )

    lines = [f"{machine.name}（{machine.id}）: {'動いている' if view.moving else '止まっている'}"]
    titles = {"front": "前", "rear": "後ろ"}
    for way, value in view.distance_cm.items():
        lines.append(f"  {titles[way]}の距離: {number(value, 'cm')}")
    if machine.sensor("gyro"):
        lines.append(f"  向きの変わる速さ: {number(view.turn_rate_dps, '°/s')}")
    if machine.sensor("wheels"):
        rolled = "読めない" if view.wheel_cm is None else "{:.1f} / {:.1f}cm".format(*view.wheel_cm)
        lines.append(f"  車輪が進んだ長さ（左 / 右）: {rolled}")
    if machine.sensor("floor"):
        state = {None: "読めない", True: "段差", False: "床"}[view.cliff]
        lines.append(f"  床: {state}")
    if machine.sensor("battery"):
        lines.append(f"  電池: {number(view.battery_v, 'V')}")
    lines += [f"  {way} は断られる: {reason}" for way, reason in view.blocked.items()]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read the machine through the common port")
    parser.add_argument("--id", help="Machine (default: the one in the settings)")
    args = parser.parse_args(argv)
    try:
        machine = load_machine(args.id or machines.current())
        # 見るだけなので close は呼ばない（人が動かしている時に、止める指令を送ってしまう）
        print(describe(machine, connect(machine).view()))
    except (MachineError, RobotError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
