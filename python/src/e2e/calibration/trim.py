"""まっすぐ走るための補正を、機体に保存する（ROADMAP の M10）

補正は窓口の `turn` と同じ単位（−1〜1、正が右）で扱う。前輪の舵の機体では舵の中心、左右の車輪の差で
曲がる機体では左右の差になる。どこへどう書くかは機体ごとに違うので、ここだけに置く。
"""

import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Protocol

from src.e2e.deploy.pi_server import ssh_command, start_script, stop_script
from src.e2e.registry import body
from src.robot.port import Robot, RobotError
from src.robot.sim import SimRobot

WAIT_S = 20.0


class Trim(Protocol):
    step: float  # 変えられる最小の幅

    def read(self) -> float:
        """保存してある値"""
        ...

    def save(self, value: float) -> None:
        """保存し、次の走行から効くようにする。できなければ RobotError"""
        ...

    def restart(self) -> None:
        """保存した値だけが効く、いつもの状態で始める"""
        ...

    def keep(self, note: str) -> List[str]:
        """測り直して合格した値を、機体の記録に残す。したことを返す"""
        ...


class SimTrim:
    def __init__(self, robot: SimRobot, step: float = 0.005):
        self._robot = robot
        self.step = step

    def read(self) -> float:
        return self._robot.trim

    def save(self, value: float) -> None:
        self._robot.trim = value

    def restart(self) -> None:
        pass

    def keep(self, note: str) -> List[str]:
        return []


class PicarxTrim:
    """Pi の `~/.env` の `DIR_SERVO_OFFSET`の行（舵の中心、度）だけを書き換え、起動し直す"""

    KEY = "DIR_SERVO_OFFSET"

    def __init__(
        self,
        robot,
        host: str,
        pi_bin: str,
        max_steer_deg: int,
        body_file: Path,
        run: Callable = subprocess.run,
    ):
        self._robot, self._host, self._pi_bin = robot, host, pi_bin
        self._full = max_steer_deg
        self._body_file = body_file
        self._run = run
        self.step = 1 / max_steer_deg

    def _ssh(self, script: str) -> str:
        done = self._run(ssh_command(self._host, script), capture_output=True, timeout=60)
        if done.returncode != 0:
            why = done.stderr.decode("utf-8", "replace").strip()[-300:]
            raise RobotError(f"機体の設定を扱えません: {why}")
        return done.stdout.decode("utf-8", "replace")

    def _degrees(self) -> int:
        # .env には合言葉もあるので、この行だけを読む
        found = re.findall(
            rf"^{self.KEY}=(-?\d+)\s*$", self._ssh(f"grep '^{self.KEY}=' ~/.env"), re.M
        )
        if len(found) != 1:
            raise RobotError(f"~/.env に {self.KEY} の行が1つだけある形にしてください")
        return int(found[0])

    def read(self) -> float:
        return self._degrees() / self._full

    def save(self, value: float) -> None:
        degrees = round(value * self._full)
        self._ssh(f"sed -i 's/^{self.KEY}=.*/{self.KEY}={degrees}/' ~/.env")
        if self._degrees() != degrees:
            raise RobotError("補正の値を書き換えられませんでした")
        self.restart()

    def restart(self) -> None:
        self._ssh(stop_script(self._pi_bin))
        self._ssh(start_script(self._pi_bin, False))
        self._robot.forget()
        deadline = time.monotonic() + WAIT_S
        while True:
            try:
                self._robot.view()
                return
            except RobotError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)

    def keep(self, note: str) -> List[str]:
        """車体の版を足す。前の版は書き換えない"""
        versions = body.load_versions(self._body_file)
        last = versions[-1]
        used = {version["id"] for version in versions}
        number = len(versions) + 1
        while f"b{number}" in used:
            number += 1
        degrees = self._degrees()
        version = body.add_version(
            self._body_file,
            f"b{number}",
            f"自律校正で舵の中心を {degrees}° に",
            since=datetime.now().isoformat(timespec="seconds"),
            equipment=last["equipment"],
            calibration={**last["calibration"], "dir_servo_offset": degrees},
            notes=note,
        )
        return [f"車体の版 {version['id']} を作りました"]


def trim_for(machine, robot: Robot, host: Optional[str] = None, pi_bin: str = "") -> Trim:
    if machine.adapter == "sim":
        return SimTrim(robot)
    if machine.adapter == "picarx" and host:
        from src.e2e.registry import machines

        return PicarxTrim(
            robot, host, pi_bin, machine.max_steer_deg, machines.body_file(machine.id)
        )
    raise RobotError("この機体に補正を保存する方法がまだありません")
