"""機体の窓口（ROADMAP の M10）。本物のつなぎと模擬の機体が、同じ約束を守ること"""

import math
from types import SimpleNamespace

import httpx
import pytest

from src.e2e.registry import connect, machine, probe
from src.models import DriveDirection, RobotStatus
from src.robot import sim
from src.robot.picarx import PicarxRobot
from src.robot.port import FAR, Robot, RobotError

STATUS = {
    "mode": "idle",
    "emergency_stop": False,
    "motion": None,
    "steer_angle": 0,
    "blocked": {"forward": None, "backward": None},
    "sensors": {
        "distance": {"cm": 80.0, "age_ms": 1, "far": False},
        "floor": {"values": [900, 900, 900], "age_ms": 1, "cliff": [False, False, False]},
        "battery": {"voltage": 7.8, "percent": 60, "age_ms": 1},
    },
    "cliff": {"guard_enabled": True},
    "reflex": {"hz": 40.0, "max_interval_ms": 25.0},
    "camera": {"running": False, "fps": 0.0, "frames": 0},
    "gyro": {"present": True, "ready": True, "turn_rate_dps": 1.5},
    "latest_event_id": 0,
}


def status(**changes):
    return RobotStatus.model_validate({**STATUS, **changes})


class FakeClient:
    def __init__(self, answer=True, state=None):
        self.calls, self.answer, self.state = [], answer, state or status()

    def get_status_sync(self):
        return self.state

    def steer_sync(self, angle):
        self.calls.append(("steer", angle))
        return True

    def move_sync(self, direction, speed, ttl_ms):
        self.calls.append((direction, speed, ttl_ms))
        return self.answer

    def stop_sync(self):
        self.calls.append("stop")
        return True


def robots():
    yield pytest.param(lambda: PicarxRobot(40, FakeClient()), id="picar-x")
    for name in sim.BODIES:
        yield pytest.param(lambda name=name: sim.SimRobot(sim.BODIES[name]), id=name)


@pytest.mark.parametrize("make", list(robots()))
def test_every_robot_keeps_the_same_promises(make):
    robot = make()
    assert isinstance(robot, Robot)
    assert robot.view().moving is False
    for power, turn in ((101, 0), (-101, 0), (50, 1.1), (50, -1.1), (math.nan, 0), (50, math.nan)):
        with pytest.raises(ValueError):
            robot.drive(power, turn)
    robot.drive(50, 0.5)
    robot.stop()
    robot.close()
    assert robot.view().moving is False


# ---------------------------------------------------------------- PiCar-X


def test_picarx_commands_are_the_same_as_before():
    client = FakeClient()
    robot = PicarxRobot(40, client)
    assert robot.drive(50, 0.0, 400) and robot.drive(50, 0.0, 400)
    assert robot.drive(-45, -0.5, 300)
    assert client.calls == [
        ("steer", 0),
        (DriveDirection.FORWARD, 50, 400),
        (DriveDirection.FORWARD, 50, 400),  # 舵は変わらないので送り直さない
        ("steer", -20),
        (DriveDirection.BACKWARD, 45, 300),
    ]
    client.calls.clear()
    robot.close()
    assert client.calls == ["stop", ("steer", 0)]


def test_picarx_tells_unknown_far_and_refused_apart():
    sensors = {**STATUS["sensors"], "distance": {"cm": None, "age_ms": None, "far": False}}
    blocked = {"forward": "distance_unknown", "backward": None}
    view = PicarxRobot(40, FakeClient(state=status(sensors=sensors, blocked=blocked))).view()
    assert view.distance_cm == {"front": None}
    assert view.blocked == {"forward": "distance_unknown"}
    sensors["distance"] = {"cm": 343.0, "age_ms": 1, "far": True}
    view = PicarxRobot(40, FakeClient(state=status(sensors=sensors))).view()
    assert view.distance_cm == {"front": FAR}
    assert view.turn_rate_dps == 1.5 and view.cliff is False and view.wheel_cm is None
    assert PicarxRobot(40, FakeClient(answer=False)).drive(50) is False


def test_a_lost_connection_is_an_error_not_a_quiet_stop():
    def fail(*_args, **_kwargs):
        raise httpx.ConnectError("x")

    client = SimpleNamespace(get_status_sync=fail, stop_sync=fail, steer_sync=fail)
    robot = PicarxRobot(40, client)
    for action in (robot.view, robot.stop, lambda: robot.drive(50)):
        with pytest.raises(RobotError):
            action()


# ---------------------------------------------------------------- 模擬の機体


def run(robot, power, turn=0.0, seconds=1.0):
    for _ in range(round(seconds / 0.1)):
        robot.drive(power, turn)
        robot.sleep(0.1)


def test_each_sim_turns_its_own_way_and_right_is_positive():
    for name in ("small-steer", "two-wheel", "heavy-four"):
        right, left = (sim.SimRobot(sim.BODIES[name]) for _ in range(2))
        run(right, 50, 0.6)
        run(left, 50, -0.6)
        assert right.heading_deg > 5 > -5 > left.heading_deg, name


def test_hidden_faults_bend_a_straight_drive():
    bent = {}
    for name in sim.BODIES:
        robot = sim.SimRobot(sim.BODIES[name])
        run(robot, 50, seconds=1.5)
        bent[name] = robot.heading_deg
    assert bent["small-steer"] < -3 and bent["two-wheel"] > 3 and bent["heavy-four"] < -3
    assert bent["dragging"] < -3 and abs(bent["no-heading"]) < 0.1


def test_a_sim_stops_by_itself_when_commands_end_and_before_a_wall():
    robot = sim.SimRobot(sim.BODIES["small-steer"])
    robot.drive(50, ttl_ms=300)
    robot.sleep(2.0)
    assert not robot.view().moving
    here = robot.x
    robot.sleep(1.0)
    assert robot.x == pytest.approx(here, abs=0.01)
    close = sim.SimRobot(sim.BODIES["small-steer"], front_cm=60)
    run(close, 50, seconds=6)
    assert not close.crashed and close.view().blocked == {"forward": "obstacle"}
    assert close.drive(50) is False


def test_a_weak_command_does_not_move_it():
    robot = sim.SimRobot(sim.BODIES["small-steer"])
    run(robot, 30)
    assert robot.x == 0


def test_a_heavy_robot_rolls_farther_after_the_stop():
    rolled = {}
    for name in ("small-steer", "heavy-four"):
        robot = sim.SimRobot(sim.BODIES[name], front_cm=900)
        run(robot, 50, seconds=3)
        robot.stop()
        before = robot.x
        robot.sleep(4)
        rolled[name] = robot.x - before
    assert rolled["heavy-four"] > 5 * rolled["small-steer"]


def test_sim_tables_show_the_parts_but_not_the_hidden_faults():
    for name, body in sim.BODIES.items():
        parsed = connect.load_machine(f"sim-{name}")
        assert len(parsed.sensors) == len(set(body.sensors) - {"camera"})
        assert parsed.drive_kind == body.kind
        view = connect.connect(parsed).view()
        assert (view.turn_rate_dps is not None) == (parsed.sensor("gyro") is not None)
        assert (view.wheel_cm is not None) == (parsed.sensor("wheels") is not None)
        assert set(view.distance_cm) == {s.facing for s in parsed.sensors if s.kind == "distance"}


# ---------------------------------------------------------------- つなぐ


def test_connect_refuses_a_machine_that_is_not_the_connected_one(monkeypatch, capsys):
    picarx = connect.load_machine("picar-x")
    monkeypatch.setattr(connect.machines, "current", lambda: "rover")
    with pytest.raises(RobotError, match="接続先"):
        connect.connect(picarx)
    no_adapter = machine.parse({**sim.table("two-wheel"), "adapter": ""})
    with pytest.raises(RobotError, match="窓口"):
        connect.connect(no_adapter)
    assert connect.main(["--id", "sim-two-wheel"]) == 0
    assert "車輪が進んだ長さ" in capsys.readouterr().out
    assert connect.main(["--id", "sim-none"]) == 1


def test_the_connected_robot_is_compared_with_its_record():
    assert probe.parts_note(status(), "picar-x") is None
    missing = probe.parts_note(status(gyro={"present": False}), "picar-x")
    assert "見つかりません" in missing
    assert probe.parts_note({}, "picar-x") is None
