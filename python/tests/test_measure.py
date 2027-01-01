"""測り方の自動選択と照合（ROADMAP の M10）。模擬の機体の本当の値と比べる"""

import math
from dataclasses import replace

import pytest

from src.e2e.calibration import measure as m
from src.e2e.calibration.record import AFTER, BEFORE, MOVING, SETTLING, Trace, record
from src.e2e.registry.connect import load_machine
from src.robot import sim
from src.robot.port import FAR, View


def drive(name, power=40.0, turn=0.0, seconds=2.0, faults=None, front_cm=140.0, seed=0):
    body = replace(sim.BODIES[name], **(faults or {}))
    robot = sim.SimRobot(body, front_cm=front_cm, rear_cm=60.0, seed=seed)
    trace = record(
        robot,
        seconds,
        lambda _t: (power, turn),
        camera="camera" in body.sensors,
        settle_s=4.0 if body.lag_s > 0.5 else 2.0,
    )
    return robot, trace, m.measure(load_machine(f"sim-{name}"), trace)


def by_method(result):
    return {reading.method: reading for reading in result.readings}


# ---------------------------------------------------------------- 選ぶ


def usable(name, quantity):
    machine = load_machine(name)
    return [method.name for method, missing in m.options(machine, quantity) if not missing]


def test_methods_follow_the_parts_not_the_name():
    assert usable("picar-x", m.HEADING) == ["gyro", "photo", "flow"]
    assert usable("picar-x", m.TRAVEL) == ["front"]
    assert usable("sim-two-wheel", m.HEADING) == ["wheels"]
    assert usable("sim-heavy-four", m.TRAVEL) == ["front", "rear"]
    assert usable("sim-no-heading", m.HEADING) == []
    text = m.describe_options(load_machine("sim-no-heading"))
    assert "向きの変化: 測れない" in text and "足りない物: ジャイロ" in text


def test_a_size_that_is_not_known_is_asked_for_instead_of_guessed():
    machine = replace(load_machine("sim-all-sensors"), track_cm=None, hfov_deg=None)
    missing = {method.name: lack for method, lack in m.options(machine, m.HEADING)}
    assert missing["gyro"] == ""
    assert "間隔" in missing["wheels"] and "画角" in missing["photo"]


# ---------------------------------------------------------------- 本当の値と比べる


@pytest.mark.parametrize("name", list(sim.BODIES))
@pytest.mark.parametrize("seed", range(3))
def test_every_value_is_within_its_own_error(name, seed):
    power = 30.0 if name == "heavy-four" else 50.0
    for sign in (1, -1):
        robot, _, results = drive(name, sign * power, seed=seed)
        truth = {m.HEADING: robot.heading_deg, m.TRAVEL: sum(robot._rolled) / 2}
        for quantity, value in truth.items():
            result = results[quantity]
            assert result.trust != m.CONFLICT
            for reading in result.readings:
                if reading.value is not None:
                    assert abs(reading.value - value) <= reading.error, (quantity, reading)


def test_right_is_positive_and_backward_is_negative_for_every_method():
    _, _, results = drive("all-sensors", 40, seconds=1.0)
    heading = by_method(results[m.HEADING])
    assert all(heading[name].value > 2 for name in ("gyro", "wheels", "photo", "flow"))
    _, _, results = drive("all-sensors", -40)
    for quantity in (m.TRAVEL, m.SPEED):
        assert results[quantity].value < -5
        assert all(r.value < 0 for r in results[quantity].readings if r.value is not None)


# ---------------------------------------------------------------- 照合


def test_matching_sensors_are_checked_and_a_single_one_says_so():
    _, _, results = drive("all-sensors")
    assert {r.trust for r in results.values()} == {m.CHECKED}
    _, _, results = drive("small-steer", 50, seconds=1.0)
    assert results[m.HEADING].trust == m.SINGLE and "照合していない" in results[m.HEADING].note


def test_a_sensor_that_lies_makes_the_value_unusable():
    _, _, results = drive("all-sensors", 40, 0.4, faults={"gyro_scale": 0.5})
    heading = results[m.HEADING]
    assert heading.trust == m.CONFLICT and heading.value is None
    assert "gyro と wheels" in heading.note
    # 片側の車輪の空回りは、向きと長さの両方に出る
    _, _, results = drive("all-sensors", 50, faults={"wheel_slip": 0.5})
    assert results[m.HEADING].trust == m.CONFLICT and "wheels だけが外れ" in results[m.HEADING].note


def test_two_values_from_one_camera_are_not_a_check():
    readings = [m.Reading("photo", "camera", 5.0, 1.0), m.Reading("flow", "camera", 30.0, 1.0)]
    result = m.reconcile(m.HEADING, readings)
    assert result.trust == m.SINGLE and result.value == 5.0


def test_two_against_one_is_still_not_used():
    readings = [m.Reading(n, n, v, 1.0) for n, v in (("a", 0.0), ("b", 0.5), ("c", 20.0))]
    result = m.reconcile(m.HEADING, readings)
    assert result.value is None and "c だけが外れている" in result.note


# ---------------------------------------------------------------- 信じてはいけない回


def test_distance_alone_is_not_travel_when_the_heading_is_unknown():
    """向きを測れない機体が曲がると、面へ近づいた分は道のりより短い"""
    _, _, results = drive("no-heading", 50, 0.1)
    assert results[m.TRAVEL].value is None
    assert "向きの変化が分からず" in by_method(results[m.TRAVEL])["front"].why_not


def test_distance_is_not_used_after_a_large_turn():
    _, _, results = drive("heavy-four", 30, 0.3)
    assert abs(results[m.HEADING].value) > m.MAX_TILT_DEG
    assert results[m.TRAVEL].trust == m.NONE


def straight(rate=lambda i: 0.5 + 0.01 * (i % 3), gap=lambda i: 100.0):
    """PiCar-X と同じ部品の、手で作った記録。0.05 秒おき"""
    phases = [BEFORE] * 20 + [MOVING] * 40 + [SETTLING] * 20 + [AFTER] * 20
    return Trace(
        [
            (
                phase,
                View(i * 0.05, phase == MOVING, {"front": gap(i)}, turn_rate_dps=rate(i)),
            )
            for i, phase in enumerate(phases)
        ]
    )


def moving_gap(i):
    return 100.0 - min(max(i - 20, 0), 40)


@pytest.mark.parametrize(
    ("trace", "quantity", "method", "why"),
    [
        (straight(rate=lambda i: 0.5), m.HEADING, "gyro", "固まっている"),
        (straight(rate=lambda i: None if 30 < i < 40 else 0.5 + i % 2), m.HEADING, "gyro", "途切"),
        (straight(rate=lambda i: 9.0 * (i > 9) + i % 2), m.HEADING, "gyro", "動いている"),
        (straight(rate=lambda i: 20.0 * (i > 30)), m.HEADING, "gyro", "まだ回っている"),
        (straight(gap=lambda i: moving_gap(i) + 40 * (i > 40)), m.TRAVEL, "front", "飛んだ"),
        (straight(gap=lambda i: FAR), m.TRAVEL, "front", "測れる面がない"),
        (straight(gap=lambda i: None), m.SPEED, "front", "測れる面がない"),
    ],
)
def test_bad_records_are_named_not_used(trace, quantity, method, why):
    reading = by_method(m.measure(load_machine("picar-x"), trace)[quantity])[method]
    assert reading.value is None and why in reading.why_not


def test_a_single_wrong_echo_does_not_spoil_the_distance():
    trace = straight(gap=lambda i: 20.0 if i == 35 else moving_gap(i))
    results = m.measure(load_machine("picar-x"), trace)
    assert results[m.TRAVEL].value == pytest.approx(40.0, abs=1.0)
    assert results[m.SPEED].value == pytest.approx(20.0, abs=1.0)


# ---------------------------------------------------------------- 記録


def test_a_refused_drive_is_kept_as_the_reason():
    robot, trace, _ = drive("small-steer", 50, front_cm=16.0)
    assert trace.refused == "obstacle" or not robot.crashed
    close = sim.SimRobot(sim.BODIES["small-steer"], front_cm=10.0)
    assert record(close, 1.0, lambda _t: (50, 0)).refused == "obstacle"
    assert close.x == 0


def test_the_robot_is_stopped_when_reading_fails():
    robot = sim.SimRobot(sim.BODIES["small-steer"])
    view = robot.view

    def broken():
        if robot.x > 3:
            raise RuntimeError("切れた")
        return view()

    robot.view = broken
    with pytest.raises(RuntimeError):
        record(robot, 3.0, lambda _t: (50, 0))
    assert view().moving is False


def test_sensors_that_start_late_are_waited_for():
    machine = load_machine("sim-small-steer")
    robot = sim.SimRobot(sim.BODIES["small-steer"])
    view = robot.view

    def late():
        seen = view()
        return replace(seen, turn_rate_dps=None) if robot.now() < 2.5 else seen

    robot.view = late
    trace = record(robot, 0.5, ready=m.readable(machine))
    assert all(v.turn_rate_dps is not None for v in trace.of(BEFORE))
    robot.view = lambda: replace(view(), turn_rate_dps=None)
    assert record(robot, 0.5, ready=m.readable(machine)).views  # 読めないままでも終わる


def test_a_standing_robot_has_a_speed_of_zero():
    trace = straight(gap=lambda i: 100.0 + (i > 50) * 0.3)
    assert m.measure(load_machine("picar-x"), trace)[m.SPEED].value == pytest.approx(0, abs=1)


def test_a_lost_camera_is_not_waited_for_while_moving():
    robot = sim.SimRobot(sim.BODIES["all-sensors"])
    frame, asked = robot.frame, []

    def lost():
        asked.append(robot.now())
        return frame() if robot.now() < 1.5 else None

    robot.frame = lost
    trace = record(robot, 2.0, lambda _t: (40, 0), camera=True)
    assert len([t for t in asked if t >= 1.5]) == 1
    assert trace.frames and not math.isclose(robot.x, 0)


def test_the_tool_moves_only_simulated_machines(monkeypatch, capsys):
    monkeypatch.setattr(m, "connect", lambda _machine: pytest.fail("つないではいけない"))
    assert m.main(["--id", "picar-x", "--power", "40"]) == 1
    assert "模擬の機体だけ" in capsys.readouterr().err
    assert m.main(["--id", "picar-x"]) == 0
