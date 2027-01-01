"""機体の構成表の試験。今の機能を組み立てられ、部品を変えると機能と安全の設定が変わること"""

import copy
import re
import tomllib
from pathlib import Path

import pytest

from src import models
from src.e2e.registry import machine as m

RUST = Path(__file__).resolve().parents[2] / "rust" / "src"


@pytest.fixture
def table():
    return tomllib.loads(m.MACHINE_FILE.read_text(encoding="utf-8"))


def available(data):
    return {c.name for c in m.capabilities(m.parse(data)) if c.available}


def without(data, kind):
    data = copy.deepcopy(data)
    data["sensors"] = [s for s in data["sensors"] if s["kind"] != kind]
    return data


def test_picarx_has_what_it_does_today(table):
    assert available(table) == {
        "forward",
        "reverse_on_path",
        "self_drive",
        "look",
        "look_around",
        "heading",
        "battery_guard",
        "listen",
        "speak",
    }
    plan = m.safety_plan(m.load())
    assert plan.forward_allowed and plan.cliff_guard and plan.high_places_allowed
    assert plan.reverse == "path_only"


def test_the_table_matches_the_pi_server_and_the_pc():
    """表と走行サーバーの値がずれたら、どちらかを直す"""

    def rust(file, name):
        text = (RUST / file).read_text(encoding="utf-8")
        return float(re.search(rf"const {name}: \w+ = ([\d.]+);", text).group(1))

    machine = m.load()
    assert machine.sensor("distance", "front").stop_cm == rust(
        "safety/mod.rs", "MIN_SAFE_DISTANCE_CM"
    )
    assert machine.pan_deg == rust("safety/mod.rs", "MAX_PAN_DEG") == models.MAX_PAN_DEG
    assert machine.max_speed == rust("api/handlers.rs", "MAX_SPEED")
    assert machine.min_moving_speed == models.MIN_MOVING_SPEED
    assert machine.cruise_speed == models.DRIVE_SPEED
    steer = models.SteerCommand.model_json_schema()["properties"]["angle"]
    assert (steer["minimum"], steer["maximum"]) == (-machine.max_steer_deg, machine.max_steer_deg)


def test_without_front_distance_it_must_not_drive_forward(table):
    data = without(table, "distance")
    plan = m.safety_plan(m.parse(data))
    assert not plan.forward_allowed and plan.max_speed == 0
    assert not {"forward", "self_drive"} & available(data)


def test_without_floor_sensors_high_places_are_forbidden(table):
    plan = m.safety_plan(m.parse(without(table, "floor")))
    assert plan.forward_allowed and not plan.cliff_guard and not plan.high_places_allowed
    assert any("机の上" in text for text in plan.needs_person)


def test_adding_parts_adds_functions(table):
    table = without(table, "gyro")
    assert not {"reverse", "heading"} & available(table)
    table["sensors"] += [
        {"kind": "distance", "facing": "rear", "stop_cm": 10},
        {"kind": "gyro", "facing": "inside"},
    ]
    assert {"reverse", "heading"} <= available(table)
    assert m.safety_plan(m.parse(table)).reverse == "guarded"


def test_hearing_needs_the_microphone(table):
    assert "listen" in available(table)
    table["audio"]["microphone"] = False
    assert "listen" not in available(table)


def test_another_drive_and_a_fixed_camera(table):
    table["drive"]["kind"] = "differential"
    table["camera"]["pan_deg"] = 0
    assert "spin" in available(table) and "look_around" not in available(table)
    del table["camera"]
    assert not {"look", "self_drive"} & available(table)


@pytest.mark.parametrize(
    "path, value",
    [
        (("drive", "kind"), "wings"),
        (("drive", "max_speed"), 200),
        (("drive", "min_moving_speed"), 80),  # 普段の速度より速い
        (("drive", "cruise_speed"), "速い"),
        (("camera", "pan_deg"), -5),
    ],
)
def test_a_wrong_table_is_refused(table, path, value):
    table[path[0]][path[1]] = value
    with pytest.raises(m.MachineError):
        m.parse(table)


def test_a_distance_sensor_needs_a_stop_distance(table):
    del table["sensors"][0]["stop_cm"]
    with pytest.raises(m.MachineError):
        m.parse(table)


def test_command_explains_what_is_missing(capsys, tmp_path):
    assert m.main([]) == 0
    assert "足りない物: 後ろ向きの距離センサー" in capsys.readouterr().out
    assert m.main(["--file", str(tmp_path / "none.toml")]) == 1
