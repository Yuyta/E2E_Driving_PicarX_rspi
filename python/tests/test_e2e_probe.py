"""機体の自動の登録と、機体ごとの記録の分け方（ROADMAP の M10）"""

import json
import re
import tomllib
from types import SimpleNamespace

import pytest

from src.e2e.deploy import pi
from src.e2e.registry import body, lineage, machine, machines, probe
from src.e2e.training import provenance
from src.e2e.training.dataset import DrivingDataset

# 2027-01-01 に PiCar-X から読んだ値（番号は仮の物）
PICARX = {
    "computer": "Raspberry Pi 5 Model B Rev 1.1",
    "hardware": "a" * 16,
    "i2c": [0x14, 0x68],
    "who": 0x68,
    "cameras": ["ov5647"],
    "capture": ["USB PnP Sound Device"],
    "playback": ["snd_rpi_hifiberry_dac"],
    "files": ["/opt/picar-x/picar-x.conf"],
}
UNKNOWN = {
    "computer": "Raspberry Pi 4",
    "hardware": "b" * 16,
    "i2c": [],
    "who": None,
    "cameras": [],
    "capture": [],
    "playback": [],
    "files": [],
}
WORKING = {"distance": True, "floor": True, "battery": True}
KITS = probe.load_kits()
REAL = tomllib.loads(machines.machine_file("picar-x").read_text(encoding="utf-8"))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(machines, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(machines, "DATA", tmp_path / "data")
    monkeypatch.setattr(machines, "KNOWN_FILE", tmp_path / "data" / "machines.json")
    (tmp_path / "configs").mkdir()
    return tmp_path


def draft_of(seen, working=WORKING, **answers):
    return probe.make_draft(seen, working, probe.match_kit(seen, KITS), answers)


@pytest.mark.parametrize("working", [WORKING, None])
def test_picarx_needs_no_answers_and_matches_the_registered_table(working):
    draft = draft_of(PICARX, working)
    assert not draft.questions
    assert probe.differences(REAL, draft.table) == ([], [], [])
    a, b = machine.parse(REAL), machine.parse(draft.table)
    assert machine.safety_plan(a) == machine.safety_plan(b)
    assert machine.capabilities(a) == machine.capabilities(b)
    assert draft.sources["sensors.gyro"] == probe.AUTO
    assert draft.sources["sensors.distance"] == (probe.AUTO if working else probe.KIT)


def test_a_sensor_that_gives_no_value_is_not_registered():
    draft = draft_of(PICARX, {**WORKING, "floor": False})
    assert "floor" not in {s["kind"] for s in draft.table["sensors"]}
    assert any("床のセンサー" in note for note in draft.notes)


def test_something_else_at_the_gyro_address_is_not_a_gyro():
    draft = draft_of({**PICARX, "who": 0x00})
    assert "gyro" not in {s["kind"] for s in draft.table["sensors"]}


def test_an_unknown_machine_starts_slow_and_asks_only_what_it_cannot_find():
    draft = draft_of(UNKNOWN, None)
    assert len(draft.questions) == 2  # 名前と足回り
    with pytest.raises(probe.ProbeError, match="足回り"):
        probe.register(draft, UNKNOWN, "rover")
    draft = draft_of(UNKNOWN, None, id="rover", **{"drive.kind": "differential"})
    assert not draft.questions and draft.sources["drive.kind"] == probe.PERSON
    rover = machine.parse(draft.table)
    assert rover.max_speed == 30
    assert not machine.safety_plan(rover).forward_allowed  # 前を測れないので前進させない
    with pytest.raises(probe.ProbeError, match="drive.knd"):
        draft_of(UNKNOWN, None, **{"drive.knd": "differential"})


def test_registering_a_new_machine_keeps_it_apart_from_picarx(home):
    draft = draft_of(UNKNOWN, None, id="rover", **{"drive.kind": "differential"})
    probe.register(draft, UNKNOWN, "pi@rover")
    assert machine.load(machines.machine_file("rover")).drive_kind == "differential"
    assert [v["id"] for v in body.load_versions(machines.body_file("rover"))] == ["b1"]
    assert machines.of_host("pi@rover") == "rover" and machines.of_hardware("b" * 16) == "rover"
    assert machines.of_host("pi@other") == "picar-x"
    assert machines.data_dir("rover") == home / "data" / "machines" / "rover"
    assert machines.data_dir("picar-x") == home / "data"
    assert not machines.machine_file("picar-x").exists()
    assert "b" * 16 in machines.KNOWN_FILE.read_text(encoding="utf-8")


def register_without_gyro(home):
    table = {**REAL, "sensors": [s for s in REAL["sensors"] if s["kind"] != "gyro"]}
    draft = draft_of({**PICARX, "i2c": [0x14]})
    assert probe.differences(table, draft.table) == ([], [], [])
    probe.register(draft, PICARX, "pi@car")
    # 前の日に登録したことにする（同じ分には、次の版を足せない）
    file = machines.body_file("picar-x")
    text = re.sub(r'since = ".*?"', 'since = "2026-12-31T15:21"', file.read_text(encoding="utf-8"))
    file.write_text(text + "motor_balance = 3\n", encoding="utf-8")


def test_an_added_gyro_makes_a_new_body_version_by_itself(home):
    register_without_gyro(home)
    before = machines.machine_file("picar-x").read_text(encoding="utf-8").rstrip("\n")
    probe.register(draft_of(PICARX), PICARX, "pi@car")
    after = machines.machine_file("picar-x").read_text(encoding="utf-8")
    assert after.startswith(before)  # 今ある所は書き換えない
    assert machine.load(machines.machine_file("picar-x")).sensor("gyro")
    first, second = body.load_versions(machines.body_file("picar-x"))
    assert second["id"] == "b2" and second["calibration"] == {"motor_balance": 3}
    assert set(second["equipment"]) - set(first["equipment"]) == {"MPU-6050（I2C の 0x68）"}
    probe.register(draft_of(PICARX), PICARX, "pi@car")  # 変わっていなければ、版は増えない
    assert len(body.load_versions(machines.body_file("picar-x"))) == 2


def test_a_missing_part_is_asked_about_not_removed(home):
    register_without_gyro(home)
    before = machines.machine_file("picar-x").read_text(encoding="utf-8")
    with pytest.raises(probe.ProbeError, match="floor down.*配線"):
        probe.register(draft_of(PICARX, {**WORKING, "floor": False}), PICARX, "pi@car")
    assert machines.machine_file("picar-x").read_text(encoding="utf-8") == before


def test_a_second_car_of_the_same_kit_gets_its_own_name(home):
    assert probe.free_id("picar-x") == "picar-x"
    machines.remember("picar-x", "a" * 16, "pi@car")
    assert probe.free_id("picar-x") == "picar-x-2"


def test_a_broken_list_of_machines_is_not_taken_as_picarx(home):
    machines.KNOWN_FILE.parent.mkdir()
    machines.KNOWN_FILE.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="machines.json"):
        machines.of_host("pi@car")


@pytest.mark.parametrize("bad", ["", "../x", "A", "a/b", "-a"])
def test_a_machine_name_cannot_leave_its_folder(bad):
    with pytest.raises(ValueError):
        machines.data_dir(bad)


def test_look_reads_over_ssh_and_reports_a_failure():
    def answer(out):
        return lambda *a, **k: SimpleNamespace(stdout=out, returncode=0)

    line = ("banner\nPROBE" + json.dumps(PICARX) + "\n").encode()
    assert probe.look("pi@car", KITS, run=answer(line)) == PICARX
    with pytest.raises(probe.ProbeError):
        probe.look("pi@car", KITS, run=answer(b""))


# ---------------------------------------------------------------- 記録


def session(root, name, machine_id=None):
    folder = root / name
    (folder / "images").mkdir(parents=True)
    (folder / "labels.jsonl").write_text("", encoding="utf-8")
    if machine_id:
        record = {"machine": machine_id, "id": "b1"}
        (folder / "body.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_old_records_belong_to_picarx_and_other_machines_do_not_mix(home, tmp_path):
    old = session(tmp_path, "20261112_235654")
    mine = session(tmp_path, "20270102_000000", "picar-x")
    rover = session(tmp_path, "20270102_000001", "rover")
    assert provenance.body_record([old, mine])["machine"] == "picar-x"
    assert provenance.body_record([rover])["machine"] == "rover"
    DrivingDataset([old, mine], annotations=False)
    with pytest.raises(machines.MachineMismatch, match="picar-x, rover"):
        DrivingDataset([old, rover], annotations=False)


def test_lineage_reads_the_versions_of_the_right_machine(home):
    body.add_version(machines.body_file("rover"), "b1", "rover", "2027-01-01")
    picarx = [{"id": "b1", "fingerprint": "x", "since_dt": None}]
    sessions = [{"session_id": "s", "body_recorded": {"machine": "rover", "id": "b1"}}]
    lineage._attach_bodies(picarx, sessions, [])
    assert sessions[0]["machine"] == "rover" and sessions[0]["body_version"] == "b1"


def test_a_model_is_not_sent_to_another_machine(home, tmp_path, monkeypatch, capsys):
    model = tmp_path / "v001"
    model.mkdir()
    (model / "metadata.json").write_text("{}", encoding="utf-8")
    machines.remember("rover", "b" * 16, "pi@rover")
    assert pi.check_machine(model, "pi@car") is None
    calls = []
    monkeypatch.setattr(pi, "_record", lambda *a: calls.append(a))
    monkeypatch.setattr(pi, "push", lambda *a, **k: pytest.fail("送ってはいけない"))
    args = ["--host", "pi@rover", "push", "--model_dir", str(model), "--skip_gate", "試験"]
    assert pi.main(args) == 1
    assert "rover へ送れません" in capsys.readouterr().err and calls[0][2] is False
