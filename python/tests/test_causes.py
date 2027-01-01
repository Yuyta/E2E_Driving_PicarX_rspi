"""症状から原因を選ぶ知識（ROADMAP の M10 の5番）"""

import json
import re
from pathlib import Path

import pytest

from src.e2e.calibration import causes, procedures
from src.e2e.calibration import run as cli
from src.e2e.registry import machines
from src.e2e.registry.connect import load_machine

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def own_data(tmp_path, monkeypatch):
    monkeypatch.setattr(machines, "DATA", tmp_path)
    return tmp_path


def ids(machine, symptom):
    return [item.cause.id for item in causes.candidates(load_machine(machine), symptom)]


def test_the_table_is_consistent():
    knowledge = causes.load()
    for symptom in knowledge.symptoms:
        assert any(symptom in cause.symptoms for cause in knowledge.causes), symptom
    for cause in knowledge.causes:
        assert cause.look and cause.fix
    assert all(item.note and item.machine for item in knowledge.evidence)


@pytest.mark.parametrize(
    "old, new",
    [
        ('symptoms = ["front_jumps"]', 'symptoms = ["typo"]'),
        ('drive = ["ackermann"]', 'drive = ["legs"]'),
        ('result = "ruled_out"', 'result = "maybe"'),
        ('cause = "side_echo"', 'cause = "nothing"'),
    ],
)
def test_a_wrong_name_in_the_table_is_refused(tmp_path, old, new):
    text = causes.CAUSES_FILE.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "causes.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError):
        causes.load(path)


def test_every_symptom_the_procedures_give_is_in_the_table():
    source = Path(procedures.__file__).read_text(encoding="utf-8")
    known = causes.load().symptoms
    assert set(procedures.ENDED.values()) <= set(known)
    given = {name for name in known if re.search(rf'"{name}"', source)}
    # 人が見て気づく物だけは、手順からは出ない
    assert set(known) - given == {"leaning", "trim_worn"}


def test_causes_fit_the_parts_of_the_machine():
    assert "steering_slack" in ids("picar-x", "uneven")
    assert "steering_slack" not in ids("sim-two-wheel", "uneven")  # 舵がない
    assert "wheel_size" in ids("sim-two-wheel", "leaning")
    assert "wheel_size" not in ids("picar-x", "leaning")
    assert "dark_floor" not in ids("sim-two-wheel", "refused")  # 床を見るセンサーがない


def test_what_was_seen_on_this_machine_comes_first():
    here = causes.candidates(load_machine("picar-x"), "one_side")
    assert here[0].cause.id == "wheel_drag" and here[0].rank == 1
    assert here[-1].cause.id == "push_wheel_slip" and here[-1].rank == 5  # 前に違った
    there = causes.candidates(load_machine("sim-two-wheel"), "one_side")
    # 1台の経験は、ほかの機体では「別の機体で確かめた」まで
    assert there[0].cause.id == "wheel_drag" and there[0].rank == 3
    assert {e.machine for e in there[0].evidence} == {"picar-x"}
    assert next(c for c in there if c.cause.id == "push_wheel_slip").rank == 4


def test_what_a_person_found_changes_the_order(own_data):
    car = load_machine("picar-x")
    causes.record(car, "uneven", "slippery_floor", "confirmed", "床を変えたら直った")
    first = causes.candidates(car, "uneven")[0]
    assert first.cause.id == "slippery_floor" and first.evidence[0].note == "床を変えたら直った"
    causes.record(car, "uneven", "slippery_floor", "ruled_out")  # 後で違うと分かった
    assert ids("picar-x", "uneven")[-1] == "slippery_floor"
    (own_data / causes.FOUND_FILE).open("a", encoding="utf-8").write('{"cause": ')
    assert ids("picar-x", "uneven")[-1] == "slippery_floor"  # 書きかけの行は飛ばす


def test_only_real_and_sensible_findings_are_kept(own_data):
    with pytest.raises(ValueError, match="模擬"):
        causes.record(load_machine("sim-two-wheel"), "uneven", "slippery_floor", "confirmed")
    for symptom, cause, result in (
        ("reversed", "slippery_floor", "confirmed"),
        ("uneven", "nothing", "confirmed"),
        ("uneven", "slippery_floor", "maybe"),
    ):
        with pytest.raises(ValueError):
            causes.record(load_machine("picar-x"), symptom, cause, result)
    assert not (own_data / causes.FOUND_FILE).exists()


def test_the_symptom_comes_from_the_last_calibration(own_data):
    assert causes.latest_report("picar-x") is None and causes.symptom_of(None) is None
    folder = own_data / "calibrations"
    folder.mkdir()

    def write(name, outcomes):
        (folder / name).write_text(json.dumps({"outcomes": outcomes}), encoding="utf-8")

    write("20270102_000000.json", [{"status": "kept", "numbers": {"outside": 4}}])
    assert causes.symptom_of(causes.latest_report("picar-x")) == "uneven"  # 症状を残す前の記録
    write("20270103_000000.json", [{"status": "stopped", "symptom": "one_side"}])
    (folder / "20270104_000000.json").write_text("{", encoding="utf-8")
    assert causes.symptom_of(causes.latest_report("picar-x")) == "one_side"
    write("20270105_000000.json", [{"status": "done", "symptom": "", "numbers": {"outside": 0}}])
    assert causes.symptom_of(causes.latest_report("picar-x")) is None


def test_a_simulated_fault_leads_to_its_cause(capsys):
    """模擬の機体に入れた不具合（左の車輪の引きずり）を、答えを教えずに選べる"""
    assert cli.main(["--id", "sim-dragging"]) == 1
    out = capsys.readouterr().out
    assert "症状: 片側の車輪だけが動いて" in out
    assert out.index("引きずっている（座金") < out.index("空回りしているか")


def test_a_simulated_machine_can_be_calibrated_from_the_command_line(capsys):
    """前の面が見えないと走らない守りを足した後、置き場所が遠すぎて必ず止まっていた"""
    cli.main(["--id", "sim-small-steer"])
    out = capsys.readouterr().out
    assert "面が見えない" not in out and "まっすぐ走る補正" in out and "保存" in out


def test_the_command_lists_the_symptoms_or_explains_one(capsys):
    assert causes.main(["--id", "sim-two-wheel"]) == 0
    assert "one_side" in capsys.readouterr().out
    assert causes.main(["--id", "sim-two-wheel", "--symptom", "one_side"]) == 0
    assert "別の機体で確かめた" in capsys.readouterr().out
    assert causes.main(["--symptom", "nothing"]) == 1
