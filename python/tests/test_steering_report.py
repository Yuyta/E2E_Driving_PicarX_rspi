"""記録から、舵が効いているかを比べる（m3_check steering）"""

import json

import pytest

from src.e2e import m3_check

TRIM = {"dir_servo_offset": 6, "motor_balance": 0}


def record(steer, rate, stuck=False, calibration=TRIM):
    return {
        "day": "20261229",
        "steer": steer,
        "rate": rate,
        "stuck": stuck,
        "calibration": calibration,
    }


def test_a_working_car_gets_a_proposal_for_the_steering_center():
    """2026-11-09 の車: 右 +17.5、左 -15.6、まっすぐで少し左へ寄る"""
    lines = m3_check.judge_steering([record(-30, -18.0), record(0, -2.0), record(30, 14.0)])
    assert any(line.startswith("右") and "効いています" in line for line in lines)
    assert lines[-1] == "提案: DIR_SERVO_OFFSET を 6 から 10 にする"
    centered = m3_check.judge_steering([record(-30, -15.0), record(0, 0.0), record(30, 15.0)])
    assert centered[-1] == "舵の中心は合っています"


def test_no_proposal_when_the_wheels_do_not_follow():
    """2026-12-29 の車: 右へ切っても右へ曲がらず、左も弱い。中心を動かしても直らない"""
    lines = m3_check.judge_steering(
        [record(-30, -3.1, True), record(0, -13.8, True), record(30, -2.5, True)]
    )
    assert any("右へ切っても右へ曲がっていません" in line for line in lines)
    assert any(line.startswith("左") and "弱い" in line for line in lines)
    assert not any("提案:" in line for line in lines)
    assert "前輪" in lines[-1]


@pytest.mark.parametrize(
    "records",
    [
        [record(30, 15.0), record(-30, -15.0)],  # 舵0がない
        [record(0, -2.0), record(30, 14.0)],  # 左がない
        [record(-30, -18.0, True), record(0, -2.0, True), record(30, 14.0)],  # 半分より多く動かない
        [record(-30, -35.0), record(0, -20.0), record(30, -5.0)],  # ずれすぎ
        [record(s, r, calibration=None) for s, r in ((-30, -18.0), (0, -2.0), (30, 14.0))],
    ],
)
def test_no_proposal_without_enough_evidence(records):
    assert not any(line.startswith("提案:") for line in m3_check.judge_steering(records))


def test_only_usable_records_are_read_and_trims_are_kept_apart(tmp_path, capsys):
    def write(name, **changes):
        summary = {
            "scenario": "forward",
            "speed": 50,
            "steering_deg": 0,
            "samples": 20,
            "image_valid_ratio": 1.0,
            "yaw_rate_dps": {"p50": -2.0},
            "flags": {},
            "calibration": TRIM,
            **changes,
        }
        (tmp_path / f"{name}.json").write_text(json.dumps({"summary": summary}), encoding="utf-8")

    write("20261229_100000_forward")
    write("20261229_110000_forward", calibration={**TRIM, "motor_balance": 20})
    write("20261229_113000_forward", calibration={**TRIM, "turn_outer_boost": 150})
    write("20261229_120000_still", scenario="still", speed=0)
    write("20261229_130000_forward", speed=35)  # この速さでは這うだけで、比べられない
    write("20261229_140000_forward", yaw_rate_dps={"p50": None})
    (tmp_path / "20261229_150000_speed.json").write_text("[]", encoding="utf-8")
    assert len(m3_check.steering_records(tmp_path)) == 3
    assert m3_check.steering_report(tmp_path) == 0
    out = capsys.readouterr().out
    assert "左右の差 0）" in out and "左右の差 20）" in out
    assert "外側の増速 150%）" in out
    assert m3_check.steering_report(tmp_path / "none") == 1
