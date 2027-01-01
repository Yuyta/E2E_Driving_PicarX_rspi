import json
import math
import re
from pathlib import Path

import pytest

from src.e2e.mapping import replay as replay_mod
from src.e2e.mapping.occupancy_grid import OccupancyGridMap, odometry_calibration
from src.e2e.mapping.replay import Step, load_steps, replay


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_run(root: Path, run_id="20261201_000000", cycles=None, events=None, labels=None):
    run = root / "runs" / run_id
    write_jsonl(run / "cycles.jsonl", cycles or [])
    (run / "run.json").write_text(json.dumps({"settings": {"ttl_ms": 400}}), encoding="utf-8")
    if events is not None:
        write_jsonl(run / "interventions.jsonl", events)
    if labels is not None:
        write_jsonl(root / "interventions" / run_id / "labels.jsonl", labels)
    return run


def drive(t, speed=50, steer=0, cm=120.0):
    return {"t": t, "phase": "driving", "speed": speed, "steer_deg": steer, "distance_cm": cm}


def test_human_corrections_are_aligned_to_the_takeover_start(tmp_path):
    # PC の時計は Pi と 1000 秒ずれている。引き継ぎの開始（Pi の elapsed_s = 1.0）にそろえる
    run = make_run(
        tmp_path,
        cycles=[drive(0.0), drive(0.5), drive(3.0)],
        events=[{"kind": "human", "takeover_id": 1, "elapsed_s": 1.0}],
        labels=[
            {"timestamp": 5000.0, "takeover_id": 1, "command": {"speed": -50, "steering_deg": 35}},
            {
                "timestamp": 5000.2,
                "takeover_id": 1,
                "command": {"speed": 50, "steering_deg": -10},
                "distance_cm": 80.0,
                "distance_far": True,
            },
        ],
    )
    steps, ttl_ms, skipped = load_steps(run)
    assert ttl_ms == 400 and skipped == []
    assert [(round(s.t, 3), s.source, s.speed) for s in steps] == [
        (0.0, "auto", 50),
        (0.5, "auto", 50),
        (1.0, "human", -50),
        (1.2, "human", 50),
        (3.0, "auto", 50),
    ]
    assert steps[3].distance_cm is None  # 反射がない距離は書かない


def test_takeovers_are_matched_by_the_clock_not_by_their_number(tmp_path):
    # PC は触り直すたびに数えるので、Pi の2回目が PC の3回目になる（2026-11-15 の走行で起きた）
    def hand(takeover, start, seconds):
        return [
            {
                "timestamp": 1000.0 + start + 0.1 * i,
                "takeover_id": takeover,
                "command": {"speed": 50, "steering_deg": 10},
            }
            for i in range(int(seconds * 10))
        ]

    auto = [(0.0, 3.0), (20.0, 30.0), (45.0, 50.0)]
    run = make_run(
        tmp_path,
        cycles=[drive(a + 0.1 * i) for a, b in auto for i in range(int((b - a) * 10))],
        events=[
            {"kind": "human", "takeover_id": 1, "elapsed_s": 3.0, "time": 1003.0},
            {"kind": "human", "takeover_id": 2, "elapsed_s": 30.0, "time": 1030.0},
        ],
        labels=hand(1, 3.1, 2) + hand(2, 12.1, 3) + hand(3, 30.1, 10),
    )
    steps, _, skipped = load_steps(run)
    human = [s.t for s in steps if s.source == "human"]
    assert skipped == [] and len(human) == 150
    assert not any(a <= t < b - 0.15 for t in human for a, b in auto)  # 自律走行とは重ならない
    assert sum(12.0 <= t < 15.2 for t in human) == 30  # Pi に記録のない触り直しも正しい時刻に入る


def test_takeovers_without_a_start_are_skipped(tmp_path):
    run = make_run(
        tmp_path,
        cycles=[drive(0.0)],
        events=[],
        labels=[{"timestamp": 1.0, "takeover_id": 7, "command": {"speed": 50}}],
    )
    steps, _, skipped = load_steps(run)
    assert skipped == [7] and [s.source for s in steps] == ["auto"]


def test_stopped_cycles_do_not_move_and_gaps_are_capped_by_the_ttl(tmp_path):
    grid = OccupancyGridMap(speed_scale=0.01, wheelbase_m=0.2)
    steps = [
        Step(0.0, 50, 0, None, "auto"),
        Step(10.0, 0, 0, 30.0, "auto"),  # 10 秒空いても、動くのは TTL の 0.4 秒だけ
        Step(10.1, 0, 0, 30.0, "auto"),
    ]
    summary = replay(steps, grid, ttl_ms=400)
    assert grid.robot_x == pytest.approx(0.5 * 0.4)
    assert summary.auto_s == pytest.approx(0.4)
    assert summary.path_m == pytest.approx(0.2)


def test_right_steering_turns_the_heading_clockwise_and_drift_adds_left():
    steps = [Step(i * 0.1, 50, 30, None, "auto") for i in range(11)]
    right = replay(steps, OccupancyGridMap(speed_scale=0.01, wheelbase_m=0.2), ttl_ms=400)
    assert right.heading_change_deg < 0 and right.right_turn_s == pytest.approx(1.1)
    straight = [Step(i * 0.1, 50, 0, None, "auto") for i in range(11)]
    drifted = replay(straight, OccupancyGridMap(), ttl_ms=400, drift_dps=10.0)
    assert drifted.heading_change_deg == pytest.approx(11.0, abs=0.01)


def test_calibration_comes_from_the_motion_config(tmp_path):
    config = tmp_path / "motion.toml"
    config.write_text("[checker]\nspeed_cm_s_per_unit = 0.25\n[map]\nwheelbase_cm = 20.0\n")
    assert odometry_calibration(config) == {"speed_scale": 0.0025, "wheelbase_m": 0.2}
    assert odometry_calibration(tmp_path / "missing.toml") == {}
    # リポジトリの設定には実測が入っている
    real = odometry_calibration()
    assert 0.001 < real["speed_scale"] < 0.005 and 0.1 < real["wheelbase_m"] < 0.4
    # 前輪を直す前（2026-12-31 15:21 より前）の走行は、その時の実測で描く
    old = odometry_calibration(when="20261116_215858")
    assert old == {"speed_scale": pytest.approx(0.00227), "wheelbase_m": pytest.approx(0.227)}


def test_runs_before_a_repair_keep_the_calibration_of_that_time(tmp_path):
    """車を直して速さが変わっても、前の走行の地図は前の値で描く"""
    config = tmp_path / "motion.toml"
    config.write_text(
        "[checker]\nspeed_cm_s_per_unit = 0.4\n[map]\nwheelbase_cm = 12.0\n"
        '[[map.before]]\nuntil = "2026-12-31T15:21"\n'
        "speed_cm_s_per_unit = 0.2\nwheelbase_cm = 20.0\n"
        '[[map.before]]\nuntil = "2026-11-20T00:00"\n'
        "speed_cm_s_per_unit = 0.1\nwheelbase_cm = 30.0\n"
    )
    now = {"speed_scale": 0.004, "wheelbase_m": 0.12}
    assert odometry_calibration(config) == now  # 日時を渡さなければ、いまの値
    assert odometry_calibration(config, "20261231_152100") == now
    assert odometry_calibration(config, "run") == now  # 日時の分からない走行
    middle = {"speed_scale": 0.002, "wheelbase_m": 0.2}
    assert odometry_calibration(config, "20261231_152059") == middle
    assert odometry_calibration(config, "20261116_215858") == {
        "speed_scale": 0.001,
        "wheelbase_m": 0.3,
    }


def test_command_writes_an_image_and_map_and_views_it(tmp_path, capsys):
    run = make_run(tmp_path, cycles=[drive(i * 0.1, steer=20) for i in range(20)])
    out = tmp_path / "out" / "replay.png"
    assert replay_mod.main(["--run", str(run), "--out", str(out), "--save_map"]) == 0
    assert out.is_file() and out.with_suffix(".npz").is_file()
    text = capsys.readouterr().out
    assert "自律" in text and "校正" in text
    loaded = OccupancyGridMap.load(out.with_suffix(".npz"))
    assert math.sin(loaded.robot_theta) < 0  # 右へ回っている
    view = tmp_path / "view.png"
    assert replay_mod.main(["--map", str(out.with_suffix(".npz")), "--out", str(view)]) == 0
    assert view.is_file()


def test_a_folder_means_the_latest_run_or_map(tmp_path, capsys):
    """Control Center の例は、置き場のフォルダ（data/runs、data/maps）を渡す"""
    runs, maps = tmp_path / "runs", tmp_path / "maps"
    for run_id in ("20261201_000000", "20261202_000000"):
        make_run(tmp_path, run_id, cycles=[drive(0.0), drive(0.1)])
    (runs / "20261203_000000").mkdir()  # 記録のない走行は選ばない
    out = maps / "latest.png"
    assert replay_mod.main(["--run", str(runs), "--out", str(out), "--save_map"]) == 0
    assert "20261202_000000" in capsys.readouterr().out
    (maps / ".writing.npz").write_bytes(b"")
    assert replay_mod.main(["--map", str(maps), "--out", str(tmp_path / "view.png")]) == 0
    assert "latest.npz" in capsys.readouterr().out


def test_nothing_to_open_says_what_to_do(tmp_path, capsys):
    assert replay_mod.main(["--map", str(tmp_path / "maps")]) == 2
    assert "--save_map" in capsys.readouterr().err
    assert replay_mod.main(["--run", str(tmp_path)]) == 2
    assert "走行の記録" in capsys.readouterr().err
    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"PK\x03\x04 broken")
    assert replay_mod.main(["--map", str(broken)]) == 2


def test_missing_run_folder_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="cycles.jsonl"):
        load_steps(tmp_path / "nothing")


def test_the_pi_tracks_a_lost_echo_with_the_same_speed_and_wheelbase():
    """Pi の安全停止の推測（echo_track.rs）も、校正した速さと軸の間隔を使う"""
    root = Path(__file__).resolve().parents[2]
    source = (root / "rust/src/safety/echo_track.rs").read_text(encoding="utf-8")

    def constant(name):
        return float(re.search(rf"const {name}: f64 = ([0-9.]+);", source).group(1))

    now = odometry_calibration()
    assert constant("SPEED_CM_S_PER_UNIT") == pytest.approx(now["speed_scale"] * 100)
    assert constant("WHEELBASE_CM") == pytest.approx(now["wheelbase_m"] * 100)
