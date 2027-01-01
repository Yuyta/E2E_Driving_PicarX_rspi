"""自律校正（ROADMAP の M10 の4番）。模擬の機体で、直すべき時だけ直し、だめな時は安全に止まること"""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.e2e.calibration import procedures as p
from src.e2e.calibration import run as cli
from src.e2e.calibration.trim import PicarxTrim, SimTrim, trim_for
from src.e2e.registry import body
from src.e2e.registry.connect import load_machine
from src.robot import sim
from src.robot.port import RobotError


def session(name, front_cm=140.0, seed=0, trim=0.0, **faults):
    robot = sim.SimRobot(
        replace(sim.BODIES[name], **faults), front_cm=front_cm, rear_cm=100, seed=seed, trim=trim
    )
    machine = load_machine(f"sim-{name}")
    return p.Session(machine, robot, SimTrim(robot), say=lambda _text: None)


def true_bend(made, trim=None, distance=60.0):
    """雑音のない同じ機体を、保存した補正のまま走らせた時の向き"""
    still = replace(made.robot.body, wander_deg=0.0)
    robot = sim.SimRobot(still, front_cm=900, trim=made.robot.trim if trim is None else trim)
    while robot.x < distance:
        assert robot.now() < 30, "動かない"
        robot.drive(made.power)
        robot.sleep(0.05)
    return robot.heading_deg


# ---------------------------------------------------------------- 同じコードで、違う機体


@pytest.mark.parametrize("name", ["small-steer", "two-wheel", "heavy-four", "all-sensors"])
def test_different_machines_calibrate_with_the_same_code(name):
    made = session(name)
    outcomes = p.calibrate(made)
    # 重い機体は止まる距離が長く、ここでは短くしか走れないので、合格の幅が狭い
    passed = (p.DONE, p.IMPROVED) if name == "heavy-four" else (p.DONE,)
    assert outcomes[0].status == p.DONE and outcomes[1].status in passed
    assert made.robot.trim != 0
    assert abs(true_bend(made)) < 3 < abs(true_bend(made, trim=0.0))
    assert not made.robot.crashed and not made.robot.view().moving
    assert abs(made.robot.x) < 20  # 始めの場所へ戻っている
    assert max(run_lengths(made)) < p.RUN_CM * 1.3


def run_lengths(made):
    return [r["travel"]["value"] for r in made.log if r["travel"]["value"] is not None]


@pytest.mark.parametrize("ghost", [0.0, 0.05])
def test_the_length_of_a_run_is_what_was_planned(ghost):
    """2027-01-01 の実車: 惰性を大きく見すぎて速さを遅く見積もり、60cm のはずが 95cm 走った"""
    made = session("small-steer", steer_off_deg=0.0, ghost_share=ghost)
    p.calibrate(made)
    full = [r["travel"]["value"] for r in made.log if r["label"] == "今のまま"]
    full = [length for length in full if length is not None]
    assert full and 50 < min(full) and max(full) < 72
    assert made.coast < 6  # この機体はすぐ止まる


def test_a_wrong_speed_does_not_make_the_run_longer():
    made = session("small-steer", steer_off_deg=0.0)
    p.power_to_move(made)
    made.speed, made.seconds = 8.0, 5.0  # 本当の速さの半分以下とみた時
    run = made.forward()
    assert made.log[-1]["ended"] == p.FAR_ENOUGH and run.travel < p.LONGEST_CM + 8


def test_a_machine_that_is_already_straight_is_left_alone():
    made = session("small-steer", steer_off_deg=0.0)
    outcomes = p.calibrate(made)
    assert outcomes[-1].status == p.DONE and "変えない" in outcomes[-1].why
    assert outcomes[-1].numbers["runs"] == p.FINAL_RUNS and made.robot.trim == 0


def test_a_bend_smaller_than_one_step_is_left_alone():
    """PiCar-X の舵は1°刻み。1つ変えると約5°変わるので、2°の寄りは直せない"""
    made = session("small-steer", steer_off_deg=-0.4, seed=2)
    made.trim = SimTrim(made.robot, step=0.05)
    saved = []
    made.trim.save = saved.append
    last = p.calibrate(made)[-1]
    assert last.status == p.DONE and "最小の幅" in last.why
    assert saved == [] and last.numbers["runs"] == p.FINAL_RUNS


def test_a_saved_trim_is_the_starting_point():
    made = session("small-steer", trim=0.06)
    assert p.calibrate(made)[-1].status == p.DONE
    assert made.robot.trim == pytest.approx(0.12, abs=0.03)


# ---------------------------------------------------------------- 直してはいけない時


def test_a_dragging_wheel_is_reported_and_not_hidden():
    made = session("dragging")
    first, second = p.calibrate(made)
    assert first.status == p.STOPPED and "引きずり" in first.ask
    assert second.status == p.STOPPED and made.robot.trim == 0


def test_a_bend_that_changes_every_time_is_not_tuned():
    made = session("small-steer", wander_deg=6.0, steer_off_deg=0.0)
    last = p.calibrate(made)[-1]
    assert last.status == p.STOPPED and "毎回違う" in last.why and made.robot.trim == 0


def test_a_trim_over_the_limit_is_refused():
    made = session("small-steer", steer_off_deg=-10.0, trim=0.1)
    last = p.calibrate(made)[-1]
    assert last.status == p.STOPPED and "上限" in last.why and made.robot.trim == 0.1


def test_a_machine_that_cannot_see_its_heading_never_moves():
    made = session("no-heading")
    outcomes = p.calibrate(made)
    assert all(o.status == p.STOPPED and "ジャイロ" in o.why for o in outcomes)
    assert made.robot.now() == 0 and made.log == []


# ---------------------------------------------------------------- 途中の異常


def test_too_little_room_stops_before_moving():
    made = session("small-steer", front_cm=60)
    assert "しか空いていない" in p.calibrate(made)[0].why and made.robot.x == 0


def test_no_surface_ahead_stops_before_moving():
    """2027-01-01 の実車: 半開きのドアのすき間を通り抜けて「遠い」と読んだ"""
    made = session("small-steer", front_cm=400)
    first = p.calibrate(made)[0]
    assert first.status == p.STOPPED and "面が見えない" in first.why
    assert made.robot.x == 0 and made.log == []


def test_echoes_that_jump_for_a_moment_do_not_end_it():
    """2027-01-01 の実車: 何もないのに、前の距離が 0.3 秒ほど 45cm 短くなる。

    たまの飛びでは終えられることが多く、続いて飛んだ時は安全側で止まる
    """
    finished = 0
    for seed in range(6):
        made = session("small-steer", ghost_share=0.05, seed=seed)
        last = p.calibrate(made)[-1]
        assert not made.robot.crashed and not made.robot.view().moving
        if last.status in (p.DONE, p.IMPROVED):
            finished += 1
            assert abs(true_bend(made)) < 3
        else:
            assert made.robot.trim == 0
    assert finished >= 3


def test_a_jump_that_stays_is_taken_as_an_obstacle():
    made = session("small-steer", steer_off_deg=0.0)
    p.power_to_move(made)
    made.seconds = 3.0
    sleep = made.robot.sleep

    def someone_steps_in(seconds):
        if made.robot.x > 15:
            made.robot.front_cm = 95
        sleep(seconds)

    made.robot.sleep = someone_steps_in
    with pytest.raises(p.Stop, match="急に近づいた"):
        made.forward()
    assert made.robot.x < 40 and not made.robot.view().moving


def test_a_distance_that_never_settles_stops_it():
    made = session("small-steer", ghost_share=0.5)
    last = [o for o in p.calibrate(made) if o.status == p.STOPPED][0]
    assert last.why and made.robot.trim == 0 and not made.robot.crashed
    assert not made.robot.view().moving


def test_one_unreadable_run_is_repeated_and_its_reason_is_kept():
    """2027-01-02 の実車: 16回目だけ向きを測れず、理由も残らないまま終わった"""
    made = session("small-steer")
    view, lost = made.robot.view, []

    def drop(*_):
        seen = view()
        if len(made.log) == 12 and seen.moving and 15 < made.robot.x < 30:
            lost.append(seen.at)
            return replace(seen, turn_rate_dps=None)
        return seen

    made.robot.view = drop
    assert p.calibrate(made)[-1].status == p.DONE and lost and made.unread == 1
    assert "途切れた" in made.log[12]["heading"]["why_not"]["gyro"]


def test_a_sensor_that_stays_unreadable_ends_it_with_the_reason():
    made = session("small-steer")
    view = made.robot.view

    def drop():
        seen = view()
        return replace(seen, turn_rate_dps=None) if seen.moving else seen

    made.robot.view = drop
    first = p.calibrate(made)[0]
    assert first.status == p.STOPPED and "gyro: " in first.why
    assert len(made.log) == p.MAX_UNREAD + 1


def test_something_stepping_in_front_ends_the_calibration():
    made = session("small-steer")
    sleep = made.robot.sleep

    def someone_steps_in(seconds):
        if made.robot.x > 20:
            made.robot.front_cm = min(made.robot.front_cm, 95)
        sleep(seconds)

    made.robot.sleep = someone_steps_in
    last = [o for o in p.calibrate(made) if o.status == p.STOPPED][0]
    assert "急に近づいた" in last.why or "戻れない（-" in last.why
    assert made.robot.trim == 0 and not made.robot.crashed and not made.robot.view().moving


def test_a_robot_that_pushes_against_something_is_stopped():
    made = session("small-steer")
    p.power_to_move(made)
    made.seconds = 3.0
    made.robot.body = replace(made.robot.body, dead_power=99.0)
    with pytest.raises(p.Stop, match="進まない"):
        made.forward()


def worse_after(made, count, change):
    """保存した後、count 回目の走行で機体の性質を変える"""
    forward, save, after = made.forward, made.trim.save, []

    def saved(value):
        save(value)
        after.append(0)

    def counted(*args, **kwargs):
        if len(after) == 1:
            after[0] += 1
            if after[0] == count:
                change()
        return forward(*args, **kwargs)

    made.trim.save, made.forward = saved, counted


def test_an_error_after_saving_puts_the_old_value_back():
    made = session("small-steer")

    def unplugged():
        raise KeyboardInterrupt

    worse_after(made, 4, unplugged)
    with pytest.raises(KeyboardInterrupt):
        p.calibrate(made)
    assert made.robot.trim == 0 and not made.robot.view().moving


def test_a_value_that_turned_out_worse_is_put_back():
    made = session("small-steer", steer_off_deg=-1.5)

    def bumped():
        made.robot.body = replace(made.robot.body, steer_off_deg=-3.5)

    worse_after(made, 1, bumped)
    last = p.calibrate(made)[-1]
    assert last.status == p.KEPT and made.robot.trim == 0


def test_a_better_value_that_still_misses_is_kept_but_not_passed():
    made = session("small-steer", steer_off_deg=5.5, wander_deg=0.5, seed=1)
    last = p.calibrate(made)[-1]
    assert last.status in (p.IMPROVED, p.DONE) and made.robot.trim < -0.1
    if last.status == p.IMPROVED:
        assert "合格ではない" in last.why


# ---------------------------------------------------------------- PiCar-X への保存


class FakePi:
    """`~/.env` を持つ機体のふり。届いた命令を残す"""

    def __init__(self, env):
        self.env, self.scripts = env, []

    def __call__(self, command, **_kwargs):
        script = command[-1]
        self.scripts.append(script)
        out = ""
        if script.startswith("grep"):
            out = "\n".join(x for x in self.env.split("\n") if x.startswith("DIR_SERVO_OFFSET="))
        elif script.startswith("sed"):
            value = script.split("DIR_SERVO_OFFSET=")[2].split("/")[0]
            self.env = "\n".join(
                f"DIR_SERVO_OFFSET={value}" if x.startswith("DIR_SERVO_OFFSET=") else x
                for x in self.env.split("\n")
            )
        return SimpleNamespace(returncode=0, stdout=out.encode(), stderr=b"")


def picarx_trim(tmp_path, env="ROBOT_API_TOKEN=x\nDIR_SERVO_OFFSET=-2\nMOTOR_BALANCE=0"):
    pi = FakePi(env)
    robot = SimpleNamespace(forget=lambda: pi.scripts.append("forget"), view=lambda: None)
    versions = tmp_path / "body.toml"
    body.add_version(
        versions,
        "b1",
        "はじめ",
        since="2026-01-01T00:00",
        equipment=["カメラ"],
        calibration={"dir_servo_offset": -2, "motor_balance": 0},
    )
    return pi, PicarxTrim(robot, "host", "~/server", 40, versions, run=pi), versions


def test_picarx_changes_only_its_own_line_and_restarts(tmp_path):
    pi, trim, versions = picarx_trim(tmp_path)
    assert trim.read() == -0.05 and trim.step == 0.025
    trim.save(0.1)
    assert pi.env == "ROBOT_API_TOKEN=x\nDIR_SERVO_OFFSET=4\nMOTOR_BALANCE=0"
    assert pi.scripts[-1] == "forget" and "HEADING_HOLD" not in "".join(pi.scripts)
    trim.keep("測り直した")
    first, second = body.load_versions(versions)
    assert first["calibration"]["dir_servo_offset"] == -2
    assert second["calibration"] == {"dir_servo_offset": 4, "motor_balance": 0}
    assert second["equipment"] == ["カメラ"] and second["id"] == "b2"


def test_picarx_without_exactly_one_line_is_not_touched(tmp_path):
    for env in ("MOTOR_BALANCE=0", "DIR_SERVO_OFFSET=1\nDIR_SERVO_OFFSET=2"):
        folder = tmp_path / str(len(env))
        folder.mkdir()
        pi, trim, _ = picarx_trim(folder, env)
        with pytest.raises(RobotError, match="1つだけ"):
            trim.read()
        assert pi.env == env


def test_a_machine_without_a_way_to_save_is_refused():
    with pytest.raises(RobotError, match="保存する方法"):
        trim_for(replace(load_machine("picar-x"), adapter="other"), None, "host")


# ---------------------------------------------------------------- 入口


def test_the_real_machine_needs_the_word_go(monkeypatch, capsys):
    monkeypatch.setattr(cli, "connect", lambda _machine: pytest.fail("つないではいけない"))
    assert cli.main(["--id", "picar-x"]) == 0
    assert "--i-understand-the-car-will-move" in capsys.readouterr().out
    assert cli.main(["--id", "sim-no-heading"]) == 1


def test_the_report_keeps_every_run(monkeypatch, tmp_path):
    monkeypatch.setattr(cli.machines, "data_dir", lambda _id: tmp_path)
    made = session("two-wheel")
    path = cli.save_report(made.machine, made, p.calibrate(made))
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["machine"] == "sim-two-wheel" and len(report["runs"]) == len(made.log)
    assert report["outcomes"][-1]["status"] == p.DONE
