"""左右の後輪が床を押せているかの点検（wheel_check）"""

from types import SimpleNamespace

import pytest

from src.e2e import wheel_check
from src.e2e.deploy import pi_server


def test_the_car_of_2026_12_29_has_a_left_wheel_that_does_not_push():
    lines = wheel_check.judge({"左": [0.8, 1.0], "右": [20.9, 38.4]})
    assert "動きませんでした" in lines[0] and "動きました" in lines[1]
    assert lines[-1].startswith("左の後輪が床を押せていません")


def test_two_good_wheels_and_two_bad_wheels():
    assert wheel_check.judge({"左": [22.0], "右": [25.0]})[-1] == "左右とも床を押せています"
    assert wheel_check.judge({"左": [0.5], "右": [0.6]})[-1].startswith("どちらも")


def records(flows, start=1.0):
    return [
        {"t": start + 0.1 * i, "motion": {"edge_flow_px_s": flow}} for i, flow in enumerate(flows)
    ]


def test_a_wheel_that_moves_the_car_only_for_a_moment_still_pushes():
    """実機の記録。右は動いてから止まり、左は1コマだけ跳ねた"""
    right = [0.0, 1.0, 0.8, 1.1, 2.1, 11.8, 10.3, 8.1, 7.2, 2.4, 0.9]
    left = [1.4, 3.1, 8.2, 1.1, 0.6, 0.3, 1.9, 0.1, 1.4, 0.5, 0.5, 0.3]
    assert wheel_check.image_motion(records(right)) >= wheel_check.MOVED_PX_S
    assert wheel_check.image_motion(records(left)) < wheel_check.MOVED_PX_S


def test_the_first_moments_do_not_count_and_too_few_frames_are_not_judged():
    early = records([90.0] * 5, start=0.1)
    assert wheel_check.image_motion(early + records([1.0] * 6)) == 1.0
    with pytest.raises(RuntimeError, match="足りず"):
        wheel_check.image_motion(early + records([1.0] * 3))


@pytest.mark.parametrize(
    "changes",
    [{"mode": "forward"}, {"emergency_stop": True}, {"guard": False}, {"forward": "obstacle"}],
)
def test_it_does_not_start_when_the_car_is_not_ready(changes):
    v = {"mode": "idle", "emergency_stop": False, "guard": True, "forward": None, **changes}
    status = SimpleNamespace(
        mode=v["mode"],
        emergency_stop=v["emergency_stop"],
        cliff=SimpleNamespace(guard_enabled=v["guard"]),
        blocked=SimpleNamespace(forward=v["forward"]),
    )
    assert wheel_check.refusal(status)


class FakeStream:
    last_error = "camera is off"

    def __init__(self, frame):
        self.frame, self.stopped = frame, False

    def start(self):
        return self

    def wait_for_frame(self, timeout):
        return self.frame

    def stop(self):
        self.stopped = True


class FakeClient:
    def __init__(self, inner=250, frame="jpeg"):
        self.inner = inner
        self.stream = FakeStream(frame)

    def open_camera_stream(self):
        return self.stream

    def get_status_sync(self):
        return SimpleNamespace(
            mode="idle",
            emergency_stop=False,
            cliff=SimpleNamespace(guard_enabled=True),
            blocked=SimpleNamespace(forward=None),
            calibration=SimpleNamespace(turn_inner_slowdown=self.inner),
        )

    def calibrate_floor_sync(self):
        return True


def test_the_camera_runs_before_the_first_measurement_and_is_released():
    client = FakeClient()
    with wheel_check.camera_running(client):
        assert not client.stream.stopped
    assert client.stream.stopped
    dark = FakeClient(frame=None)
    with pytest.raises(RuntimeError, match="camera is off"), wheel_check.camera_running(dark):
        raise AssertionError("measured without a camera")
    assert dark.stream.stopped


def test_an_obstacle_during_the_run_is_named(monkeypatch):
    result = {"summary": {"refused": "obstacle"}, "records": []}
    monkeypatch.setattr(wheel_check, "run_scenario", lambda *args: result)
    monkeypatch.setattr(wheel_check, "save_result", lambda *args: None)
    with pytest.raises(RuntimeError, match="障害物が近い"):
        wheel_check.measure(None, "右")


@pytest.mark.parametrize("problem", [None, "old", "crash"])
def test_the_normal_settings_always_come_back(monkeypatch, problem):
    restarts = []
    monkeypatch.setattr(wheel_check, "restart", lambda host, pi, s=(): restarts.append(tuple(s)))
    monkeypatch.setattr(
        wheel_check.PicarxClient,
        "for_command",
        lambda timeout: FakeClient(100 if problem == "old" else 250),
    )

    def measure(client, side):
        if problem == "crash":
            raise RuntimeError("camera")
        return 20.0

    monkeypatch.setattr(wheel_check, "measure", measure)
    code = wheel_check.main(["--host", "pi", "--i-understand-the-car-will-move"])
    assert code == (1 if problem else 0)
    assert restarts == [wheel_check.ONE_WHEEL, ()]


def test_one_time_settings_reach_the_server_both_ways():
    script = pi_server.start_script("~/picar-x-rust", False, wheel_check.ONE_WHEEL)
    assert "TURN_INNER_SLOWDOWN=250 TURN_OUTER_BOOST=250 setsid nohup" in script
    assert "echo 'TURN_INNER_SLOWDOWN=250\nTURN_OUTER_BOOST=250' > " in script
