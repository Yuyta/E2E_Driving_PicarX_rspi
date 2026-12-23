"""車輪を動かさずに見回す（src/vision/look_around.py）と、カメラのパンの API"""

import asyncio
import base64
import io
from types import SimpleNamespace

import httpx
import pytest
import respx
from PIL import Image
from pydantic import ValidationError

from src.models import RobotStatus, SafetyReason
from src.picarx_client.client import CameraPanError, PicarxClient
from src.vision.look_around import AROUND_ANGLES, Shot, look_around, side_by_side

BASE_URL = "http://test-robot:8080"
PAN = f"{BASE_URL}/api/camera/pan"


class Robot:
    """時計を持つ偽物の Pi。画像には、写した時のカメラの向きが入る"""

    SETTLE = 0.6
    PERIOD = 0.1  # フレームの間隔

    def __init__(self, fail_at=None, frozen=False):
        self.now = 100.0
        self.history = [(0.0, 0)]
        self.fail_at = fail_at
        self.frozen = frozen

    def clock(self):
        return self.now

    async def sleep(self, seconds):
        self.now += seconds

    async def pan_camera(self, angle, hold_ms=5000):
        if angle == self.fail_at:
            raise CameraPanError("走行中はカメラを振れません")
        self.history.append((self.now, angle))
        return self.SETTLE

    async def get_camera_snapshot(self):
        self.now += 0.01
        captured = 99.0 if self.frozen else self.now - self.now % self.PERIOD
        moved_at, angle = [h for h in self.history if h[0] <= captured][-1]
        moving = angle != 0 and captured < moved_at + self.SETTLE
        return SimpleNamespace(
            image_base64="moving" if moving else str(angle),
            age_ms=int((self.now - captured) * 1000),
        )

    def angles(self):
        return [angle for _, angle in self.history[1:]]


async def test_each_picture_is_taken_after_the_camera_settles():
    robot = Robot()
    shots = await look_around(robot, clock=robot.clock, sleep=robot.sleep)
    assert shots == [Shot(angle, str(angle)) for angle in AROUND_ANGLES]
    # 最後は正面に戻し、落ち着くまで待つ
    assert robot.angles() == [*AROUND_ANGLES, 0]
    assert robot.now - robot.history[-1][0] == pytest.approx(robot.SETTLE)


async def test_the_camera_returns_to_the_front_after_a_failure():
    robot = Robot(fail_at=50)
    with pytest.raises(CameraPanError):
        await look_around(robot, clock=robot.clock, sleep=robot.sleep)
    assert robot.angles()[-1] == 0


async def test_old_frames_are_never_used():
    robot = Robot(frozen=True)
    with pytest.raises(CameraPanError, match="新しい画像"):
        await look_around(robot, clock=robot.clock, sleep=robot.sleep)
    assert robot.angles()[-1] == 0


async def test_the_camera_returns_to_the_front_when_cancelled():
    robot = Robot()

    async def forever():
        await asyncio.sleep(60)

    robot.get_camera_snapshot = forever
    task = asyncio.create_task(look_around(robot, clock=robot.clock, sleep=robot.sleep))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert robot.angles() == [AROUND_ANGLES[0], 0]


@pytest.mark.parametrize("size", [(320, 240), (640, 480)])
def test_the_size_given_to_the_ai_does_not_depend_on_the_camera(size):
    """倍率で縮めていた時、本物のカメラ（幅320）では、確かめた大きさの半分になっていた"""
    data = io.BytesIO()
    Image.new("RGB", size).save(data, "JPEG")
    shot = base64.b64encode(data.getvalue()).decode()
    wide = side_by_side([Shot(angle, shot) for angle in AROUND_ANGLES])
    assert Image.open(io.BytesIO(base64.b64decode(wide))).size == (3 * 224 + 2 * 6, 168)


def test_unreadable_pictures_are_not_joined():
    assert side_by_side([]) is None
    assert side_by_side([Shot(0, "QUJD")]) is None
    assert side_by_side([Shot(0, "!")]) is None


@respx.mock
async def test_pan_request_returns_the_time_to_settle():
    route = respx.post(PAN).mock(
        return_value=httpx.Response(200, json={"angle": -50, "settle_ms": 600})
    )
    assert await PicarxClient(base_url=BASE_URL).pan_camera(-50, 3000) == 0.6
    assert route.calls.last.request.read() == b'{"angle":-50,"hold_ms":3000}'


@respx.mock
@pytest.mark.parametrize(
    "response, message",
    [
        (httpx.Response(404), "サーバーが古く"),
        (httpx.Response(409, json={"status": "error", "message": "走行中です"}), "走行中です"),
        (httpx.Response(500, text="broken"), "HTTP 500"),
    ],
)
async def test_refused_pan_explains_the_reason(response, message):
    respx.post(PAN).mock(return_value=response)
    with pytest.raises(CameraPanError, match=message):
        await PicarxClient(base_url=BASE_URL).pan_camera(30)


async def test_angles_outside_the_range_are_not_sent():
    with pytest.raises(ValidationError):
        await PicarxClient(base_url=BASE_URL).pan_camera(61)


def test_status_of_an_older_robot_means_the_camera_faces_the_front():
    from src.llm_eval import FIXED_STATUS

    assert RobotStatus.model_validate(FIXED_STATUS).camera.pan_angle == 0
    turned = {**FIXED_STATUS, "blocked": {"forward": "camera_turned"}}
    assert RobotStatus.model_validate(turned).blocked.forward == SafetyReason.CAMERA_TURNED
