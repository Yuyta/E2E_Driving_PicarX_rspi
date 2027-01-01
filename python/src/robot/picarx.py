"""PiCar-X を機体の窓口につなぐ。走行サーバーの API を呼ぶだけで、安全の判断は Pi が行う"""

import time
from typing import Any, Optional

import cv2
import httpx
import numpy as np

from src.models import DriveDirection
from src.picarx_client.client import PicarxClient
from src.robot.port import FAR, RobotError, View, check_command


class PicarxRobot:
    def __init__(self, max_steer_deg: int, client: Optional[PicarxClient] = None):
        self._client = client or PicarxClient()
        self._max_steer = max_steer_deg
        self._steer: Optional[int] = None
        self._stream = None

    def view(self) -> View:
        try:
            status = self._client.get_status_sync()
        except (httpx.HTTPError, ValueError) as exc:
            raise RobotError(f"機体の様子を読めません: {type(exc).__name__}") from exc
        distance, floor = status.sensors.distance, status.sensors.floor
        blocked = {"forward": status.blocked.forward, "backward": status.blocked.backward}
        return View(
            at=self.now(),
            moving=status.motion is not None,
            distance_cm={"front": FAR if distance.far else distance.cm},
            cliff=None if floor.cliff is None else any(floor.cliff),
            battery_v=status.sensors.battery.voltage,
            turn_rate_dps=status.gyro.turn_rate_dps,
            blocked={way: reason.value for way, reason in blocked.items() if reason},
        )

    def drive(self, power: float, turn: float = 0.0, ttl_ms: int = 400) -> bool:
        check_command(power, turn)
        speed = round(abs(power))
        if speed == 0:
            self.stop()
            return True
        steer = round(turn * self._max_steer)
        way = DriveDirection.FORWARD if power > 0 else DriveDirection.BACKWARD
        try:
            # 舵は同じ値なら送り直さない。直進の補正（ジャイロ）が足した分を消さないため
            if steer != self._steer:
                if not self._client.steer_sync(steer):
                    return False
                self._steer = steer
            return self._client.move_sync(way, speed=speed, ttl_ms=ttl_ms)
        except httpx.HTTPError as exc:
            raise RobotError(f"動かす指令を送れません: {type(exc).__name__}") from exc

    def stop(self) -> None:
        try:
            stopped = self._client.stop_sync()
        except httpx.HTTPError as exc:
            # 届かなくても、指令の期限（ttl）で機体が自分で止まる
            raise RobotError(f"止める指令を送れません: {type(exc).__name__}") from exc
        if not stopped:
            raise RobotError("止める指令が断られました")

    def forget(self) -> None:
        """走行サーバーを起動し直した後に呼ぶ。送ってある舵は消えている"""
        self._steer = None

    def frame(self) -> Optional[Any]:
        if self._stream is None:
            self._stream = self._client.open_camera_stream().start()
        latest = self._stream.wait_for_frame(0, timeout=1.0)
        if latest is None or time.monotonic() - latest.received_at > 1.0:
            return None  # 配信が途切れた後の古い画像は渡さない
        return cv2.imdecode(np.frombuffer(latest.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def close(self) -> None:
        try:
            self.stop()
            if self._steer:
                self._client.steer_sync(0)
                self._steer = 0
        except httpx.HTTPError as exc:
            raise RobotError(f"舵を戻せません: {type(exc).__name__}") from exc
        finally:
            if self._stream is not None:
                self._stream.stop()
                self._stream = None
