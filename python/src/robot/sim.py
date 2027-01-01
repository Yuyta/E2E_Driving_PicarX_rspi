"""模擬の機体。足回りとセンサーの違う機体で、手順が PiCar-X に固定されていないことを確かめる

時計も模擬なので、60秒の走行が一瞬で終わる。実際の床の滑りや音の反射は再現しない。ここで動いても、
本物の機体で動くとは言えない（ROADMAP の M10）。

部屋は、機体の前 `front_cm`、後ろ `rear_cm` に壁があるだけの広い床。
"""

import math
import random
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.robot.port import FAR, View, check_command

STEP_S = 0.01
RANGE_CM = 300.0  # 距離センサーが届く所
IMAGE = (160, 120)


@dataclass(frozen=True)
class Body:
    """機体の本当の性質。手順からは見えず、測って当てる"""

    kind: str  # ackermann / differential
    top_cm_s: float  # power 100 の速さ
    dead_power: float  # これより弱いと動かない
    lag_s: float  # 速さが変わるまでの遅れ。重いほど長い
    track_cm: float = 12.0  # 左右の車輪の間隔
    wheelbase_cm: float = 12.0
    max_steer_deg: float = 35.0
    steer_off_deg: float = 0.0  # 舵の中心のずれ（右が正）
    right_gain: float = 1.0  # 右の車輪の効き。1 より小さいと右へ曲がる
    drag: Tuple[float, float] = (0.0, 0.0)  # 左右の引きずり（出力から引かれる分）
    sensors: Tuple[str, ...] = ("front",)  # front rear floor gyro wheels battery camera
    gyro_bias_dps: float = 0.0
    gyro_noise_dps: float = 0.0
    distance_noise_cm: float = 0.0
    ghost_share: float = 0.0  # 前の距離が、ときどき短い値へ飛ぶ割合（2027-01-01 の実車で約45cm）
    stop_cm: float = 15.0
    hfov_deg: float = 60.0
    # センサーの不具合
    gyro_scale: float = 1.0
    wander_deg: float = 0.0  # 動き出すたびに変わる、舵のずれの大きさ
    wheel_slip: float = 0.0  # 左の車輪が空回りして、進まずに数えた分の割合


@dataclass
class SimRobot:
    body: Body
    front_cm: float = 250.0
    rear_cm: float = 100.0
    seed: int = 0
    trim: float = 0.0  # 保存してある曲がりの補正。turn に足す
    x: float = field(default=0.0, init=False)
    y: float = field(default=0.0, init=False)
    heading_deg: float = field(default=0.0, init=False)
    crashed: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._random = random.Random(self.seed)
        self._time = 0.0
        self._wheels = [0.0, 0.0]  # 速さ（cm/s）
        self._rolled = [0.0, 0.0]
        self._rate = 0.0
        self._command = (0.0, 0.0)
        self._until = 0.0
        self._wander = 0.0
        self._ghost = (0.0, False)  # いつまで、飛んでいるか

    # ------------------------------------------------------------ 窓口

    def view(self) -> View:
        has = self.body.sensors
        distance = {way: self._seen(way) for way in ("front", "rear") if way in has}
        rate = None
        if "gyro" in has:
            noise = self._random.gauss(0.0, self.body.gyro_noise_dps)
            rate = self._rate * self.body.gyro_scale + self.body.gyro_bias_dps + noise
        ways = ("forward", "backward")
        reasons = {way: self._refusal(way) for way in ways}
        return View(
            at=self._time,
            moving=self._command[0] != 0,
            distance_cm=distance,
            cliff=False if "floor" in has else None,
            battery_v=7.8 if "battery" in has else None,
            turn_rate_dps=rate,
            wheel_cm=tuple(self._rolled) if "wheels" in has else None,
            blocked={way: reason for way, reason in reasons.items() if reason},
        )

    def drive(self, power: float, turn: float = 0.0, ttl_ms: int = 400) -> bool:
        check_command(power, turn)
        if power and self._refusal("forward" if power > 0 else "backward"):
            self.stop()
            return False
        if power and not self._command[0]:
            self._wander = self._random.uniform(-1, 1) * self.body.wander_deg
        self._command = (power, max(-1.0, min(1.0, turn + self.trim)))
        self._until = self._time + ttl_ms / 1000.0
        return True

    def stop(self) -> None:
        self._command = (0.0, self._command[1])

    def frame(self) -> Optional[Any]:
        """前の壁の模様を、今の位置と向きから見た画像。壁が見えない向きは黒い"""
        if "camera" not in self.body.sensors:
            return None
        width, height = IMAGE
        focal = width / 2 / math.tan(math.radians(self.body.hfov_deg / 2))
        u, v = np.meshgrid(np.arange(width) - width / 2, np.arange(height) - height / 2)
        angle = math.radians(self.heading_deg)
        ahead = math.cos(angle) - u / focal * math.sin(angle)
        side = math.sin(angle) + u / focal * math.cos(angle)
        reach = (self.front_cm - self.x) / np.maximum(ahead, 0.05)
        size = _WALL.shape[0]
        across = (self.y + reach * side + size / 2).astype(np.float32) % size
        down = (reach * v / focal + size / 2).astype(np.float32) % size
        seen = cv2.remap(_WALL, across, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        return np.where(ahead > 0.05, seen, 0).astype(np.uint8)

    def now(self) -> float:
        return self._time

    def sleep(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds / STEP_S))):
            self._advance()

    def close(self) -> None:
        self.stop()

    # ------------------------------------------------------------ 中身

    def _gap(self, way: str) -> float:
        """壁までの本当の距離。向きが壁とほとんど平行なら、届かない"""
        ahead = math.cos(math.radians(self.heading_deg)) * (1 if way == "front" else -1)
        wall = self.front_cm - self.x if ahead > 0 else self.x + self.rear_cm
        return wall / abs(ahead) if abs(ahead) > 0.05 else FAR

    def _seen(self, way: str) -> float:
        gap = self._gap(way)
        if way == "front" and self.body.ghost_share:
            if self._time >= self._ghost[0]:
                lost = self._random.random() < self.body.ghost_share
                self._ghost = (self._time + self._random.uniform(0.05, 0.3), lost)
            if self._ghost[1] and gap > 60:
                gap -= 45
        if gap > RANGE_CM:
            return FAR
        return max(0.0, gap + self._random.gauss(0.0, self.body.distance_noise_cm))

    def _refusal(self, way: str) -> Optional[str]:
        sensor = "front" if way == "forward" else "rear"
        if sensor not in self.body.sensors:
            return "distance_unknown" if way == "forward" else None
        return "obstacle" if self._gap(sensor) <= self.body.stop_cm else None

    def _targets(self) -> Tuple[float, float]:
        """左右の車輪の目標の速さ（cm/s）"""
        power, turn = self._command
        share = [turn, -turn] if self.body.kind == "differential" else [0.0, 0.0]
        speeds = []
        for side, gain in enumerate((1.0, self.body.right_gain)):
            # 差で曲がる機体で turn が 1 なら、内側の車輪が止まり、外側が倍になる
            asked = power + share[side] * abs(power)
            push = abs(asked) * gain - self.body.drag[side]
            moving = push >= self.body.dead_power
            top = min(push, 100.0) / 100.0 * self.body.top_cm_s
            speeds.append(math.copysign(top, asked) if moving else 0.0)
        return speeds[0], speeds[1]

    def _advance(self) -> None:
        power = self._command[0]
        refused = power and self._refusal("forward" if power > 0 else "backward")
        if self._time >= self._until or refused:
            self.stop()
        pace = min(1.0, STEP_S / self.body.lag_s)
        for side, target in enumerate(self._targets()):
            self._wheels[side] += (target - self._wheels[side]) * pace
            slip = self.body.wheel_slip if side == 0 else 0.0
            self._rolled[side] += self._wheels[side] * (1 + slip) * STEP_S
        left, right = self._wheels
        speed = (left + right) / 2
        rate = math.degrees((left - right) / self.body.track_cm)
        if self.body.kind == "ackermann":
            steer = self._command[1] * self.body.max_steer_deg + self.body.steer_off_deg
            steer += self._wander
            bend = speed / self.body.wheelbase_cm * math.tan(math.radians(steer))
            # 前輪が向きを抑えるので、左右の差は一部だけ効く
            rate = math.degrees(bend) + 0.3 * rate
        self._rate = rate
        self.heading_deg += rate * STEP_S
        self.x += speed * math.cos(math.radians(self.heading_deg)) * STEP_S
        self.y += speed * math.sin(math.radians(self.heading_deg)) * STEP_S
        self._time += STEP_S
        if not -self.rear_cm < self.x < self.front_cm:
            self.crashed = True


def _wall() -> np.ndarray:
    """壁の模様（1画素が1cm）。毎回同じ"""
    dots = np.random.default_rng(7).integers(0, 256, (64, 64), dtype=np.uint8)
    return cv2.resize(dots, (512, 512), interpolation=cv2.INTER_CUBIC)


_WALL = _wall()

# ------------------------------------------------------------ 見本の機体


BODIES: Dict[str, Body] = {
    # PiCar-X に近い: 前輪の舵、軽い、ジャイロあり
    "small-steer": Body(
        "ackermann",
        top_cm_s=42.0,
        dead_power=36.0,
        lag_s=0.15,
        steer_off_deg=-4.0,
        sensors=("front", "floor", "gyro", "battery"),
        gyro_bias_dps=0.4,
        gyro_noise_dps=0.3,
        distance_noise_cm=0.3,
    ),
    # 左右の車輪の差で曲がる2輪。ジャイロはなく、車輪の回転を測れる
    "two-wheel": Body(
        "differential",
        top_cm_s=60.0,
        dead_power=15.0,
        lag_s=0.1,
        right_gain=0.92,
        sensors=("front", "wheels"),
        distance_noise_cm=0.3,
    ),
    # 重くて速い4輪。止まるまで長く、後ろも測れる
    "heavy-four": Body(
        "differential",
        top_cm_s=120.0,
        dead_power=8.0,
        lag_s=0.6,
        track_cm=35.0,
        wheelbase_cm=30.0,
        right_gain=1.05,
        sensors=("front", "rear", "floor", "gyro", "battery"),
        gyro_bias_dps=-1.0,
        gyro_noise_dps=0.5,
        distance_noise_cm=1.0,
        stop_cm=50.0,
    ),
    # 向きを測る物が何もない
    "no-heading": Body(
        "differential", top_cm_s=50.0, dead_power=20.0, lag_s=0.15, distance_noise_cm=0.3
    ),
    # 何でも測れる。測った値どうしの照合を確かめるための機体
    "all-sensors": Body(
        "differential",
        top_cm_s=50.0,
        dead_power=10.0,
        lag_s=0.15,
        right_gain=0.97,
        sensors=("front", "rear", "floor", "gyro", "wheels", "battery", "camera"),
        gyro_bias_dps=0.5,
        gyro_noise_dps=0.3,
        distance_noise_cm=0.3,
    ),
}
# 左の車輪が引きずっている。値の調整では直らず、人が直す物
BODIES["dragging"] = replace(BODIES["small-steer"], drag=(30.0, 0.0), steer_off_deg=0.0)


def table(name: str) -> Dict[str, Any]:
    """その機体の構成表（`configs/machine.toml` と同じ形）。本当の性質は書かない"""
    body = BODIES[name]
    kinds = {
        "front": {"kind": "distance", "facing": "front", "stop_cm": body.stop_cm},
        "rear": {"kind": "distance", "facing": "rear", "stop_cm": body.stop_cm},
        "floor": {"kind": "floor", "facing": "down"},
        "gyro": {"kind": "gyro", "facing": "inside"},
        "wheels": {"kind": "wheels", "facing": "inside"},
        "battery": {"kind": "battery", "facing": "inside"},
    }
    drive: Dict[str, Any] = {}
    if "wheels" in body.sensors:
        drive["track_cm"] = body.track_cm  # 物差しで測れる寸法
    camera = {"facing": "front", "pan_deg": 0, "hfov_deg": body.hfov_deg}
    return {
        "id": f"sim-{name}",
        "name": f"模擬の機体 {name}",
        "adapter": "sim",
        "drive": {
            "kind": body.kind,
            "min_moving_speed": 0,
            "cruise_speed": 20,
            "max_speed": 60,
            "max_steer_deg": round(body.max_steer_deg) if body.kind == "ackermann" else 0,
            **drive,
        },
        "camera": camera if "camera" in body.sensors else {},
        "sensors": [kinds[sensor] for sensor in body.sensors if sensor in kinds],
    }
