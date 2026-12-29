from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field

# Pi 側の `api/handlers.rs` の範囲と揃える
MIN_TTL_MS = 50
MAX_TTL_MS = 1000
# カメラを左右に振れる範囲（度）
MAX_PAN_DEG = 60
DEFAULT_PAN_HOLD_MS = 5000
MAX_PAN_HOLD_MS = 10000

# 車が確実に進む最低の速度（前進）。Pi は速度をそのまま PWM のデューティ比（%）にするので、
# 低い速度ではモーターが回らない。2026-11-09 の計測（`src.e2e.speed_check`、電池 8.1V）:
# 30 は動かない。35 は約3cm/s で這う。40 は止まった状態から約10cm/s、走行中に落としても約7cm/s。
# 減速の下限、動きの判定、これより遅い指定の引き上げに使う。後退は未計測
MIN_MOVING_SPEED = 40
# 普段の走行速度。M1 の障害物と段差の停止、通信断での停止をこの速度で確認した
DRIVE_SPEED = 50


class DriveDirection(str, Enum):
    FORWARD = "forward"
    BACKWARD = "backward"
    STOP = "stop"


class MoveCommand(BaseModel):
    direction: DriveDirection
    speed: int = Field(
        default=DRIVE_SPEED,
        ge=0,
        le=100,
        description=f"走行速度 (0-100)。{MIN_MOVING_SPEED} 未満では車輪が回らない",
    )
    ttl_ms: int = Field(
        default=500,
        ge=MIN_TTL_MS,
        le=MAX_TTL_MS,
        description="この時間内に次の指示が届かなければ Pi が停止する(ミリ秒)",
    )


class SteerCommand(BaseModel):
    angle: int = Field(default=0, ge=-40, le=40, description="ステアリング角度 (-40〜40)")


class PanCommand(BaseModel):
    angle: int = Field(
        default=0,
        ge=-MAX_PAN_DEG,
        le=MAX_PAN_DEG,
        description="カメラの向き。正面が 0、正が右（度）",
    )
    hold_ms: int = Field(
        default=DEFAULT_PAN_HOLD_MS,
        ge=600,
        le=MAX_PAN_HOLD_MS,
        description="この時間内に次の指示が届かなければ Pi が正面へ戻す(ミリ秒)",
    )


class UltrasonicResponse(BaseModel):
    distance_cm: float = Field(description="超音波センサーによる前方障害物距離(cm)")


class GrayscaleResponse(BaseModel):
    left: int
    middle: int
    right: int


class SpeakCommand(BaseModel):
    text: str = Field(description="発話するテキスト（音声データではなく文字列）")


class CameraSnapshotResponse(BaseModel):
    image_base64: str = Field(description="JPEGエンコードされたBase64画像文字列")
    width: int
    height: int
    seq: int = 0
    age_ms: int = 0


class SafetyReason(str, Enum):
    """Pi が停止または走行を拒否した理由"""

    EMERGENCY_STOP = "emergency_stop"
    OBSTACLE = "obstacle"
    CLIFF = "cliff"
    DISTANCE_UNKNOWN = "distance_unknown"
    FLOOR_UNKNOWN = "floor_unknown"
    CLIFF_UNCALIBRATED = "cliff_uncalibrated"
    REFLEX_STALLED = "reflex_stalled"
    TTL_EXPIRED = "ttl_expired"
    CAMERA_TURNED = "camera_turned"
    BATTERY_EMPTY = "battery_empty"
    LOW_VOLTAGE = "low_voltage"
    OVERHEATED = "overheated"
    # Pi の方が新しく、この PC が知らない理由。状態の全体を読めなくしない
    UNKNOWN = "unknown"

    @classmethod
    def _missing_(cls, value):
        return cls.UNKNOWN


# 期限切れは通常の走行でも起きるので、安全停止としては危険による停止だけを数える
REPORTED_STOP_REASONS = {
    "obstacle",
    "cliff",
    "distance_unknown",
    "floor_unknown",
    "battery_empty",
    "low_voltage",
    "overheated",
}
# 停止や走行拒否の理由を、人に伝える言葉（会話、記憶、画面で同じ言葉を使う）
REASON_TEXT = {
    SafetyReason.EMERGENCY_STOP.value: "緊急停止中",
    SafetyReason.OBSTACLE.value: "障害物が近い",
    SafetyReason.CLIFF.value: "段差を検知",
    SafetyReason.DISTANCE_UNKNOWN.value: "距離が不明",
    SafetyReason.FLOOR_UNKNOWN.value: "床センサーが不明",
    SafetyReason.CLIFF_UNCALIBRATED.value: "段差の校正が未完了",
    SafetyReason.REFLEX_STALLED.value: "安全監視が停止している",
    SafetyReason.TTL_EXPIRED.value: "指令の期限切れ",
    SafetyReason.CAMERA_TURNED.value: "カメラが横を向いている",
    SafetyReason.BATTERY_EMPTY.value: "電池切れが近い",
    SafetyReason.LOW_VOLTAGE.value: "電源の電圧が低い",
    SafetyReason.OVERHEATED.value: "熱くなりすぎた",
    SafetyReason.UNKNOWN.value: "車体が止めている（理由は不明）",
}


class DistanceStatus(BaseModel):
    cm: Optional[float] = Field(default=None, description="古い、または読めない時は None")
    age_ms: Optional[int] = None
    far: bool = Field(default=False, description="反射が戻らず、測定範囲より遠いと判断している")


class FloorStatus(BaseModel):
    values: Optional[List[int]] = Field(default=None, description="左、中央、右")
    age_ms: Optional[int] = None
    cliff: Optional[List[bool]] = None


class BatteryStatus(BaseModel):
    voltage: Optional[float] = None
    percent: Optional[int] = None
    age_ms: Optional[int] = None


class SensorsStatus(BaseModel):
    distance: DistanceStatus
    floor: FloorStatus
    battery: BatteryStatus


class MotionStatus(BaseModel):
    direction: DriveDirection
    speed: int
    ttl_remaining_ms: int


class BlockedStatus(BaseModel):
    forward: Optional[SafetyReason] = None
    backward: Optional[SafetyReason] = None


class CliffCalibration(BaseModel):
    baseline: List[int]
    thresholds: List[int]


class CliffStatus(BaseModel):
    guard_enabled: bool
    calibration: Optional[CliffCalibration] = None


class ReflexStatus(BaseModel):
    hz: float
    max_interval_ms: float
    last_tick_age_ms: Optional[int] = None


class CameraStatus(BaseModel):
    running: bool
    fps: float
    frames: int
    frame_age_ms: Optional[int] = None
    # 古い Pi のバイナリは返さない（正面を向いたまま動かない）
    pan_angle: int = 0
    error: Optional[str] = None


class AudioStatus(BaseModel):
    speaking: bool = False


class GyroStatus(BaseModel):
    present: bool = False
    ready: bool = False
    # 向きの変わる速さと、まっすぐ走るために足している舵。どちらも右が正
    turn_rate_dps: Optional[float] = None
    trim_deg: int = 0


class CalibrationStatus(BaseModel):
    """Pi が起動の時に読んだ補正の値。項目の名前は `configs/body.toml` の `calibration` と同じ"""

    dir_servo_offset: int
    motor_balance: int
    # 曲がる時の後輪の動力の配分（%）。返さない Pi は、今までの配分で走る
    turn_inner_slowdown: int = 100
    turn_outer_boost: int = 0


class RobotStatus(BaseModel):
    """`/api/status` の応答"""

    mode: str
    emergency_stop: bool
    motion: Optional[MotionStatus] = None
    steer_angle: int
    blocked: BlockedStatus
    sensors: SensorsStatus
    cliff: CliffStatus
    reflex: ReflexStatus
    camera: CameraStatus
    # 古い Pi のバイナリは返さない
    audio: AudioStatus = AudioStatus()
    gyro: GyroStatus = GyroStatus()
    calibration: Optional[CalibrationStatus] = None
    latest_event_id: int


class HealthReport(BaseModel):
    """`/api/health` の応答（Pi の自己診断）。測れない値は None"""

    fault: Optional[SafetyReason] = Field(default=None, description="走行を止めている理由")
    battery: str = "unknown"
    warnings: List[str] = []
    sample: Optional[dict] = None
    sample_age_ms: Optional[int] = None
    pc_silent_ms: Optional[int] = None


class SafetyEvent(BaseModel):
    id: int
    at_unix_ms: int
    kind: str
    reason: Optional[str] = None
    direction: Optional[DriveDirection] = None
    distance_cm: Optional[float] = None
    grayscale: Optional[List[int]] = None
    stop_latency_ms: Optional[float] = None
    detail: Optional[str] = None


class EventsResponse(BaseModel):
    events: List[SafetyEvent]
    latest_event_id: int
