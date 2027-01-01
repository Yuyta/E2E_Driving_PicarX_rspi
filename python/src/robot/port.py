"""機体の窓口（ROADMAP の M10）。どの機体でも、同じ形で「動かす」「測る」「止める」

校正や検証の手順はこの窓口だけを使い、機体の名前や通信の仕方を知らない。

向きと符号の約束:
- power は -100〜100（%）。正が前進
- turn は -1〜1。その機体が曲がれる限りを1とし、正が右。舵のある機体では舵角、左右の車輪の差で
  曲がる機体では差になる
- 向きの変わる速さは、上から見て右回りが正（°/s）

安全は機体の側が守る。窓口は、断られたことを隠さない。
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, Tuple, runtime_checkable

FAR = math.inf  # 測れる範囲に何もない


@dataclass(frozen=True)
class View:
    """ある時の機体の様子。付いていないか読めない物は None（0 や「遠い」と区別する）"""

    at: float
    moving: bool
    # 向き（front / rear）→ 距離（cm）。測れる範囲に何もなければ FAR
    distance_cm: Dict[str, Optional[float]] = field(default_factory=dict)
    cliff: Optional[bool] = None
    battery_v: Optional[float] = None
    turn_rate_dps: Optional[float] = None
    # 左右の車輪が進んだ長さの積算（cm、前が正）
    wheel_cm: Optional[Tuple[float, float]] = None
    # 機体が断っている向き（forward / backward）→ 理由
    blocked: Dict[str, str] = field(default_factory=dict)


class RobotError(RuntimeError):
    """機体と通信できない、または答えがおかしい"""


@runtime_checkable
class Robot(Protocol):
    def view(self) -> View: ...

    def drive(self, power: float, turn: float = 0.0, ttl_ms: int = 400) -> bool:
        """動かす。`ttl_ms` のうちに次が来なければ機体が止まる。断られたら False"""
        ...

    def stop(self) -> None: ...

    def frame(self) -> Optional[Any]:
        """いちばん新しい画像（白黒）。カメラがないか、まだ届いていなければ None"""
        ...

    def now(self) -> float:
        """機体の時計（秒）。模擬の機体では、実際の時間より速く進む"""
        ...

    def sleep(self, seconds: float) -> None: ...

    def close(self) -> None:
        """止めて、つなぎを切る"""
        ...


def check_command(power: float, turn: float) -> None:
    """範囲の外は、丸めずに断る。単位の取り違えで速く走らせないため"""
    if not (math.isfinite(power) and -100 <= power <= 100):
        raise ValueError(f"power は -100〜100 です: {power}")
    if not (math.isfinite(turn) and -1 <= turn <= 1):
        raise ValueError(f"turn は -1〜1 です: {turn}")
