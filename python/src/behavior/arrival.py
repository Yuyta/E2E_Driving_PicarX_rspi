"""到着の検証（ROADMAP の M5）。「着いた」は、測って確かめた時だけ言う

- 場所の認識が、行き先を続けて `CONFIRMATIONS` 回当てた
- 確かめている間、Pi の自律走行が止まっている（走りながらの一瞬の見え方で決めない）
- 認識の結果が新しい（止まる前の画像の結果を使わない）

どれかが欠ければ「確かめられない」になる。走った時間や、送った指令は根拠にしない。
"""

from dataclasses import dataclass
from typing import Optional, Protocol

CONFIRMATIONS = 3
MAX_AGE_S = 2.0


@dataclass(frozen=True)
class Sighting:
    """場所の認識の1回分。自信がない時、認識する側は place_id を None にする"""

    place_id: Optional[str]
    at: float  # 画像を写した時刻


class Locator(Protocol):
    """今いる場所を見分けるもの（カメラの画像の照合、M6 の AprilTag など）"""

    def locate(self, now: float) -> Optional[Sighting]: ...


class ArrivalCheck:
    """止まった時刻より後の認識だけを数える"""

    def __init__(self, goal: str, stopped_at: float):
        self.goal = goal
        self.stopped_at = stopped_at
        self._count = 0
        self._last_at = stopped_at

    def update(self, sighting: Optional[Sighting], now: float) -> bool:
        """行き先にいると確かめられたら True。同じ画像の結果は1回と数える"""
        if sighting is None or sighting.at <= self._last_at or now - sighting.at > MAX_AGE_S:
            return False
        self._last_at = sighting.at
        self._count = self._count + 1 if sighting.place_id == self.goal else 0
        return self._count >= CONFIRMATIONS
