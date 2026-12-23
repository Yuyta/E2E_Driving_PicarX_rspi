"""到着の検証（ROADMAP の M5）。「着いた」は、測って確かめた時だけ言う

- Pi の自律走行を止めてから、カメラの向きを変えて見直す（走りながらの一瞬の見え方で決めない。
  止まったまま同じ向きを何度見ても、同じ答えが返るだけなので、向きごとに1回だけ数える）
- 見直した中に行き先が見え、ここまでの見え方と合わせた確からしさ（`belief.py`）も高い
- 認識の結果が新しい（止まる前の画像の結果を使わない）

どれかが欠ければ「確かめられない」になる。走った時間や、送った指令は根拠にしない。
"""

from dataclasses import dataclass
from typing import Dict, Optional, Protocol

MAX_AGE_S = 2.0
# 止まって見直す向き（度、正が右）。正面は、走っていた時と同じ景色なので数えない
SIDES = (-50, 50)
# 着いたと言ってよい確からしさ
ARRIVED_SURE = 0.97


@dataclass(frozen=True)
class Sighting:
    """場所の認識の1回分。自信がない時、認識する側は place_id を None にする"""

    place_id: Optional[str]
    at: float  # 画像を写した時刻
    direction: int = 0  # カメラの向き（度）


class Locator(Protocol):
    """今いる場所を見分けるもの（カメラの画像の照合、M6 の AprilTag など）

    direction が 0 でない時は、車は止まっている。カメラをその向きへ振り、向き終わるのを待ってから
    見分ける（待つ間も、人の「止まって」は先に Pi へ届く）。画像がないなどの時は None を返す。
    """

    def locate(self, now: float, direction: int = 0) -> Optional[Sighting]: ...


class ArrivalCheck:
    """止まった時刻より後の認識だけを、向きごとに1回ずつ数える"""

    def __init__(self, goal: str, stopped_at: float):
        self.goal = goal
        self.stopped_at = stopped_at
        self._seen: Dict[int, Optional[str]] = {}

    def next_direction(self) -> Optional[int]:
        """次に見る向き。全部見たら None"""
        return next((d for d in SIDES if d not in self._seen), None)

    def update(self, sighting: Optional[Sighting], now: float) -> bool:
        """新しい向きの、止まった後の認識なら数えて True"""
        if (
            sighting is None
            or sighting.at <= self.stopped_at
            or now - sighting.at > MAX_AGE_S
            or sighting.direction not in SIDES
            or sighting.direction in self._seen
        ):
            return False
        self._seen[sighting.direction] = sighting.place_id
        return True

    @property
    def goal_seen(self) -> bool:
        return self.goal in self._seen.values()
