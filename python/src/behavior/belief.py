"""今いる場所の推定。1回の見え方で決めず、場所のつながりと合わせて考える（ROADMAP の M5）

場所の見分けは、目標どおりでも 20 回に 1 回ほど間違う。1回ごとの答えで決めると、見間違えた所で
曲がり、行き先を1回見間違えただけで止まる。場所ごとに「ここにいる確からしさ」を持ち、

- 走っている間は、つながっている隣へ少しずつ移す。遠くの場所へ急に移ったとは考えない
- 見えた場所の確からしさを上げる。同じ景色は1回分しか数えない（止まったまま何度見ても、同じ間違いを
  繰り返すだけのため）。景色が変わるのは、走った時と、止まってカメラの向きを変えた時
"""

from typing import Dict, Optional, Set

from src.behavior.arrival import Sighting
from src.e2e.places.graph import PlaceGraph

# 見分けが間違う割合の見積もり。M4 で方法を選ぶ時の上限（recognize.MAX_WRONG）と同じ
WRONG = 0.05
# 走っている時に、景色が入れ替わるのにかかる時間と、隣の場所へ移るのにかかる時間の見積もり
VIEW_S = 2.0
LINK_S = 9.0
# 持ち上げて運ばれた時などのために、どこにいる見込みもゼロにはしない
STRAY = 0.01
# 最後にいた場所から動いていない見込み。見え方が割れた時だけ効くよう、低めにする
STILL_THERE = 0.5
SURE = 0.8


class PlaceBelief:
    def __init__(self, last_place: Optional[str] = None) -> None:
        """last_place は、最後にいた場所（会話で教わったか、前に確かめた所）"""
        self._last = last_place
        self._chance: Dict[str, float] = {}
        self._at: Optional[float] = None
        self._looked: Set[int] = set()  # 止まってから見た向き

    def chance(self, place_id: Optional[str]) -> float:
        return self._chance.get(place_id or "", 0.0)

    def place(self, sure: float = SURE) -> Optional[str]:
        """いると思える場所。どこかに決められなければ None"""
        if not self._chance:
            return None
        best = max(self._chance, key=self._chance.__getitem__)
        return best if self._chance[best] >= sure else None

    def update(self, graph: PlaceGraph, sighting: Optional[Sighting], moving: bool) -> None:
        if not graph.places or sighting is None:
            return
        if self._at is not None and sighting.at < self._at:
            return
        passed = 0.0 if self._at is None else sighting.at - self._at
        self._at = sighting.at
        chance = {place: self._chance.get(place, STRAY) for place in graph.places}
        if not self._chance:
            chance = self._first(graph)
        if moving:
            self._looked = {0}  # 止まった直後の正面は、走っていた時と同じ景色
            chance = self._spread(graph, chance, min(passed / LINK_S, 0.5))
            weight = min(passed / VIEW_S, 1.0)
        else:
            weight = 0.0 if sighting.direction in self._looked else 1.0
            self._looked.add(sighting.direction)
        if sighting.place_id in chance and len(chance) > 1:
            miss = (WRONG / (len(chance) - 1)) ** weight
            hit = (1.0 - WRONG) ** weight
            chance = {p: c * (hit if p == sighting.place_id else miss) for p, c in chance.items()}
        total = sum(chance.values())
        self._chance = {place: c / total for place, c in chance.items()}

    def _first(self, graph: PlaceGraph) -> Dict[str, float]:
        if self._last not in graph.places or len(graph.places) == 1:
            return dict.fromkeys(graph.places, 1.0 / len(graph.places))
        other = (1.0 - STILL_THERE) / (len(graph.places) - 1)
        return {p: STILL_THERE if p == self._last else other for p in graph.places}

    @staticmethod
    def _spread(graph: PlaceGraph, chance: Dict[str, float], share: float) -> Dict[str, float]:
        """share の分だけ、つながっている隣へ移す"""
        after = dict.fromkeys(chance, STRAY * share / len(chance))
        for place, c in chance.items():
            near = [link.other(place) for link in graph.links if place in (link.a, link.b)]
            near = [p for p in near if p in chance]
            after[place] += c * (1.0 - share if near else 1.0)
            for other in near:
                after[other] += c * share / len(near)
        return after
