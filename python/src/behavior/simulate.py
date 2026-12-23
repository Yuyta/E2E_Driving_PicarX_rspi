"""行き先への移動を、仮の家と車で何百回も試す（ROADMAP の M5）

    uv run python -m src.behavior.simulate
    uv run python -m src.behavior.simulate --wrong 0.02 0.05 0.1 --unknown 0.2 --trips 300

場所の見分け（M4）がどれだけ当たれば、行き先への移動を使ってよいかを、車を動かす前に数で決める。
見えるもの（画像）は作らない。仮の家は場所のつながりだけで、見分けは、決めた割合で間違うか
「分からない」と答える。間違いは、同じ景色を見ている間は続くとする。景色が変わるのは、`VIEW_S` 秒
走った時と、止まってカメラの向きを変えた時。毎回別々に間違うとすると、止まって続けて3回見るだけで
消えてしまい、実際より良い成績になるため。

`--alike` は意地悪な家。間違える時はいつも同じ「似た場所」に見え、止まってカメラの向きを変えても、
半分は前と同じ間違いをする。

分かるのは、行動の決め方の良し悪しだけ。車が本当に曲がれるか、障害物を避けられるかは分からない。
"""

import argparse
import random
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Dict, List, Optional

from src.behavior.arrival import Sighting
from src.behavior.intents import GO_TO, Intent
from src.behavior.manager import ARRIVED, BehaviorManager
from src.e2e.intent import INTENT_ANY, INTENT_LEFT, INTENT_RIGHT
from src.e2e.places.graph import PlaceGraph

TICK_S = 0.5
VIEW_S = 2.0
LINK_S = (4.0, 14.0)  # 隣の場所へ移るのにかかる時間
OBEY = 0.9  # 分かれ道で、走行モデルが言われた向きへ曲がる割合
CARRIED = 0.1  # 前の頼みの後に、人が運んでいた割合
TRIP_LIMIT_S = 900.0
# 成績の呼び方
RIGHT, FALSE, GAVE_UP = "arrived", "false_arrival", "gave_up"


class MemoryPlaces:
    """場所グラフをファイルに書かずに持つ"""

    def __init__(self, graph: PlaceGraph):
        self.graph = graph

    def load(self) -> PlaceGraph:
        return self.graph

    @contextmanager
    def edit(self):
        yield self.graph


def make_home(rng: random.Random) -> PlaceGraph:
    """4〜7か所の家。1か所の出口は3つまでで、向きは重ならない"""
    graph = PlaceGraph()
    places = [graph.add_place(f"場所{i}") for i in range(rng.randint(4, 7))]
    free = {p.id: rng.sample([INTENT_ANY, INTENT_LEFT, INTENT_RIGHT], 3) for p in places}
    for i, place in enumerate(places[1:], 1):
        near = rng.choice([p for p in places[:i] if free[p.id]])
        graph.connect(near.name, place.name, free[near.id].pop(), free[place.id].pop())
    if rng.random() < 0.5:  # 輪になった家
        a, b = rng.sample(places, 2)
        if graph.link(a.id, b.id) is None and free[a.id] and free[b.id]:
            graph.connect(a.name, b.name, free[a.id].pop(), free[b.id].pop())
    return graph


def add_no_go(graph: PlaceGraph, start: str, goal: str, rng: random.Random) -> None:
    """行き止まりの場所の1つを、半分の家で「入らない場所」にする"""
    ends = [p for p in graph.places if p not in (start, goal) and len(graph.neighbors(p)) == 1]
    if ends and rng.random() < 0.5:
        graph.update_place(rng.choice(ends), no_go=True)


class Home:
    """仮の家と車。Pi の API と、場所の見分けの代わりになる"""

    def __init__(self, graph: PlaceGraph, start: str, wrong: float, unknown: float, rng, alike):
        self.graph, self.rng = graph, rng
        self.wrong, self.unknown, self.alike = wrong, unknown, alike
        self.src = self.dst = start
        self.left = self.length = 0.0
        self.turn, self.running = INTENT_ANY, False
        self._moved = 0.0  # 走った時間
        self.no_go_s = 0.0  # 入らない場所を走った時間
        self._views: Dict = {}

    @property
    def here(self) -> str:
        """本当にいる場所。移っている途中は、近い方"""
        return self.src if self.left > self.length / 2 else self.dst

    # --- 車が動く
    def advance(self) -> None:
        if not self.running:
            return
        if self.left <= 0:
            exits = [link for link in self.graph.links if self.dst in (link.a, link.b)]
            asked = [e for e in exits if e.passage(self.dst).intent == self.turn]
            link = self.rng.choice(asked if asked and self.rng.random() < OBEY else exits)
            self.src, self.dst = self.dst, link.other(self.dst)
            self.left = self.length = self.rng.uniform(*LINK_S)
        self.left -= TICK_S
        self._moved += TICK_S
        if self.graph.places[self.here].no_go:
            self.no_go_s += TICK_S

    # --- 場所の見分け
    def locate(self, now: float, direction: int = 0) -> Sighting:
        view = (int(self._moved / VIEW_S), direction)
        if view not in self._views:
            others = [p for p in self.graph.places if p != self.here]
            draw = self.rng.random()
            front = self._views.get((view[0], 0))
            if self.alike and direction and front and self.rng.random() < 0.5:
                self._views[view] = front
            elif draw < self.wrong:
                self._views[view] = others[0] if self.alike else self.rng.choice(others)
            elif draw < self.wrong + self.unknown:
                self._views[view] = None
            else:
                self._views[view] = ""  # 正しく見分ける
        seen = self._views[view]
        return Sighting(self.here if seen == "" else seen, now, direction)

    # --- Pi の API
    def get_status_sync(self):
        return SimpleNamespace(cliff=SimpleNamespace(guard_enabled=False))

    def get_health_sync(self):
        return SimpleNamespace(battery="ok")

    def autopilot_start_sync(self, intent):
        self.running, self.turn = True, intent

    def autopilot_intent_sync(self, intent):
        self.turn = intent

    def autopilot_status_sync(self):
        return {"running": self.running}

    def autopilot_stop_sync(self, intervention):
        self.running = False
        return {"running": False}

    def stop_sync(self):
        self.running = False
        return True


def trip(seed: int, wrong: float, unknown: float, alike: bool = False) -> Dict:
    """1回の「〇〇に行って」。outcome と、かかった時間"""
    rng = random.Random(seed)
    graph = make_home(rng)
    start, goal = rng.sample(list(graph.places), 2)
    add_no_go(graph, start, goal, rng)
    moved_by_hand = rng.random() < CARRIED
    graph.set_last_place(rng.choice(list(graph.places)) if moved_by_hand else start)
    home = Home(graph, start, wrong, unknown, rng, alike)
    manager = BehaviorManager(home, MemoryPlaces(graph), home)
    now = 0.0
    report = manager.request(Intent(GO_TO, graph.places[goal].name), now)
    while manager.active is not None and now < TRIP_LIMIT_S:
        now += TICK_S
        home.advance()
        report = manager.tick(now) or report
    if report.outcome == ARRIVED:
        outcome = RIGHT if home.here == goal else FALSE
    else:
        outcome = GAVE_UP
    return {"outcome": outcome, "report": report.outcome, "seconds": now, "no_go_s": home.no_go_s}


def measure(
    trips: int, wrong: float, unknown: float, first_seed: int = 0, alike: bool = False
) -> Dict:
    results = [trip(first_seed + i, wrong, unknown, alike) for i in range(trips)]
    counts = Counter(r["outcome"] for r in results)
    times = sorted(r["seconds"] for r in results if r["outcome"] == RIGHT)
    return {
        "wrong": wrong,
        "unknown": unknown,
        "trips": trips,
        **{name: counts[name] / trips for name in (RIGHT, FALSE, GAVE_UP)},
        "reports": Counter(r["report"] for r in results),
        "median_s": times[len(times) // 2] if times else None,
        "entered": sum(1 for r in results if r["no_go_s"] > 0) / trips,
        "no_go_s": max(r["no_go_s"] for r in results),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="仮の家で、行き先への移動を試す")
    parser.add_argument("--wrong", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--unknown", type=float, nargs="+", default=[0.2])
    parser.add_argument("--trips", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0, help="最初の家の番号")
    parser.add_argument("--alike", action="store_true", help="よく似た場所がある、意地悪な家")
    args = parser.parse_args(argv)
    print("見間違い 分からない | 着いた  着いていないのに着いた  あきらめた | 着くまで（中央値）")
    for unknown in args.unknown:
        for wrong in args.wrong:
            r = measure(args.trips, wrong, unknown, args.seed, args.alike)
            took = f"{r['median_s']:.0f}秒" if r["median_s"] else "—"
            print(
                f"{wrong:7.0%} {unknown:9.0%}  | {r[RIGHT]:5.0%} {r[FALSE]:15.1%} "
                f"{r[GAVE_UP]:17.0%}  | {took}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
