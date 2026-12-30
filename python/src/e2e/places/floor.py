"""場所ごとの床センサーの基準（ROADMAP の M4）。校正の値が、その場所の普段の床と違えば知らせる。

Pi は走り始める前に「今いる床」で段差の閾値を決める。暗い敷物の上で校正すると閾値が低くなり、
段差に気づくのが遅れる。しかし Pi は普段の床を知らないので、気づけるのは極端な時だけになる。
PC が場所ごとに床の値を覚えておき、いつもと違う床で校正した時に人へ知らせる。
光をほとんど返さない敷物（60 未満）は、比べる前に Pi が校正を断る（2026-12-31 の敷物は約30）。

- **Pi の判断は変えない**。閾値の計算、校正を断る下限、段差で止まる判断は Pi だけが持つ。
  覚えた値を Pi へ送って閾値にすることもしない（部屋を間違えた時に、段差を見逃すため）
- 違う床の値は、`--accept` を付けた時だけ覚える。自動で混ぜると基準が少しずつずれ、
  比べる意味がなくなる
- 1つの場所に床が複数あってよい（板の床と敷物）。覚えたどれかに近ければ「普段の床」とみなす

使い方（車を床に置き、走行サーバーを動かしておく。車は動かない）:
    uv run python -m src.e2e.places.floor check リビング
    uv run python -m src.e2e.places.floor check リビング --accept   # 敷物の上も普段の床として覚える
    uv run python -m src.e2e.places.floor list
    uv run python -m src.e2e.places.floor forget リビング
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence

import httpx

from src.e2e.places.graph import Place, PlaceError, PlaceStore, default_path
from src.picarx_client.client import PicarxClient

# 覚えた値の何倍（または何分の1）までを同じ床とみなすか。同じ白い床でも、日によって
# 991〜1240 と約1.25倍違った（rust/src/safety/mod.rs の試験の値）。敷物やコードとの違いは2倍を超える
SAME_FLOOR_RATIO = 1.6
# 1つの場所で覚える数。古いものから消す
MAX_FLOORS = 10

FIRST = "first"  # この場所で初めて測った
SAME = "same"  # 普段の床
DIFFERENT = "different"  # 覚えたどの床とも違う


@dataclass
class FloorCheck:
    kind: str
    baseline: List[int]
    known: Optional[List[int]] = None  # 覚えた中で一番近い床
    darker: bool = False  # 普段より暗い（閾値が下がり、段差に気づくのが遅れる）

    @property
    def remember(self) -> bool:
        return self.kind != DIFFERENT

    def text(self, name: str) -> str:
        values = " / ".join(map(str, self.baseline))
        if self.kind == FIRST:
            return f"「{name}」の床の値を初めて測りました: {values}"
        known = " / ".join(map(str, self.known or []))
        if self.kind == SAME:
            return f"「{name}」の普段の床です: {values}（覚えた値 {known}）"
        reason = (
            "普段より暗いので、段差に気づくのが遅れるおそれがあります。"
            if self.darker
            else "別の部屋にいるか、違う床の上にいるかもしれません。"
        )
        return (
            f"「{name}」の普段の床と違います: {values}（覚えた値 {known}）。{reason}"
            "コードや敷物の上にないか確かめてください"
        )


def floor_gap(a: Sequence[int], b: Sequence[int]) -> float:
    """左・中央・右で一番大きい違い（倍率。同じなら 1）"""
    return max(max(x, y) / max(min(x, y), 1) for x, y in zip(a, b))


def compare(place: Place, baseline: Sequence[int]) -> FloorCheck:
    """校正の値を、その場所で覚えた床と比べる"""
    values = [int(v) for v in baseline]
    if len(values) != 3:
        raise PlaceError("床の値は左・中央・右の3つが必要です")
    if not place.floors:
        return FloorCheck(FIRST, values)
    known = min((f["baseline"] for f in place.floors), key=lambda f: floor_gap(f, values))
    if floor_gap(known, values) <= SAME_FLOOR_RATIO:
        return FloorCheck(SAME, values, known)
    darker = any(v * SAME_FLOOR_RATIO < k for v, k in zip(values, known))
    return FloorCheck(DIFFERENT, values, known, darker)


def check_floor(
    store: PlaceStore, name: str, baseline: Sequence[int], accept: bool = False
) -> FloorCheck:
    """比べて、普段の床なら覚える。違う床は accept の時だけ覚える"""
    with store.edit() as graph:
        place = graph.get(name)
        result = compare(place, baseline)
        if result.remember or accept:
            now = datetime.now().isoformat(timespec="seconds")
            floors = [*place.floors, {"at": now, "baseline": result.baseline}]
            place.floors = floors[-MAX_FLOORS:]
    return result


def calibrated_baseline(client) -> Optional[List[int]]:
    """Pi の今の校正の値。段差の検知を切っているか、まだ校正していなければ None"""
    calibration = client.get_status_sync().cliff.calibration
    return list(calibration.baseline) if calibration is not None else None


def main(argv: Optional[List[str]] = None, client=None) -> int:
    parser = argparse.ArgumentParser(description="Usual floor sensor values of each place (M4)")
    parser.add_argument("--file", default=str(default_path()), help="Place graph file (JSON)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="Calibrate on this floor and compare with the usual values")
    p.add_argument("place")
    p.add_argument("--accept", action="store_true", help="Remember a different floor as usual too")
    sub.add_parser("list", help="Show the remembered values")
    p = sub.add_parser("forget", help="Forget the values of a place")
    p.add_argument("place")
    args = parser.parse_args(argv)

    store = PlaceStore(args.file)
    try:
        if args.command == "list":
            for place in store.load().places.values():
                values = ["/".join(map(str, f["baseline"])) for f in place.floors]
                print(f"{place.name}: {'、'.join(values) or 'まだ測っていません'}")
            return 0
        if args.command == "forget":
            with store.edit() as graph:
                place = graph.get(args.place)
                place.floors = []
            print(f"「{place.name}」の床の値を忘れました")
            return 0
        name = store.load().get(args.place).name  # 知らない場所なら、測る前に断る
        client = client or PicarxClient.for_command()
        client.calibrate_floor_sync()
        baseline = calibrated_baseline(client)
        if baseline is None:
            print("Pi に校正の値がありません", file=sys.stderr)
            return 1
        result = check_floor(store, name, baseline, args.accept)
        print(result.text(name))
        if result.kind == DIFFERENT:
            print("普段の床として覚えました" if args.accept else "この値は覚えていません")
            return 0 if args.accept else 2
        return 0
    except PlaceError as exc:
        print(exc, file=sys.stderr)
    except httpx.HTTPStatusError as exc:
        print(f"床を校正できません: {exc.response.text}", file=sys.stderr)
    except httpx.HTTPError as exc:
        print(f"Pi とつながりません: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
