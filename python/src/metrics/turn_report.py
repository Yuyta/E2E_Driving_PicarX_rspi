"""記録した応答時間を、会話の種類とモデルごとに集計する。

uv run python -m src.metrics.turn_report
uv run python -m src.metrics.turn_report --by-route --since 2026-12-13

--by-route は Agent が通った道（走行の即答、資料の検索など）でも分ける。
道が記録されていない古い行は「-」。
--since はその日時（UTC、ISO 形式の先頭）以降の行だけを数える。切り替えの前後を比べる時に使う。
--by-intent は、規則が通った道と、1つの判定器（agents/intent_judge.py）が決めた種類の組み合わせを
数える。判定器に任せる前に、実際の会話で両者がどれだけ食い違うかを見るため。
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from src.metrics.turn_timing import timings_path

COLUMNS = (
    ("stt_sec", "文字起こし"),
    ("ack_audio_sec", "相づち"),
    ("stopped_sec", "停止"),
    ("reply_ready_sec", "返事の作成"),
    ("reply_audio_sec", "返事の流れ始め"),
)


def load(path: Path) -> List[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records


def percentile(values: List[float], ratio: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(ratio * (len(ordered) - 1))))
    return ordered[index]


def summarize(
    records: Iterable[dict], by_route: bool = False, since: str = ""
) -> Dict[Tuple[str, ...], Dict[str, Optional[str]]]:
    groups: Dict[Tuple[str, ...], List[dict]] = defaultdict(list)
    for record in records:
        if not record.get("ok") or str(record.get("at") or "") < since:
            continue
        kind = record.get("kind") or "-"
        if record.get("surface"):  # 統合チャット。声の目標がある会話とは分ける
            kind = f"{record['surface']}:{kind}"
        key: Tuple[str, ...] = (
            kind,
            record.get("model") or "-",
            record.get("input") or "-",
        )
        if by_route:
            key += (record.get("route") or "-",)
        groups[key].append(record)

    table = {}
    for key, rows in sorted(groups.items()):
        cells: Dict[str, Optional[str]] = {"n": str(len(rows))}
        for column, _ in COLUMNS:
            values = [row[column] for row in rows if row.get(column) is not None]
            cells[column] = (
                f"{statistics.median(values):.1f} / {percentile(values, 0.9):.1f}"
                if values
                else None
            )
        table[key] = cells
    return table


def intent_table(
    records: Iterable[dict], since: str = ""
) -> Dict[Tuple[str, str], Tuple[int, Optional[float]]]:
    """（規則の道, 判定器の種類）ごとの（回数, 点数の差の中央値）。判定器の記録がない行は数えない"""
    margins: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for record in records:
        if not record.get("intent") or str(record.get("at") or "") < since:
            continue
        key = (record.get("route") or "-", record["intent"])
        counts[key] += 1
        if record.get("intent_margin") is not None:
            margins[key].append(float(record["intent_margin"]))
    return {
        key: (n, statistics.median(margins[key]) if margins[key] else None)
        for key, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    }


def print_intents(records: List[dict], since: str) -> None:
    table = intent_table(records, since)
    if not table:
        print("判定器の記録がありません")
        return
    print("規則の道 | 判定器の種類 | 回数 | 点数の差の中央値")
    for (route, intent), (n, margin) in table.items():
        print(f"{route} | {intent} | {n} | {'-' if margin is None else f'{margin:.2f}'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--by-route", action="store_true", help="Agent が通った道でも分ける")
    parser.add_argument("--since", default="", help="この日時（UTC）以降だけ。例: 2026-12-13")
    parser.add_argument(
        "--by-intent", action="store_true", help="規則の道と判定器の種類の組み合わせを数える"
    )
    args = parser.parse_args()
    path = args.file or timings_path()
    if args.by_intent:
        print_intents(load(path), args.since)
        return
    table = summarize(load(path), by_route=args.by_route, since=args.since)
    if not table:
        print(f"記録がありません: {path}")
        return

    header = ["種類", "モデル", "入力"] + (["道"] if args.by_route else []) + ["回数"]
    header += [label for _, label in COLUMNS]
    print("値は秒。中央値 / 90パーセンタイル。入力が終わった時からの時間")
    print(" | ".join(header))
    for key, cells in table.items():
        row = list(key) + [cells["n"]]
        row += [cells[column] or "-" for column, _ in COLUMNS]
        print(" | ".join(row))


if __name__ == "__main__":
    main()
