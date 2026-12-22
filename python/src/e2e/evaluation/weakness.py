"""走行の記録から、介入や自動停止が集中する状況を見つける（ROADMAP の M8「不足の検知」）

`data/runs/<run_id>/` の `cycles.jsonl`（1周ごとの状況）と `interventions.jsonl`（介入）を合わせ、
状況ごとに「走った時間あたりの回数」を全体と比べる。学習データを足すべき状況の候補になる。

- **起きる2秒前の状況で数える**。起きた瞬間で見ると「障害物で止まるのは、前が近い時」のような
  当たり前の結果しか出ない
- **回数ではなく率で比べる**。よく走った状況ほど回数は増えるため
- **偶然を除く**。その状況の時間に全体と同じ率で起きたとしたら、これだけの回数になる確率が
  1% 未満で、3回以上の時だけ「集中している」とする。短い記録では何も出ないのが正しい
- 人が走行を終えた操作（`manual_intervention` で走行が終わったもの）は、失敗ではないので除く
- 自信の低さは、「進めない」の出力が 0.35〜0.65 だった割合で見る。介入が起きる前の兆しになるが、
  確かめた基準ではないので、参考として並べるだけにする

使い方:
    uv run python -m src.e2e.evaluation.weakness --runs_dir data/runs
    uv run python -m src.e2e.evaluation.weakness --model v006 --json
"""

import argparse
import json
import math
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

LEAD_S = 2.0  # 介入の何秒前の状況を見るか
MATCH_S = 1.5  # その時刻の前に、この秒数以内の記録がなければ「不明」
MAX_GAP_S = 0.5  # 記録が途切れた時間を、走った時間に数えない
MIN_EVENTS = 3
MAX_CHANCE = 0.01
UNSURE = (0.35, 0.65)

Situation = Tuple[str, str]


def _distance(value: Optional[float]) -> str:
    if value is None:
        return "分からない"
    if value < 40:
        return "40cm 未満"
    if value < 80:
        return "40〜80cm"
    if value < 150:
        return "80〜150cm"
    return "150cm 以上"


def _steer(value: Optional[float]) -> str:
    if value is None:
        return "分からない"
    if value <= -10:
        return "左へ曲がっている"
    if value >= 10:
        return "右へ曲がっている"
    return "ほぼ直進"


INTENTS = {"any": "おまかせ", "left": "左", "right": "右"}


def situations(cycle: Dict[str, Any]) -> List[Situation]:
    """1周の状況。1つの見方につき1つ（組み合わせると、1つあたりの記録が少なくなりすぎる）"""
    return [
        ("前の距離", _distance(cycle.get("distance_cm"))),
        ("舵", _steer(cycle.get("steer_deg"))),
        ("意図", INTENTS.get(cycle.get("intent"), str(cycle.get("intent") or "分からない"))),
        ("減速", "減速中" if cycle.get("slow") else "ふつう"),
    ]


def chance(count: int, expected: float) -> float:
    """平均 expected 回の偶然の出来事が、count 回以上起きる確率（ポアソン分布）"""
    if count <= 0:
        return 1.0
    if expected <= 0:
        return 0.0
    below = sum(
        math.exp(-expected + k * math.log(expected) - math.lgamma(k + 1)) for k in range(count)
    )
    return max(0.0, 1.0 - below)


@dataclass
class Bucket:
    view: str
    value: str
    seconds: float = 0.0
    events: int = 0
    triggers: Dict[str, int] = field(default_factory=dict)
    per_min: Optional[float] = None
    chance: float = 1.0
    unsure_percent: Optional[float] = None
    weak: bool = False


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """途中で電源が切れた行は読み飛ばす"""
    if not path.is_file():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _is_failure(event: Dict[str, Any]) -> bool:
    return not (event.get("trigger") == "manual_intervention" and event.get("ends_run"))


def analyze(run_dirs: Iterable[Path], model: Optional[str] = None) -> Dict[str, Any]:
    seconds: Counter = Counter()
    unsure: Counter = Counter()
    answered: Counter = Counter()
    events: Dict[Situation, Counter] = defaultdict(Counter)
    total_s, total_events, unmatched, runs = 0.0, 0, 0, 0
    for run_dir in run_dirs:
        try:
            info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if model and info.get("model_version") != model:
            continue
        cycles = _read_jsonl(run_dir / "cycles.jsonl")
        driving = [c for c in cycles if c.get("phase") == "driving" and "t" in c]
        if not driving:
            continue
        runs += 1
        times = [c["t"] for c in cycles if "t" in c]
        for cycle in driving:
            after = bisect_right(times, cycle["t"])
            gap = times[after] - cycle["t"] if after < len(times) else 0.0
            held = min(gap, MAX_GAP_S)
            total_s += held
            blocked = cycle.get("blocked")
            for key in situations(cycle):
                seconds[key] += held
                if blocked is not None:
                    answered[key] += 1
                    unsure[key] += UNSURE[0] <= blocked <= UNSURE[1]
        drive_times = [c["t"] for c in driving]
        for event in filter(_is_failure, _read_jsonl(run_dir / "interventions.jsonl")):
            total_events += 1
            moment = float(event.get("elapsed_s") or 0.0) - LEAD_S
            at = bisect_right(drive_times, moment) - 1
            if at < 0 or moment - drive_times[at] > MATCH_S:
                unmatched += 1
                continue
            for key in situations(driving[at]):
                events[key][str(event.get("trigger"))] += 1

    matched = total_events - unmatched
    rate = matched / total_s if total_s > 0 else 0.0
    buckets = []
    for key, held in seconds.items():
        count = sum(events[key].values())
        p = chance(count, rate * held)
        buckets.append(
            Bucket(
                *key,
                seconds=round(held, 1),
                events=count,
                triggers=dict(events[key].most_common()),
                per_min=round(count * 60 / held, 2) if held > 0 else None,
                chance=round(p, 4),
                unsure_percent=(
                    round(100 * unsure[key] / answered[key], 1) if answered[key] else None
                ),
                weak=count >= MIN_EVENTS and p < MAX_CHANCE,
            )
        )
    buckets.sort(key=lambda b: (not b.weak, b.chance, -b.events))
    return {
        "runs": runs,
        "seconds": round(total_s, 1),
        "events": total_events,
        "unmatched": unmatched,
        "per_min": round(rate * 60, 2),
        "situations": [asdict(b) for b in buckets],
    }


def format_report(result: Dict[str, Any]) -> str:
    lines = [
        f"走行 {result['runs']} 回、自律で走った {result['seconds'] / 60:.1f} 分、"
        f"介入と自動停止 {result['events']} 回（{LEAD_S:g}秒前の状況が分かるのは "
        f"{result['events'] - result['unmatched']} 回、1分あたり {result['per_min']:.2f} 回）"
    ]
    weak = [b for b in result["situations"] if b["weak"]]
    if weak:
        lines.append("\n介入が集中している状況（学習データを足す候補）:")
        for b in weak:
            what = "、".join(f"{name} {n}" for name, n in b["triggers"].items())
            lines.append(
                f"- {b['view']}: {b['value']} — 1分あたり {b['per_min']:.2f} 回"
                f"（{b['seconds']:.0f}秒で {b['events']} 回。{what}）"
            )
    else:
        lines.append("\n集中している状況は見つかりません。記録が短い時は、まだ判断できません。")
    lines.append("\n全部の状況:")
    for b in result["situations"]:
        rate = "-" if b["per_min"] is None else f"{b['per_min']:.2f}"
        unsure = "-" if b["unsure_percent"] is None else f"{b['unsure_percent']:.0f}%"
        lines.append(
            f"  {b['view']}: {b['value']}  {b['seconds']:.0f}秒  {b['events']}回  "
            f"{rate}回/分  迷い {unsure}"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Situations where interventions concentrate")
    parser.add_argument("--runs_dir", default="data/runs")
    parser.add_argument("--model", help="Only this model version")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    args = parser.parse_args(argv)
    root = Path(args.runs_dir)
    result = analyze(sorted(p for p in root.glob("*") if p.is_dir()), args.model)
    if not result["runs"]:
        print(f"走行の記録がありません: {args.runs_dir}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
