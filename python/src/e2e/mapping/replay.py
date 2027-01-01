"""走行の記録から地図を描き直す。保存した地図を開いて見る（ROADMAP の M4）

車を走らせずに地図を確かめるための道具。Pi の自律走行の記録（`data/runs/<走行ID>/cycles.jsonl`）を
時刻の順に読み、指令した速度と舵角で推測航法をやり直し、前方の距離を地図に書く。人がパッドで
引き継いだ区間は、PC が記録した修正操作（`data/interventions/<走行ID>/labels.jsonl`）で埋める。

時刻のそろえ方: Pi の記録は走行の開始からの秒（`t`）、修正操作は PC の時計。差は1回の走行の中では
一定なので、Pi が記録した引き継ぎの開始（`interventions.jsonl` の `elapsed_s`）と PC の引き継ぎの
最初のフレームが一番多く合う差を、走行ごとに1つ選ぶ。`takeover_id` では合わせない。PC は人がパッドを
触り直すたびに、Pi は自律走行を止めた時だけ数えるので、同じ番号が別の引き継ぎを指すことがある。

1つの記録の後は、次の記録までか、指令の期限（TTL）までのどちらか短い間だけ、その速度と舵角で
動いたとみなす。障害物や段差で止まっている周期は動かない。

速度の係数とホイールベースは `configs/motion.toml` の実測を使う。車を直して値が変わった時は、
走行ID の日時に合う値（`[[map.before]]`）を使う。

限界: 指令を元にした推定で、実際の動きではない。車輪の空転や、舵の中心のずれ（2026-11 の床の走行では
舵 0 で毎秒約 14° 左へ曲がっていた。`--drift_dps 14` で足せる）の分だけ実際の道とずれる。
人の操作を Pi の安全装置が断ったかは修正操作の記録に残らないので、断られた分も動いたとみなす。

使い方:
    uv run python -m src.e2e.mapping.replay --run data/runs/20261116_215858
    uv run python -m src.e2e.mapping.replay --run data/runs/20261116_215858 --show --save_map
    uv run python -m src.e2e.mapping.replay --map data/maps/home.npz --show

`--run data/runs` や `--map data/maps` なら、その中のいちばん新しいものを使う。
"""

import argparse
import json
import math
import statistics
import sys
import zipfile
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from . import picture
    from .occupancy_grid import OccupancyGridMap, odometry_calibration
except ImportError:
    from src.e2e.mapping import picture
    from src.e2e.mapping.occupancy_grid import OccupancyGridMap, odometry_calibration

DEFAULT_TTL_MS = 400
DEFAULT_OUT_DIR = Path("data") / "maps"
# PC と Pi の引き継ぎの開始を同じものとみなす差（秒）。実測のばらつきは 0.1 秒以内
SAME_START_S = 0.5


@dataclass
class Step:
    t: float  # 走行の開始からの秒
    speed: int  # 0 は止まっている。負は後退
    steer_deg: float
    distance_cm: Optional[float]  # 地図に書く距離（分からない時は None）
    source: str  # "auto"（Pi の自律走行）か "human"（パッドでの修正操作）


@dataclass
class ReplaySummary:
    run_id: str
    steps: int
    auto_s: float
    human_s: float
    path_m: float
    heading_change_deg: float
    right_turn_s: float
    left_turn_s: float
    skipped_takeovers: List[int]


def _read_jsonl(path: Path) -> List[Dict]:
    if not path.is_file():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pick_run(path: Path) -> Path:
    """走行のフォルダ。置き場（data/runs）を渡されたら、記録のあるいちばん新しい走行"""
    if (path / "cycles.jsonl").is_file():
        return path
    runs = sorted(p.parent for p in path.glob("*/cycles.jsonl"))  # 走行ID は日時
    if not runs:
        raise FileNotFoundError(
            f"{path} に走行の記録（cycles.jsonl）がありません。"
            "走行のフォルダ（data/runs/<走行ID>）を指定してください"
        )
    return runs[-1]


def pick_map(path: Path) -> Path:
    """地図のファイル。置き場（data/maps）を渡されたら、いちばん新しい地図"""
    if path.is_file():
        return path
    # 「.」で始まるものは、保存の途中の一時ファイル
    maps = [p for p in path.glob("*.npz") if not p.name.startswith(".")]
    if not maps:
        raise FileNotFoundError(
            f"{path} に保存した地図（.npz）がありません。先に走行の記録から作ってください: "
            "uv run python -m src.e2e.mapping.replay --run data/runs --save_map"
        )
    return max(maps, key=lambda p: p.stat().st_mtime)


def _number(value) -> Optional[float]:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _clock_shift(
    starts: List[Dict], first_ts: Dict[int, float], moving_ts: List[float], driving_t: List[float]
) -> Optional[float]:
    """PC の時刻に足すと Pi の走行の秒になる差。Pi に引き継ぎの開始の記録がなければ None

    開始どうしの組を1つずつ試し、ほかの開始も一番多く合う差を選ぶ。同じなら、人が動かしている間に
    Pi が自律走行していないもの、それも同じなら、2つの時計の差が小さいものにする"""
    candidates = []
    for start in starts:
        at = _number(start.get("elapsed_s"))
        if at is None:
            continue
        clock = _number(start.get("time"))
        for ts in first_ts.values():
            candidates.append((at - ts, abs(ts - clock) if clock is not None else 0.0))

    def score(candidate: Tuple[float, float]) -> Tuple[int, int, float]:
        shift, clock_gap = candidate
        matched = sum(
            any(abs(ts + shift - start["elapsed_s"]) <= SAME_START_S for ts in first_ts.values())
            for start in starts
            if _number(start.get("elapsed_s")) is not None
        )
        overlap = 0
        for ts in moving_ts:
            i = bisect_left(driving_t, ts + shift)
            if 0 < i < len(driving_t) and driving_t[i] - driving_t[i - 1] <= SAME_START_S:
                overlap += 1
        return matched, -overlap, -clock_gap

    return max(candidates, key=score)[0] if candidates else None


def load_steps(
    run_dir: Path, corrections_dir: Optional[Path] = None
) -> Tuple[List[Step], int, List[int]]:
    """走行の記録を時刻の順の Step にする。(steps, TTL のミリ秒, そろえられなかった引き継ぎ)"""
    run_dir = Path(run_dir)
    cycles_path = run_dir / "cycles.jsonl"
    if not cycles_path.is_file():
        raise FileNotFoundError(
            f"{cycles_path} がありません（Pi の走行の記録のフォルダを指定してください）"
        )
    run = {}
    if (run_dir / "run.json").is_file():
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    ttl_ms = int((run.get("settings") or {}).get("ttl_ms") or DEFAULT_TTL_MS)

    steps: List[Step] = []
    for row in _read_jsonl(cycles_path):
        t = _number(row.get("t"))
        if t is None:
            continue
        driving = row.get("phase") == "driving"
        speed = int(row.get("speed") or 0) if driving else 0
        steps.append(
            Step(
                t=t,
                speed=speed,
                steer_deg=float(row.get("steer_deg") or 0),
                distance_cm=_number(row.get("distance_cm")),
                source="auto",
            )
        )

    # 人の修正操作。PC の時計を、走行ごとに1つの差で Pi の時刻へそろえる
    skipped: List[int] = []
    corrections_dir = corrections_dir or (run_dir.parent.parent / "interventions" / run_dir.name)
    labels = _read_jsonl(Path(corrections_dir) / "labels.jsonl")
    if labels:
        starts = [
            row
            for row in _read_jsonl(run_dir / "interventions.jsonl")
            if row.get("kind") == "human" and row.get("takeover_id") is not None
        ]
        labels = [
            row
            for row in labels
            if row.get("takeover_id") is not None and _number(row.get("timestamp")) is not None
        ]
        first_ts: Dict[int, float] = {}
        for row in labels:
            first_ts.setdefault(row["takeover_id"], float(row["timestamp"]))
        moving_ts = [
            float(row["timestamp"]) for row in labels if (row.get("command") or {}).get("speed")
        ]
        driving_t = sorted(s.t for s in steps if s.speed != 0)
        shift = _clock_shift(starts, first_ts, moving_ts, driving_t)
        if shift is None:
            skipped = list(first_ts)
            labels = []
        for row in labels:
            command = row.get("command") or {}
            far = bool(row.get("distance_far"))
            steps.append(
                Step(
                    t=float(row["timestamp"]) + shift,
                    speed=int(command.get("speed") or 0),
                    steer_deg=float(command.get("steering_deg") or 0),
                    distance_cm=None if far else _number(row.get("distance_cm")),
                    source="human",
                )
            )
    steps.sort(key=lambda s: s.t)
    return steps, ttl_ms, skipped


def load_events(run_dir: Path) -> List[Dict]:
    """地図に印を付ける出来事（スタック、段差停止、障害物停止）"""
    kinds = {"cliff_detected": "cliff", "obstacle_stop": "obstacle"}
    events = []
    for row in _read_jsonl(Path(run_dir) / "interventions.jsonl"):
        t = _number(row.get("elapsed_s"))
        flag = row.get("flag")
        kind = flag if flag == "no_motion" else kinds.get(row.get("trigger"))
        if t is not None and kind:
            events.append({"t": t, "kind": kind})
    return events


def replay(
    steps: List[Step],
    grid_map: OccupancyGridMap,
    ttl_ms: int = DEFAULT_TTL_MS,
    drift_dps: float = 0.0,
    run_id: str = "",
    skipped: Optional[List[int]] = None,
) -> ReplaySummary:
    """Step を順に地図へ反映する。drift_dps は動いている間に足す左回りの向きの変化（度/秒）"""
    gaps = [b.t - a.t for a, b in zip(steps, steps[1:]) if b.t > a.t]
    typical = statistics.median(gaps) if gaps else ttl_ms / 1000.0
    times = {"auto": 0.0, "human": 0.0}
    track = []
    right = left = path = heading = 0.0
    for i, step in enumerate(steps):
        distance = math.nan if step.distance_cm is None else step.distance_cm
        pose = (grid_map.robot_x, grid_map.robot_y, grid_map.robot_theta)
        track.append((step.t, *pose, distance, step.source == "human"))
        if step.distance_cm is not None:
            grid_map.update_sensor_ultrasonic(step.distance_cm)
        if step.speed == 0:
            continue
        gap = steps[i + 1].t - step.t if i + 1 < len(steps) else typical
        dt = max(0.0, min(gap, ttl_ms / 1000.0))
        if dt <= 0:
            continue
        before = (grid_map.robot_x, grid_map.robot_y, grid_map.robot_theta)
        grid_map.update_odometry(step.speed, step.steer_deg, int(round(dt * 1000)))
        if drift_dps:
            grid_map.robot_theta = (grid_map.robot_theta + math.radians(drift_dps) * dt) % (
                2 * math.pi
            )
        times[step.source] += dt
        path += math.hypot(grid_map.robot_x - before[0], grid_map.robot_y - before[1])
        turn = (grid_map.robot_theta - before[2] + math.pi) % (2 * math.pi) - math.pi
        heading += turn
        if step.steer_deg > 0:
            right += dt
        elif step.steer_deg < 0:
            left += dt
    if track:
        pose = (grid_map.robot_x, grid_map.robot_y, grid_map.robot_theta)
        track.append((steps[-1].t + typical, *pose, math.nan, steps[-1].source == "human"))
        grid_map.track = np.array(track, dtype=np.float64)
    return ReplaySummary(
        run_id=run_id,
        steps=len(steps),
        auto_s=times["auto"],
        human_s=times["human"],
        path_m=path,
        heading_change_deg=math.degrees(heading),
        right_turn_s=right,
        left_turn_s=left,
        skipped_takeovers=list(skipped or []),
    )


def format_summary(s: ReplaySummary) -> str:
    lines = [
        f"走行 {s.run_id}: 記録 {s.steps} 件",
        f"  動いた時間: 自律走行 {s.auto_s:.1f} 秒、手動操縦 {s.human_s:.1f} 秒",
        f"  推定の道のり: {s.path_m:.2f} m",
        f"  向きの変化の合計: {s.heading_change_deg:+.0f}°（左回りが正）",
        f"  右へ切っていた時間 {s.right_turn_s:.1f} 秒、左へ {s.left_turn_s:.1f} 秒",
    ]
    if s.skipped_takeovers:
        lines.append(
            f"  開始の時刻が分からず飛ばした引き継ぎ: {', '.join(map(str, s.skipped_takeovers))}"
        )
    return "\n".join(lines)


def show(image) -> None:
    """窓を開き、何かキーを押すか窓を閉じるまで待つ"""
    import cv2

    window = "PiCar-X map"  # cv2 の窓の名前に日本語は使えない
    cv2.imshow(window, np.asarray(image)[:, :, ::-1])
    while cv2.waitKey(100) == -1 and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
        pass
    cv2.destroyAllWindows()


def replay_run(
    run_dir: Path,
    drift_dps: float = 0.0,
    corrections: bool = True,
    grid_size: int = 200,
    cell_size: float = 0.05,
) -> Tuple[OccupancyGridMap, ReplaySummary]:
    """走行の記録のフォルダから地図を描き直す（実測の校正を使う）"""
    run_dir = Path(run_dir)
    steps, ttl_ms, skipped = load_steps(run_dir)
    if not corrections:
        steps = [s for s in steps if s.source == "auto"]
    grid_map = OccupancyGridMap(
        grid_width=grid_size,
        grid_height=grid_size,
        cell_size_m=cell_size,
        **odometry_calibration(when=run_dir.name),
    )
    summary = replay(steps, grid_map, ttl_ms, drift_dps, run_dir.name, skipped)
    grid_map.events = load_events(run_dir)
    return grid_map, summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw the map from a run, or view a saved map")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run", help="Pi run folder (data/runs/<run_id>), or data/runs for the latest"
    )
    source.add_argument("--map", help="Saved map (.npz) to view, or its folder for the latest")
    parser.add_argument(
        "--corrections", help="Human corrections folder (default: data/interventions/<run_id>)"
    )
    parser.add_argument("--no_corrections", action="store_true", help="Use only the Pi records")
    parser.add_argument(
        "--drift_dps", type=float, default=0.0, help="Add a left drift (deg/s) while moving"
    )
    parser.add_argument(
        "--grid_size", type=int, default=200, help="Cells per side (200 x 5 cm = 10 m)"
    )
    parser.add_argument("--cell_size", type=float, default=0.05, help="Cell size in meters")
    parser.add_argument("--out", help="Image to write (default: data/maps/replay_<run_id>.png)")
    parser.add_argument("--save_map", action="store_true", help="Also save the map state (.npz)")
    parser.add_argument("--show", action="store_true", help="Open a window (any key closes it)")
    parser.add_argument("--size", type=int, default=640, help="Pixels per side of each map")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    try:
        source_path = pick_map(Path(args.map)) if args.map else pick_run(Path(args.run))
        saved = OccupancyGridMap.load(source_path) if args.map else None
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        print(error, file=sys.stderr)
        return 2

    if saved is not None:
        grid_map = saved
        name = source_path.stem
        title = f"地図 {name}"
        print(
            f"地図 {source_path}: {grid_map.width}x{grid_map.height} セル、"
            f"探索済み {grid_map.get_explored_ratio() * 100:.1f}%"
        )
    else:
        run_dir = source_path
        name = run_dir.name
        corrections = None if args.no_corrections else args.corrections
        steps, ttl_ms, skipped = load_steps(run_dir, Path(corrections) if corrections else None)
        if args.no_corrections:
            steps = [s for s in steps if s.source == "auto"]
        calibration = odometry_calibration(when=name)
        grid_map = OccupancyGridMap(
            grid_width=args.grid_size,
            grid_height=args.grid_size,
            cell_size_m=args.cell_size,
            **calibration,
        )
        print(
            f"校正: 速度 1 あたり {grid_map.speed_scale * 100:.3f} cm/s、"
            f"ホイールベース {grid_map.wheelbase * 100:.1f} cm"
            + ("" if calibration else "（configs/motion.toml になく、既定値）")
        )
        summary = replay(steps, grid_map, ttl_ms, args.drift_dps, name, skipped)
        print(format_summary(summary))
        grid_map.events = load_events(run_dir)
        title = f"走行 {name}"
        if args.drift_dps:
            side = "左" if args.drift_dps > 0 else "右"
            title += f"　舵ずれ補正 {side} {abs(args.drift_dps):g} 度/秒"

    image = picture.poster(grid_map, title, args.size)
    out = Path(args.out) if args.out else DEFAULT_OUT_DIR / f"replay_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"画像: {out}")
    if args.save_map and not args.map:
        print(f"地図の状態: {grid_map.save(out.with_suffix('.npz'))}")
    if args.show:
        show(image)
    return 0


if __name__ == "__main__":
    sys.exit(main())
