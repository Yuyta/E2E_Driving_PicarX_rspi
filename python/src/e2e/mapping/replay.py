"""走行の記録から地図を描き直す。保存した地図を開いて見る（ROADMAP の M4）

車を走らせずに地図を確かめるための道具。Pi の自律走行の記録（`data/runs/<走行ID>/cycles.jsonl`）を
時刻の順に読み、指令した速度と舵角で推測航法をやり直し、前方の距離を地図に書く。人がパッドで
引き継いだ区間は、PC が記録した修正操作（`data/interventions/<走行ID>/labels.jsonl`）で埋める。

時刻のそろえ方: Pi の記録は走行の開始からの秒（`t`）。修正操作は PC の時計なので、Pi の時計が
ずれていてもよいように、引き継ぎごとに Pi が記録した開始の時刻（`interventions.jsonl` の
`elapsed_s`）へ、その引き継ぎの最初のフレームを合わせる。

1つの記録の後は、次の記録までか、指令の期限（TTL）までのどちらか短い間だけ、その速度と舵角で
動いたとみなす。障害物や段差で止まっている周期は動かない。

速度の係数とホイールベースは `configs/motion.toml` の実測を使う（MAP-7）。

限界: 指令を元にした推定で、実際の動きではない。車輪の空転や、舵の中心のずれ（2026-11 の床の走行では
舵 0 で毎秒約 14° 左へ曲がっていた。`--drift_dps 14` で足せる）の分だけ実際の道とずれる。

使い方:
    uv run python -m src.e2e.mapping.replay --run data/runs/20261116_215858
    uv run python -m src.e2e.mapping.replay --run data/runs/20261116_215858 --show --save_map
    uv run python -m src.e2e.mapping.replay --map data/maps/home.npz --show
"""

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from .occupancy_grid import OccupancyGridMap, odometry_calibration
except ImportError:
    from src.e2e.mapping.occupancy_grid import OccupancyGridMap, odometry_calibration

DEFAULT_TTL_MS = 400
DEFAULT_OUT_DIR = Path("data") / "maps"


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


def _number(value) -> Optional[float]:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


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

    # 人の修正操作。引き継ぎごとに、Pi が記録した開始の時刻へそろえる
    skipped: List[int] = []
    corrections_dir = corrections_dir or (run_dir.parent.parent / "interventions" / run_dir.name)
    labels = _read_jsonl(Path(corrections_dir) / "labels.jsonl")
    if labels:
        starts = {
            row.get("takeover_id"): _number(row.get("elapsed_s"))
            for row in _read_jsonl(run_dir / "interventions.jsonl")
            if row.get("kind") == "human" and row.get("takeover_id") is not None
        }
        first_ts: Dict[int, float] = {}
        for row in labels:
            takeover = row.get("takeover_id")
            ts = _number(row.get("timestamp"))
            if takeover is None or ts is None:
                continue
            start = starts.get(takeover)
            if start is None:
                if takeover not in skipped:
                    skipped.append(takeover)
                continue
            first_ts.setdefault(takeover, ts)
            command = row.get("command") or {}
            far = bool(row.get("distance_far"))
            steps.append(
                Step(
                    t=start + (ts - first_ts[takeover]),
                    speed=int(command.get("speed") or 0),
                    steer_deg=float(command.get("steering_deg") or 0),
                    distance_cm=None if far else _number(row.get("distance_cm")),
                    source="human",
                )
            )
    steps.sort(key=lambda s: s.t)
    return steps, ttl_ms, skipped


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
    right = left = path = heading = 0.0
    for i, step in enumerate(steps):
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
        f"  動いた時間: 自律 {s.auto_s:.1f} 秒、人の操作 {s.human_s:.1f} 秒",
        f"  推定の道のり: {s.path_m:.2f} m",
        f"  向きの変化の合計: {s.heading_change_deg:+.0f}°（左回りが正）",
        f"  右へ切っていた時間 {s.right_turn_s:.1f} 秒、左へ {s.left_turn_s:.1f} 秒",
    ]
    if s.skipped_takeovers:
        lines.append(
            f"  開始の時刻が分からず飛ばした引き継ぎ: {', '.join(map(str, s.skipped_takeovers))}"
        )
    return "\n".join(lines)


def render(grid_map: OccupancyGridMap, title: str, scale: int = 3):
    try:
        from .visualizer import MapVisualizer
    except ImportError:
        from src.e2e.mapping.visualizer import MapVisualizer

    visualizer = MapVisualizer(grid_map, display_scale=scale)
    canvas = visualizer.render(status_text=title, status_color=(0, 200, 255))
    return visualizer, canvas


def map_png(grid_map: OccupancyGridMap, scale: int = 3) -> bytes:
    """地図の部分だけを PNG にする（Control Center の画面に出す）"""
    import cv2

    try:
        from .visualizer import MapVisualizer
    except ImportError:
        from src.e2e.mapping.visualizer import MapVisualizer

    ok, encoded = cv2.imencode(".png", MapVisualizer(grid_map, display_scale=scale).render_map())
    if not ok:
        raise RuntimeError("地図を PNG にできませんでした")
    return encoded.tobytes()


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
        **odometry_calibration(),
    )
    summary = replay(steps, grid_map, ttl_ms, drift_dps, run_dir.name, skipped)
    return grid_map, summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw the map from a run, or view a saved map")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="Pi run folder (data/runs/<run_id>)")
    source.add_argument("--map", help="Saved map (.npz) to view")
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
    parser.add_argument("--scale", type=int, default=3, help="Pixels per cell in the image")
    args = parser.parse_args(argv)

    import cv2

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    if args.map:
        grid_map = OccupancyGridMap.load(args.map)
        name = Path(args.map).stem
        title = f"MAP {name}"
        print(
            f"地図 {args.map}: {grid_map.width}x{grid_map.height} セル、"
            f"探索済み {grid_map.get_explored_ratio() * 100:.1f}%"
        )
    else:
        run_dir = Path(args.run)
        name = run_dir.name
        corrections = None if args.no_corrections else args.corrections
        steps, ttl_ms, skipped = load_steps(run_dir, Path(corrections) if corrections else None)
        if args.no_corrections:
            steps = [s for s in steps if s.source == "auto"]
        calibration = odometry_calibration()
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
        title = f"REPLAY {name}"

    visualizer, canvas = render(grid_map, title, args.scale)
    out = Path(args.out) if args.out else DEFAULT_OUT_DIR / f"replay_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print(f"画像: {out}")
    if args.save_map and not args.map:
        print(f"地図の状態: {grid_map.save(out.with_suffix('.npz'))}")
    if args.show:
        visualizer.show(canvas, wait_ms=0)
        visualizer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
