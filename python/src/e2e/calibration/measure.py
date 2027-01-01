"""向きの変化、進んだ長さ、速さを、その機体にある物で測り、2つ以上あれば照合する（ROADMAP の M10）

- 機体の名前では分けない。構成表の部品から測り方を選び、使えない物は理由を残す
- 測り方ごとに、値と「ずれうる幅」を出す。違うセンサーの値が幅を合わせても離れていれば、
  どれも信じず、値を返さない。多数決では決めない（2つが同じ原因でずれることがある）
- 測る物が1つだけなら値は返すが、照合していないと示す
- 同じセンサーから出した2つの値は、照合に数えない

ずれうる幅は、PiCar-X で測った食い違い（E2E_SPECIFICATION の §10.2）と経験から決めた仮の値。
ほかの機体で確かめた物ではない。

使い方（実車は動かない。--power は模擬の機体だけ）:
    uv run python -m src.e2e.calibration.measure                      # 何で測れるか
    uv run python -m src.e2e.calibration.measure --still              # 止まったまま測る
    uv run python -m src.e2e.calibration.measure --id sim-all-sensors --power 40
"""

import argparse
import math
import statistics
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.e2e.calibration.record import AFTER, BEFORE, MOVING, SETTLING, Trace, finite, record
from src.e2e.motion.estimator import WORK_WIDTH, estimate_flow
from src.e2e.registry import machines
from src.e2e.registry.connect import connect, load_machine
from src.e2e.registry.machine import Machine, MachineError
from src.robot.port import RobotError, View

HEADING, TRAVEL, SPEED = "heading", "travel", "speed"
TITLES = {HEADING: "向きの変化", TRAVEL: "進んだ長さ", SPEED: "速さ"}
UNITS = {HEADING: "°", TRAVEL: "cm", SPEED: "cm/s"}

MIN_SAMPLES = 5
MAX_GAP_S = 0.3  # 値がこれより長く途切れたら、間の動きが分からない
STILL_DPS = 2.0  # 止まっている間の、向きの変わる速さの揺れ
STILL_CM = 2.0  # 止まっている間の、距離や車輪の動き
STILL_IMAGE_DEG = 15.0  # 前後の画像で比べられる向きの変化
FLOW_DEG = 45.0  # 走行中の画像を足して求められる向きの変化
MIN_IMAGE_SHARE = 0.6  # 画像で判断できた割合。これより低い回の値は使わない
MAX_RANGE_CM = 150.0  # 超音波の距離を信用する上限（motion.estimator と同じ）
ECHO_GAP_S = 0.6  # 超音波が別の所からの反射を読む間。これより長ければ使わない
MIN_ECHO_SHARE = 0.6  # 同じ面を読めた割合
MAX_STEP_CM = 15.0  # 1回の読み取りでこれより飛んだら、別の物を捉えた
MAX_TILT_DEG = 15.0  # これより向きが変わると、同じ面への距離ではない
UNSTEADY_CM_S = 1.0  # これより小さい違いは、止まっている時の揺れとみる
UNSTEADY = 0.15  # 前半と後半の速さの違い。これより大きければ、まだ加減速の途中


class Unusable(Exception):
    """この回は、この測り方では測れない（理由は文）"""


@dataclass(frozen=True)
class Reading:
    method: str
    source: str  # 値の元のセンサー。同じ元どうしは照合に数えない
    value: Optional[float] = None
    error: float = 0.0  # ずれうる幅（±）
    why_not: str = ""


CHECKED, SINGLE, CONFLICT, NONE = "checked", "single", "conflict", "none"


@dataclass(frozen=True)
class Result:
    quantity: str
    trust: str
    value: Optional[float]  # CONFLICT と NONE では None
    error: float
    method: str
    readings: Tuple[Reading, ...]
    note: str = ""


Context = Tuple[Machine, Trace, Optional[float]]  # 最後は、分かっていれば向きの変化


@dataclass(frozen=True)
class Method:
    name: str
    title: str
    source: str
    missing: Callable[[Machine], str]  # 構成表で足りない物。空なら使える
    read: Callable[[Context], Tuple[float, float]]


# ------------------------------------------------------------ 共通の部品


def _still_spread(views: Sequence[View], pick, limit: float, what: str) -> List[float]:
    values = [pick(view) for view in views if finite(pick(view))]
    if len(values) < MIN_SAMPLES:
        raise Unusable(f"止まっている間の{what}を読めない")
    # 両端だけの外れに引きずられないよう、前半と後半の中央値で見る
    half = len(values) // 2
    drift = abs(statistics.median(values[half:]) - statistics.median(values[:half]))
    if drift > limit:
        raise Unusable(f"止まって測るはずの間に{what}が動いている")
    return values


def _slope(points: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """時刻と値から、傾きとその誤差（標準偏差の2倍）"""
    t = np.array([p[0] for p in points]) - points[0][0]
    y = np.array([p[1] for p in points])
    slope, start = np.polyfit(t, y, 1)
    left = y - (slope * t + start)
    spread = math.sqrt(float(left @ left) / max(1, len(t) - 2))
    return float(slope), 2 * spread / math.sqrt(float(((t - t.mean()) ** 2).sum()))


def _steady_speed(points: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """動き出しを除いた後ろ半分の速さ"""
    if not points:
        raise Unusable("動いている間の値がない")
    middle = (points[0][0] + points[-1][0]) / 2
    late = [p for p in points if p[0] >= middle]
    if len(late) < 2 * MIN_SAMPLES:
        raise Unusable("一定の速さで動いた時間が短い")
    speed, error = _slope(late)
    half = len(late) // 2
    first, first_error = _slope(late[:half])
    last, last_error = _slope(late[half:])
    if abs(last - first) > UNSTEADY_CM_S + UNSTEADY * abs(speed) + first_error + last_error:
        raise Unusable("まだ加減速の途中で、速さが決まらない")
    return speed, error


# ------------------------------------------------------------ ジャイロ


def _gyro_heading(context: Context) -> Tuple[float, float]:
    trace = context[1]
    still = _still_spread(
        trace.of(BEFORE), lambda v: v.turn_rate_dps, STILL_DPS, "向きの変わる速さ"
    )
    spread = statistics.pstdev(still)
    if spread > STILL_DPS:
        raise Unusable("止まっている間の値の揺れが大きい")
    bias = statistics.fmean(still)
    points = [
        (v.at, v.turn_rate_dps)
        for v in trace.of(MOVING, SETTLING, AFTER)
        if finite(v.turn_rate_dps)
    ]
    if len(points) < MIN_SAMPLES:
        raise Unusable("動いている間の値がない")
    _no_gap([at for at, _ in points], trace.of(MOVING, SETTLING, AFTER))
    if len({rate for _, rate in points}) == 1 and any(v.moving for v in trace.of(MOVING)):
        raise Unusable("動かしても値が1つも変わらない（固まっている疑い）")
    turned = sum(((a + b) / 2 - bias) * (t1 - t0) for (t0, a), (t1, b) in zip(points, points[1:]))
    _stopped(points[-MIN_SAMPLES:], bias)
    seconds = points[-1][0] - points[0][0]
    drift = 2 * spread / math.sqrt(len(still)) * seconds
    return turned, 1.0 + drift + 0.03 * abs(turned)


def _no_gap(times: Sequence[float], views: Sequence[View], most: float = MAX_GAP_S) -> None:
    edges = [views[0].at, *times, views[-1].at]
    if max(b - a for a, b in zip(edges, edges[1:])) > most:
        raise Unusable("値が途中で途切れた")


def _stopped(last: Sequence[Tuple[float, float]], bias: float) -> None:
    if abs(statistics.median(rate for _, rate in last) - bias) > STILL_DPS:
        raise Unusable("測り終わりにまだ回っている")


# ------------------------------------------------------------ 車輪の回転


def _wheels(trace: Trace) -> Tuple[float, float]:
    """止まっている時どうしの差。左右が進んだ長さ（cm）"""
    sides = []
    for side in (0, 1):

        def pick(view, side=side):
            return None if view.wheel_cm is None else view.wheel_cm[side]

        before, after = (
            _still_spread(trace.of(phase), pick, STILL_CM, "車輪") for phase in (BEFORE, AFTER)
        )
        sides.append(statistics.median(after) - statistics.median(before))
    return sides[0], sides[1]


def _wheel_heading(context: Context) -> Tuple[float, float]:
    machine, trace, _ = context
    left, right = _wheels(trace)
    turned = math.degrees((left - right) / machine.track_cm)
    return turned, 2.0 + 0.1 * abs(turned)


def _wheel_travel(context: Context) -> Tuple[float, float]:
    travel = sum(_wheels(context[1])) / 2
    return travel, 1.0 + 0.05 * abs(travel)


def _wheel_speed(context: Context) -> Tuple[float, float]:
    points = [(v.at, sum(v.wheel_cm) / 2) for v in context[1].of(MOVING) if v.wheel_cm is not None]
    speed, error = _steady_speed(points)
    return speed, error + 0.5 + 0.05 * abs(speed)


# ------------------------------------------------------------ 超音波


def _distances(context: Context, facing: str, phases: Sequence[str]) -> List[Tuple[float, float]]:
    """壁までの距離。別の物を捉えたり、向きが変わりすぎたりした回は使わない"""
    _, trace, turned = context
    if turned is None:
        raise Unusable("向きの変化が分からず、まっすぐ進んだと確かめられない")
    if abs(turned) > MAX_TILT_DEG:
        raise Unusable(f"向きが {MAX_TILT_DEG:g}° より変わり、同じ面への距離ではない")
    views = trace.of(*phases)
    points = [
        (v.at, v.distance_cm[facing])
        for v in views
        if finite(v.distance_cm.get(facing)) and v.distance_cm[facing] <= MAX_RANGE_CM
    ]
    if len(points) < MIN_SAMPLES:
        raise Unusable(f"{MAX_RANGE_CM:g}cm 以内に測れる面がない")
    # 少しの間だけ別の値へ飛んで戻る物を除く。前後 0.5 秒の中央値から離れた値は使わない
    around = [
        statistics.median(gap for when, gap in points if abs(when - at) <= 0.5) for at, _ in points
    ]
    kept = [p for p, middle in zip(points, around) if abs(p[1] - middle) <= MAX_STEP_CM]
    if len(kept) < MIN_ECHO_SHARE * len(points):
        raise Unusable("距離が2つの値の間で飛び、どちらか決められない")
    points = kept
    if tuple(phases) == (MOVING,):  # 速さは途中の値から出すので、長い途切れがあれば使わない
        _no_gap([at for at, _ in points], views, ECHO_GAP_S)
    # 1回だけの外れは中央値で落とし、飛んだまま戻らない物を見つける
    gaps = [gap for _, gap in points]
    smooth = [statistics.median(gaps[max(0, i - 1) : i + 2]) for i in range(len(gaps))]
    if max(abs(b - a) for a, b in zip(smooth, smooth[1:])) > MAX_STEP_CM:
        raise Unusable("距離が急に飛んだ（途中で別の物を捉えた疑い）")
    return [(at, gap) for (at, _), gap in zip(points, smooth)]


def _tilt_error(context: Context, gap: float) -> float:
    """向きが変わった分だけ、面への距離が長く読める"""
    return gap * (1 / math.cos(math.radians(context[2])) - 1)


def _range_travel(facing: str) -> Callable[[Context], Tuple[float, float]]:
    def read(context: Context) -> Tuple[float, float]:
        _distances(context, facing, (BEFORE, MOVING, SETTLING, AFTER))

        def settled(phase: str) -> float:
            """止まっている間の距離。少しの間だけ別の値へ飛んだ分は除く"""
            views = context[1].of(phase)
            known = [v.distance_cm[facing] for v in views if finite(v.distance_cm.get(facing))]
            if len(known) < MIN_SAMPLES:
                raise Unusable("止まっている間の距離を読めない")
            middle = statistics.median(known)
            same = [v for v in known if abs(v - middle) <= MAX_STEP_CM]
            if len(same) < MIN_ECHO_SHARE * len(known):
                raise Unusable("止まっている間の距離が定まらない")
            half = len(same) // 2
            if abs(statistics.median(same[half:]) - statistics.median(same[:half])) > STILL_CM:
                raise Unusable("止まって測るはずの間に距離が動いている")
            return statistics.median(same)

        before, after = (settled(p) for p in (BEFORE, AFTER))
        travel = before - after if facing == "front" else after - before
        return travel, 2.0 + 0.05 * abs(travel) + _tilt_error(context, after)

    return read


def _range_speed(facing: str) -> Callable[[Context], Tuple[float, float]]:
    def read(context: Context) -> Tuple[float, float]:
        points = _distances(context, facing, (MOVING,))
        slope, error = _steady_speed(points)
        speed = -slope if facing == "front" else slope
        error += _tilt_error(context, points[-1][1]) / ((points[-1][0] - points[0][0]) / 2)
        return speed, error + 1.0 + 0.05 * abs(speed)

    return read


# ------------------------------------------------------------ カメラ


def _image_turn(machine: Machine, old, new) -> Optional[float]:
    flow = estimate_flow(old, new)
    if not flow.valid or flow.inlier_ratio < MIN_IMAGE_SHARE:
        return None
    # 中心の横のずれを角度へ。右へ向くと景色は左へ動く
    focal = WORK_WIDTH / 2 / math.tan(math.radians(machine.hfov_deg / 2))
    return -math.degrees(math.atan(flow.shift_x_px / focal))


def _photo_heading(context: Context) -> Tuple[float, float]:
    """止まった画像を、動く前と後で比べる"""
    machine, trace, _ = context
    before, after = (trace.frames_of(phase) for phase in (BEFORE, AFTER))
    if not before or not after:
        raise Unusable("止まっている時の画像がない")
    turned = _image_turn(machine, before[-1][1], after[-1][1])
    if turned is None:
        raise Unusable("前後の画像で、同じ所を見つけられない")
    if abs(turned) > STILL_IMAGE_DEG:
        raise Unusable(f"{STILL_IMAGE_DEG:g}° より回り、前後の画像では比べられない")
    return turned, 2.0 + 0.15 * abs(turned)


def _flow_heading(context: Context) -> Tuple[float, float]:
    """走行中の連続した画像のずれを足す"""
    machine, trace, _ = context
    frames = trace.frames_of(BEFORE, MOVING, SETTLING, AFTER)
    if len(frames) < 2 * MIN_SAMPLES:
        raise Unusable("走行中の画像がない")
    if max(b[0] - a[0] for a, b in zip(frames, frames[1:])) > MAX_GAP_S:
        raise Unusable("画像が途中で途切れた")
    turns = [_image_turn(machine, a[1], b[1]) for a, b in zip(frames, frames[1:])]
    seen = [turn for turn in turns if turn is not None]
    share = len(seen) / len(turns)
    if share < MIN_IMAGE_SHARE:
        raise Unusable(f"画像で判断できたのは {share:.0%} だけ")
    # 判断できなかった間も、同じ割合で回ったとみなす
    turned = sum(seen) / share
    if abs(turned) > FLOW_DEG:
        raise Unusable(f"{FLOW_DEG:g}° より回り、画像の流れでは足しきれない")
    return turned, 9.0 + 0.2 * abs(turned)


# ------------------------------------------------------------ 選ぶ


def _lacks(*parts: Tuple[str, Callable[[Machine], object]]) -> Callable[[Machine], str]:
    return lambda machine: "、".join(name for name, has in parts if not has(machine))


_GYRO = _lacks(("ジャイロ", lambda m: m.sensor("gyro")))
_WHEELS = _lacks(("車輪の回転の計測", lambda m: m.sensor("wheels")))
_TRACK = _lacks(
    ("車輪の回転の計測", lambda m: m.sensor("wheels")),
    ("左右の車輪の間隔の値", lambda m: m.track_cm),
)
_FRONT = _lacks(("前向きの距離センサー", lambda m: m.sensor("distance", "front")))
_REAR = _lacks(("後ろ向きの距離センサー", lambda m: m.sensor("distance", "rear")))
_CAMERA = _lacks(
    ("前向きのカメラ", lambda m: m.camera_facing == "front"),
    ("カメラの水平画角の値", lambda m: m.hfov_deg),
)

# 同じセンサーの測り方は、先に書いた方が測れればそれだけを使う
METHODS: Dict[str, Tuple[Method, ...]] = {
    HEADING: (
        Method("gyro", "ジャイロ", "gyro", _GYRO, _gyro_heading),
        Method("wheels", "左右の車輪の回転の差", "wheels", _TRACK, _wheel_heading),
        Method("photo", "止まった画像を前後で比べる", "camera", _CAMERA, _photo_heading),
        Method("flow", "走行中の画像の流れ", "camera", _CAMERA, _flow_heading),
    ),
    TRAVEL: (
        Method("wheels", "車輪の回転", "wheels", _WHEELS, _wheel_travel),
        Method("front", "前の距離の変化", "front", _FRONT, _range_travel("front")),
        Method("rear", "後ろの距離の変化", "rear", _REAR, _range_travel("rear")),
    ),
    SPEED: (
        Method("wheels", "車輪の回転", "wheels", _WHEELS, _wheel_speed),
        Method("front", "前の距離の変化", "front", _FRONT, _range_speed("front")),
        Method("rear", "後ろの距離の変化", "rear", _REAR, _range_speed("rear")),
    ),
}


def options(machine: Machine, quantity: str) -> List[Tuple[Method, str]]:
    """その機体での測り方と、足りない物（空なら使える）"""
    return [(method, method.missing(machine)) for method in METHODS[quantity]]


def readable(machine: Machine) -> Callable[[View], bool]:
    """測る前に、登録した部品が読めるようになったか"""

    def ready(view: View) -> bool:
        facings = [s.facing for s in machine.sensors if s.kind == "distance"]
        return (
            all(view.distance_cm.get(facing) is not None for facing in facings)
            and (view.turn_rate_dps is not None or not machine.sensor("gyro"))
            and (view.wheel_cm is not None or not machine.sensor("wheels"))
        )

    return ready


def reconcile(quantity: str, readings: Sequence[Reading]) -> Result:
    """違うセンサーの値を照合する。1組でも食い違えば、値を返さない"""
    good: List[Reading] = []
    for reading in readings:
        if reading.value is not None and reading.source not in {r.source for r in good}:
            good.append(reading)
    every = tuple(readings)
    if not good:
        return Result(quantity, NONE, None, 0.0, "", every, "測れる物がない")
    best = min(good, key=lambda r: r.error)
    if len(good) == 1:
        note = "ほかに測る物がなく、照合していない"
        return Result(quantity, SINGLE, best.value, best.error, best.method, every, note)
    apart = [
        (a, b)
        for i, a in enumerate(good)
        for b in good[i + 1 :]
        if abs(a.value - b.value) > a.error + b.error
    ]
    if apart:
        names = "、".join(f"{a.method} と {b.method}" for a, b in apart)
        note = f"{names} が食い違う。どれも使わない"
        # 食い違いの全部に同じ1つが入り、残りが2つ以上で合っていれば、疑う手掛かりになる
        odd = set.intersection(*({a.method, b.method} for a, b in apart))
        if len(odd) == 1 and len(good) >= 3:
            note += f"（{odd.pop()} だけが外れているので、先に調べる）"
        return Result(quantity, CONFLICT, None, 0.0, "", every, note)
    note = f"{len(good)} つの測り方が合った"
    return Result(quantity, CHECKED, best.value, best.error, best.method, every, note)


def measure(machine: Machine, trace: Trace) -> Dict[str, Result]:
    """1回分の記録から、測れる物を全部測って照合する。向きを先に決め、距離の確かめに使う"""
    results: Dict[str, Result] = {}
    turned: Optional[float] = None
    for quantity in (HEADING, TRAVEL, SPEED):
        readings = []
        for method, missing in options(machine, quantity):
            if missing:
                why = f"足りない物: {missing}"
                readings.append(Reading(method.name, method.source, why_not=why))
                continue
            try:
                value, error = method.read((machine, trace, turned))
                readings.append(Reading(method.name, method.source, value, error))
            except Unusable as exc:
                readings.append(Reading(method.name, method.source, why_not=str(exc)))
        results[quantity] = reconcile(quantity, readings)
        if quantity == HEADING:
            turned = results[HEADING].value
    return results


# ------------------------------------------------------------ 表示


def describe_options(machine: Machine) -> str:
    lines = [f"{machine.name}（{machine.id}）で測れる物"]
    for quantity in METHODS:
        found = options(machine, quantity)
        sources = {method.source for method, missing in found if not missing}
        state = (
            ("測れない", "測れるが、照合できない")[len(sources)]
            if len(sources) < 2
            else "照合できる"
        )
        lines.append(f"{TITLES[quantity]}: {state}")
        for method, missing in found:
            lines.append(f"  {'×' if missing else '○'} {method.title}" + _because(missing))
    return "\n".join(lines)


def _because(missing: str) -> str:
    return f"（足りない物: {missing}）" if missing else ""


def describe_results(results: Dict[str, Result]) -> str:
    lines = []
    for quantity, result in results.items():
        unit = UNITS[quantity]
        value = (
            "使える値なし"
            if result.value is None
            else f"{result.value:+.1f}{unit}（±{result.error:.1f}、{result.method}）"
        )
        lines.append(f"{TITLES[quantity]}: {value} {result.note}")
        for reading in result.readings:
            text = (
                reading.why_not
                if reading.value is None
                else f"{reading.value:+.1f}{unit} ±{reading.error:.1f}"
            )
            lines.append(f"  {reading.method}: {text}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Choose how to measure, and cross-check (M10)")
    parser.add_argument("--id", help="Machine (default: the one in the settings)")
    parser.add_argument("--still", action="store_true", help="Measure without moving")
    parser.add_argument("--power", type=float, help="Drive power, simulated machines only")
    parser.add_argument("--turn", type=float, default=0.0, help="-1 to 1, right is positive")
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args(argv)
    try:
        machine = load_machine(args.id or machines.current())
        print(describe_options(machine))
        if args.power is None and not args.still:
            return 0
        if args.power is not None and machine.adapter != "sim":
            raise ValueError("この道具で走らせられるのは、模擬の機体だけです")
        robot = connect(machine)
        command = None if args.power is None else lambda _t: (args.power, args.turn)
        camera = machine.camera_facing is not None
        trace = record(robot, args.seconds, command, camera=camera, ready=readable(machine))
        if trace.refused:
            print(f"\n機体が走行を断った: {trace.refused}")
        print("\n" + describe_results(measure(machine, trace)))
    except (MachineError, RobotError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
