"""機体を動かす前、動いている間、止まった後の値を、窓口から集める（ROADMAP の M10）

機体の名前も、どのセンサーがあるかも知らない。読めた物だけを残す。
"""

import math
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

from src.e2e.motion.estimator import to_work_gray
from src.robot.port import Robot, View

BEFORE, MOVING, SETTLING, AFTER = "before", "moving", "settling", "after"
WARM_UP_S = 6.0  # 起動直後のセンサーの準備を待つ長さ。PiCar-X のジャイロは、止まって 2.5 秒かかる
TTL_MS = 400  # この間に次の指令が届かなければ、機体が自分で止まる

Command = Callable[[float], Tuple[float, float]]  # 動き始めてからの秒 → power, turn


@dataclass
class Trace:
    """1回分の記録。phase は BEFORE → MOVING → SETTLING → AFTER の順"""

    views: List[Tuple[str, View]] = field(default_factory=list)
    frames: List[Tuple[str, float, Any]] = field(default_factory=list)
    refused: Optional[str] = None  # 機体が走行を断った理由
    ended: Optional[str] = None  # `each` が途中で終わらせた理由

    def of(self, *phases: str) -> List[View]:
        return [view for phase, view in self.views if phase in phases]

    def frames_of(self, *phases: str) -> List[Tuple[float, Any]]:
        return [(at, gray) for phase, at, gray in self.frames if phase in phases]


def record(
    robot: Robot,
    seconds: float,
    command: Optional[Command] = None,
    camera: bool = False,
    still_s: float = 1.0,
    settle_s: float = 2.0,
    period_s: float = 0.05,
    ready: Callable[[View], bool] = lambda _view: True,
    each: Callable[[str, View], Optional[str]] = lambda _phase, _view: None,
) -> Trace:
    """止まって測る → `command` で動かす → 止めて待つ → 止まって測る。

    command がなければ動かさずに同じ時間だけ測る。重い機体は惰性で長く動くので `settle_s` を延ばす。
    `each` は読むたびに呼ばれ、動いている間に理由を返すと、そこで止める。
    `ready` になるまで少し待つ。ならなければ、読めない物があるまま測る。
    何が起きても、動かした後は止める指令を送る。
    """
    trace = Trace()

    def sample(phase: str) -> Optional[str]:
        nonlocal camera
        view = robot.view()
        trace.views.append((phase, view))
        reason = each(phase, view)
        if camera:
            at, frame = robot.now(), robot.frame()
            if frame is not None:
                trace.frames.append((phase, at, to_work_gray(frame)))
            elif phase == MOVING:
                camera = False  # 届かない画像を待つ間に、走行の指令が切れるのを防ぐ
        return reason

    def watch(phase: str, duration: float) -> None:
        start = robot.now()
        while robot.now() - start < duration:
            sample(phase)
            robot.sleep(period_s)

    start = robot.now()
    while robot.now() - start < WARM_UP_S:
        if (not camera or robot.frame() is not None) and ready(robot.view()):
            break
        robot.sleep(period_s)
    watch(BEFORE, still_s)
    try:
        start = robot.now()
        while (elapsed := robot.now() - start) < seconds:
            if command is not None:
                power, turn = command(elapsed)
                if not robot.drive(power, turn, TTL_MS):
                    view = robot.view()
                    way = "backward" if power < 0 else "forward"
                    trace.refused = view.blocked.get(way, "unknown")
                    break
            trace.ended = sample(MOVING)
            if trace.ended:
                break
            robot.sleep(period_s)
    finally:
        if command is not None:
            robot.stop()
    watch(SETTLING, settle_s)
    watch(AFTER, still_s)
    return trace


def finite(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value)
