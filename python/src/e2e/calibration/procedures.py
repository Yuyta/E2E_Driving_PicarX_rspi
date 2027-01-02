"""校正の手順書と、それを自分で進める仕組み（ROADMAP の M10 の4番）

手順は、必要な部品、先に済ませること、合格の条件を持つ。機体に合う物だけを行い、できない物は理由を残す。
進め方はどれも同じ: 周りを確かめる → 測る → 原因を見分ける → 値を試す → 保存して測り直す
→ 良くなった時だけ残し、そうでなければ戻す。

- 値の調整で隠してはいけない物（毎回違う、補正が大きすぎる、補正が効かない）は、直さずに人へ知らせる
- 前へ走った道だけを戻る。距離が急に縮んだ、段差、大きく曲がった、戻りきれない時は、そこで終える
- 安全停止は機体が行う。ここでの確かめは、その手前で止めるための物

考え方の元は docs/ja/CALIBRATION_GUIDE.md（PiCar-X 1台の経験）。
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.e2e.calibration.measure import (
    HEADING,
    MAX_RANGE_CM,
    SPEED,
    TRAVEL,
    Result,
    measure,
    options,
    readable,
)
from src.e2e.calibration.record import BEFORE, MOVING, SETTLING, TTL_MS, finite, record
from src.e2e.calibration.trim import Trim
from src.e2e.registry.machine import Machine
from src.robot.port import Robot, View

RUN_CM = 60.0  # 直進1回の長さ
MIN_RUN_CM = 30.0  # これより短いと、曲がりを測れない
STRAIGHT_DEG = 3.0  # RUN_CM 走った時に許す向きの変化
FIRST_RUNS, FINAL_RUNS = 3, 10
MAX_TRIM = 0.25  # 補正の上限。これより要る時は、機械を疑う
FAR_ENOUGH = "予定の長さ"
# 走っている間に止めて、校正も終える理由と、その症状
ENDED = {"段差": "refused", "急に近づいた": "front_jumps", "進まない": "no_start"}
LONGEST_CM = RUN_CM * 1.15  # 時間の見積もりが外れても、これより長くは走らない
MARGIN_CM = 25.0  # 前に残す余裕（機体が自分で止まる距離に足す）
TURN_LIMIT_DEG = 25.0  # 1回でこれより曲がったら止める
PULSE_TURN_DEG = 12.0  # 動く出力を探す短い走行で、これより曲がったら片側しか押していない
PIVOT_STEPS = 3  # 片側だけ動く出力から、あと何段上げてみるか
HOME_CM, HOME_DEG = 20.0, 10.0  # 戻った時に許すずれ
SIDE_CM = 25.0  # 始めの線から横へずれてよい長さ（計算での見積もり）
JUMP_CM = 25.0  # 前の距離が急にこれだけ縮んだまま JUMP_S 続いたら、何かが入ってきた
JUMP_S = 0.5  # 超音波は、何もなくても 0.3 秒ほど短い値へ飛ぶことがある
SAME_CM = 10.0  # 止まっている時に、同じ面とみる距離の違い
STUCK_S = 1.5
MAX_UNREAD = 3  # 1回の校正で、向きを測れずに走り直してよい回数
MAX_RUNS = 45

BETTER = 0.7  # 曲がりの大きさがこの割合より小さくなったら、良くなったとみる

DONE, IMPROVED, KEPT, STOPPED = "done", "improved", "kept", "stopped"


class Stop(Exception):
    """続けない理由と、人にしてほしいこと"""

    def __init__(self, why: str, ask: str = "", symptom: str = ""):
        super().__init__(why)
        self.ask = ask
        self.symptom = symptom  # configs/causes.toml の症状。置き方だけの問題なら空


@dataclass
class Outcome:
    procedure: str
    # done: 合格 / improved: 合格していないが、良くなったので新しい値を残した
    # kept: 前の値のまま / stopped: 途中で止めた
    status: str
    why: str
    ask: str = ""
    numbers: Dict[str, Any] = field(default_factory=dict)
    symptom: str = ""  # 原因を選ぶ元（causes.py）


class Compass:
    """走りながらの向きの見積もり。ジャイロか、左右の車輪の回転から出す

    1回分の正しい値は後から `measure` で出す。こちらは、曲がりすぎで止めるのと、戻る時の舵に使う。
    """

    def __init__(self, machine: Machine):
        self.deg = 0.0
        self.side_cm = 0.0
        self.speed = 0.0  # 横のずれの見積もりに使う速さ（前が正）
        self._gyro = machine.sensor("gyro") is not None
        self._track = machine.track_cm
        self._still: List[float] = []
        self._bias = 0.0
        self._last: Optional[View] = None

    def begin(self) -> None:
        self._still, self._last = [], None

    def update(self, phase: str, view: View) -> None:
        if self._gyro and view.turn_rate_dps is None:
            return  # 次に読めた時に、途切れた間の分もまとめて足す
        last, self._last = self._last, view
        if self._gyro:
            if phase == BEFORE:
                self._still.append(view.turn_rate_dps)
                self._bias = statistics.fmean(self._still)
            elif last is not None:
                self.deg += (view.turn_rate_dps - self._bias) * (view.at - last.at)
        elif view.wheel_cm is not None and last is not None and last.wheel_cm is not None:
            left, right = (now - old for now, old in zip(view.wheel_cm, last.wheel_cm))
            self.deg += math.degrees((left - right) / self._track)
        if last is not None and phase == MOVING:
            self.side_cm += math.sin(math.radians(self.deg)) * self.speed * (view.at - last.at)


@dataclass(frozen=True)
class Run:
    bend: float  # 予定の時間だけ走った時の向きの変化
    error: float
    travel: Optional[float]
    results: Dict[str, Result]


class Session:
    """1回の校正。動かすのはこの中の `forward` と `_go_home` だけ"""

    def __init__(
        self,
        machine: Machine,
        robot: Robot,
        trim: Trim,
        say: Callable[[str], None] = print,
        camera: bool = True,
    ):
        self.machine, self.robot, self.trim, self.say = machine, robot, trim, say
        self.camera = camera and machine.camera_facing == "front"
        self.compass = Compass(machine)
        self.power = float(machine.cruise_speed)
        self.seconds = 1.5
        self.speed: Optional[float] = None
        self.coast = 0.0
        self.unread = 0
        self.home: Optional[float] = None
        self.log: List[Dict[str, Any]] = []
        front = machine.sensor("distance", "front")
        self.stop_cm = front.stop_cm if front else 0.0
        # 重い機体は惰性で長く動く。最初は長く待ち、止まるまでの時間が分かれば詰める
        self.settle_s = 4.0

    # -------------------------------------------------------- 周りを見る

    def gap(self) -> float:
        """前の距離（cm）。遠ければ inf。読めないか定まらない時は、測り直してから止める"""
        known: List[float] = []
        for _ in range(3):
            known = []
            for _ in range(20):
                value = self.robot.view().distance_cm.get("front")
                if value is not None:
                    known.append(value)
                self.robot.sleep(0.05)
            if len(known) < 12:
                continue
            middle = statistics.median(known)
            if math.isinf(middle):
                return middle
            if sum(abs(value - middle) <= SAME_CM for value in known) >= 0.7 * len(known):
                return middle
        if len(known) < 12:
            raise Stop(
                "前の距離を読めない", "前に平らな物がある場所へ置き直してください", "front_missing"
            )
        raise Stop(
            f"前の距離が定まらない（{min(known):.0f}〜{max(known):.0f}cm の間で飛ぶ）",
            "正面の面へまっすぐ向け、近くの物をどけるか、場所を変えてください",
            "front_jumps",
        )

    def room(self) -> float:
        """前へ走ってよい長さ"""
        return self.gap() - self.stop_cm - MARGIN_CM

    # -------------------------------------------------------- 走る

    def forward(self, turn: float = 0.0, label: str = "", expect_motion: bool = True) -> Run:
        """まっすぐ前へ走って測り、走った道を戻る"""
        if len(self.log) >= MAX_RUNS:
            raise Stop(f"{MAX_RUNS} 回走っても決まらない", "電池と床を確かめてください")
        limit = TURN_LIMIT_DEG if expect_motion else PULSE_TURN_DEG
        gap = self.gap()
        if gap > MAX_RANGE_CM and _any_method(self.machine, TRAVEL, ("wheels",)):
            # 前の面だけが頼りの機体。遠いのは、半開きのドアや布が映っていないだけのこともある
            raise Stop(
                f"前の {MAX_RANGE_CM:.0f}cm 以内に面が見えないので、走らせない",
                "平らな面へまっすぐ向け、ドアのすき間や布が正面にないようにしてください",
                "front_missing",
            )
        if self.home is None:
            self.home = gap
        needed = (self.speed or 0.0) * self.seconds + self.coast
        if gap - self.stop_cm - MARGIN_CM + 10 < max(needed, MIN_RUN_CM):
            raise Stop(
                f"前が {gap:.0f}cm しか空いていない",
                f"前を {self.stop_cm + MARGIN_CM + RUN_CM + 10:.0f}cm より広く空けてください",
            )
        begin = self.compass.deg
        started: List[float] = []
        gaps: List[float] = []
        times: List[float] = []
        self.compass.begin()
        self.compass.speed = self.speed or 0.0

        def each(phase: str, view: View) -> Optional[str]:
            self.compass.update(phase, view)
            if phase != MOVING:
                return None
            started.append(view.at)
            if view.cliff:
                return "段差"
            now = view.distance_cm.get("front")
            if finite(now):
                gaps.append(now)
                times.append(view.at)
                late = [g for g, at in zip(gaps, times) if at > view.at - JUMP_S]
                early = gaps[: len(gaps) - len(late)][-8:]
                if early and max(early) - max(late) > JUMP_CM:
                    return "急に近づいた"
                near = _latest(gaps)
                if now < self.stop_cm + 10 or near - self.coast < self.stop_cm + MARGIN_CM - 10:
                    return "近い"
                if gap - near + self.coast > LONGEST_CM:
                    return FAR_ENOUGH
            if abs(self.compass.deg - begin) > limit:
                return "曲がりすぎ"
            # 距離でも向きでも動きが見えなければ、何かに当たって押している疑い
            still = abs(self.compass.deg - begin) < 2 and len(gaps) > 5
            still = (
                still
                and max(gaps[:6]) - max(gaps[-6:]) < 3
                and math.isfinite(gap)
                and gap <= MAX_RANGE_CM
            )
            if expect_motion and still and view.at - started[0] > STUCK_S:
                return "進まない"
            return None

        trace = record(
            self.robot,
            self.seconds,
            lambda _t: (self.power, turn),
            camera=self.camera,
            settle_s=self.settle_s,
            ready=readable(self.machine),
            each=each,
        )
        results = measure(self.machine, trace)
        heading, travel = results[HEADING], results[TRAVEL]
        ran = started[-1] - started[0] if len(started) > 1 else 0.0
        self.log.append(
            {
                "label": label,
                "power": self.power,
                "turn": round(turn, 4),
                "seconds": round(ran, 2),
                "ended": trace.ended or trace.refused,
                "battery_v": trace.views[-1][1].battery_v,
                "gap_cm": None if math.isinf(gap) else round(gap, 1),
                "gaps": [round(value, 1) for value in gaps],
                **{
                    name: {
                        "trust": r.trust,
                        "value": None if r.value is None else round(r.value, 2),
                        "error": round(r.error, 2),
                        "methods": {
                            x.method: round(x.value, 2) for x in r.readings if x.value is not None
                        },
                        "why_not": {x.method: x.why_not for x in r.readings if x.why_not},
                    }
                    for name, r in results.items()
                },
            }
        )
        if trace.refused:
            raise Stop(
                f"機体が走行を断った（{trace.refused}）", "前と床を確かめてください", "refused"
            )
        if trace.ended in ENDED:
            why = f"走っている間に止めた（{trace.ended}）"
            raise Stop(why, "周りと機体を見てください", ENDED[trace.ended])
        after = self.gap()
        # 止める指令の後に進んだ分。戻る時は、その分だけ早く止める
        if gaps and math.isfinite(after):
            self.coast = max(0.0, min(40.0, _latest(gaps) - after))
            if expect_motion:
                self.settle_s = min(4.0, 1.5 + self.coast / 8)
        self._go_home(ran, self._moved(travel, gap, after))
        if heading.value is None:
            why = (
                "、".join(f"{x.method}: {x.why_not}" for x in heading.readings if x.why_not)
                or heading.note
            )
            self.unread += 1
            if self.unread > MAX_UNREAD:
                raise Stop(
                    f"向きを測れない（{why}）",
                    "電波の届き方と、センサーの配線を見てください",
                    "heading_missing",
                )
            self.say(f"  {len(self.log):2d}. {label} 向きを測れず、走り直す（{why}）")
            return self.forward(turn, label, expect_motion)
        # 途中で止めた回は、予定の時間まで同じ割合で曲がったとみる
        share = self.seconds / ran if trace.ended not in (None, FAR_ENOUGH) and ran > 0.3 else 1.0
        run = Run(heading.value * share, heading.error * share, travel.value, results)
        self.say(
            f"  {len(self.log):2d}. {label} 向き {run.bend:+.1f}°"
            + f"（±{run.error:.1f}、{heading.trust}）"
            + ("" if travel.value is None else f" 進み {travel.value:.0f}cm")
            + (f" 途中で停止: {trace.ended}" if trace.ended else "")
        )
        return run

    @staticmethod
    def _moved(travel: Result, before: float, after: float) -> Optional[float]:
        if travel.value is not None:
            return travel.value
        return before - after if math.isfinite(before) and math.isfinite(after) else None

    def _go_home(self, ran: float, moved: Optional[float]) -> None:
        """走った分だけ戻る。向きは舵で始めの向きへ戻す"""
        if moved is not None and moved < 2 and abs(self.compass.deg) < 3:
            return
        spins = self.machine.drive_kind == "differential"
        # 前輪の舵では、後退すると曲がる向きが逆になる
        sign = -1.0 if spins else 1.0
        power = max(self.power, float(self.machine.cruise_speed))
        target = self.home if math.isfinite(self.home) and self.home <= MAX_RANGE_CM else None
        if target is None and moved is None:
            limit = ran * 0.8  # どれだけ進んだか分からないので、短めに戻る
        else:
            limit = ran * 1.5 + 1.0
        self.compass.begin()
        self.compass.speed = -(self.speed or 0.0)
        wheels: Optional[float] = None
        left = math.inf  # 戻る残りの長さ。分からなければ時間で止める
        recent: List[float] = []
        start = self.robot.now()
        try:
            while self.robot.now() - start < limit:
                view = self.robot.view()
                self.compass.update(MOVING, view)
                if view.cliff:
                    raise Stop("戻る途中で段差を見つけた", "周りを見てください", "refused")
                if abs(self.compass.deg) > 2 * TURN_LIMIT_DEG:
                    raise Stop(
                        "戻る途中で大きく曲がった",
                        "始めの場所と向きへ置き直してください",
                        "return_off",
                    )
                front = view.distance_cm.get("front")
                if target is not None:
                    if finite(front):
                        recent.append(front)
                    # 短い値へ飛んでも、戻りすぎないようにする
                    near = max(recent[-8:]) if recent else 0.0
                    left = target - self.coast - near
                elif view.wheel_cm is not None:
                    rolled = sum(view.wheel_cm) / 2
                    wheels = rolled if wheels is None else wheels
                    left = (moved or 0.0) - self.coast - (wheels - rolled)
                off = self.compass.deg
                if left <= 0 and (not spins or abs(off) < 3):
                    break
                if left > 0:
                    # 横へずれた分も、始めの線へ寄せながら戻る。着く前に向きをそろえる
                    lean = max(-12.0, min(12.0, 0.6 * self.compass.side_cm))
                    off -= lean * min(1.0, max(0.0, left - 10) / 20)
                    turn = max(-0.6, min(0.6, sign * 0.08 * off))
                else:
                    turn = math.copysign(0.6, sign * off)  # 片側だけ回して、向きだけを戻す
                if not self.robot.drive(-power, turn, TTL_MS):
                    break  # 後ろが近い。どこまで戻れたかは、この後で確かめる
                self.robot.sleep(0.05)
        finally:
            self.robot.stop()
        end = self.robot.now() + self.settle_s
        while self.robot.now() < end:
            self.compass.update(SETTLING, self.robot.view())
            self.robot.sleep(0.05)
        if target is not None:
            off = self.gap() - target
            if abs(off) > HOME_CM:
                raise Stop(
                    f"始めの場所へ戻れない（{off:+.0f}cm）",
                    "始めの場所へ置き直してください",
                    "return_off",
                )
        if abs(self.compass.deg) > HOME_DEG or abs(self.compass.side_cm) > SIDE_CM:
            raise Stop(
                f"始めの向きと線へ戻れない（向き {self.compass.deg:+.0f}°、"
                f"横へ約 {self.compass.side_cm:+.0f}cm）",
                "始めの場所と向きへ置き直してください",
                "return_off",
            )


# ------------------------------------------------------------ 手順


def power_to_move(session: Session) -> Outcome:
    """弱い出力から上げ、2回続けて動く値を探す。普段の出力は、それより上に置く"""
    machine = session.machine
    power = max(5, machine.min_moving_speed)
    session.seconds = 1.0
    pivots = 0
    while power <= machine.max_speed:
        session.power = float(power)
        moved = []
        for _ in range(2):
            run = session.forward(label=f"出力 {power}", expect_motion=False)
            if abs(run.bend) > PULSE_TURN_DEG:
                pivots += 1
                moved.append(False)
                if pivots > PIVOT_STEPS:
                    raise Stop(
                        f"出力を {power} まで上げても、片側だけが動いて大きく曲がる",
                        "車輪を1つずつ指で回し、早く止まる車輪（引きずり）を探してください",
                        "one_side",
                    )
                break
            if run.travel is None:
                run = session.forward(label=f"出力 {power}", expect_motion=False)
            if run.travel is None:
                raise Stop(
                    "進んだ長さを測れない",
                    f"前の {MAX_RANGE_CM:.0f}cm 以内に面を置いてください",
                    "front_missing",
                )
            moved.append(run.travel > run.results[TRAVEL].error)
            if not moved[-1]:
                break
        if all(moved):
            session.power = float(min(machine.max_speed, max(machine.cruise_speed, power * 1.25)))
            return Outcome(
                "power",
                DONE,
                f"出力 {power} で2回とも動いた。直進は {session.power:.0f} で測る",
                numbers={"moves_at": power, "drive_power": session.power},
            )
        power += 5
    raise Stop("最大の出力でも動かない", "電池、配線、車輪の引っかかりを見てください", "no_start")


def _mean(runs: Sequence[Run]) -> float:
    return statistics.fmean(run.bend for run in runs)


def _rms(runs: Sequence[Run]) -> float:
    return math.sqrt(statistics.fmean(run.bend**2 for run in runs))


def _spread(runs: Sequence[Run]) -> float:
    return max(run.bend for run in runs) - min(run.bend for run in runs)


def _latest(gaps: Sequence[float]) -> float:
    """一番新しい距離。少しの間だけ短い値へ飛んだ分は除く。走って縮んだ分は除かない"""
    recent = gaps[-12:]  # JUMP_S より長く見る。短いと、入ってきた物を「進んだ」と取り違える
    return [gap for gap in recent if gap > max(recent) - JUMP_CM][-1]


def _pace(session: Session) -> float:
    """1回の時間を、長さが RUN_CM になるよう決める。許す曲がりを返す"""
    for session.seconds in (1.5, 0.8):
        run = session.forward(label="速さを測る")
        if run.travel is not None:
            break  # 大きく曲がる機体は、短く走らないと距離で測れない
    if run.travel is None or run.travel < 5:
        raise Stop(
            "速さが決まらない", "前の平らな面に、まっすぐ向けて置いてください", "front_missing"
        )
    session.speed = max(1.0, (run.travel - session.coast) / session.seconds)
    measured = run.results[SPEED].value
    if measured is not None:  # 速い方を使い、長く走りすぎないようにする
        session.speed = max(session.speed, measured)
    length = min(RUN_CM, session.room() - session.coast - 5)
    if length < MIN_RUN_CM:
        raise Stop(
            "走る長さが足りない", f"前を {session.stop_cm + MARGIN_CM + RUN_CM:.0f}cm より広く"
        )
    session.seconds = max(1.0, min(5.0, length / session.speed))
    return max(2.0, STRAIGHT_DEG * min(1.0, length / RUN_CM))


def _steady(runs: Sequence[Run], allowed: float) -> None:
    if _spread(runs) > 3 * allowed:
        raise Stop(
            f"同じ指令で、曲がり方が毎回違う（幅 {_spread(runs):.0f}°）。値の調整では直らない",
            "車輪のがたつき、舵の留め具、床の滑りを見てください",
            "uneven",
        )


def straight(session: Session) -> Outcome:
    allowed = _pace(session)
    saved = session.trim.read()
    numbers: Dict[str, Any] = {"allowed_deg": allowed, "trim_before": round(saved, 4)}

    def outcome(status: str, why: str, runs: Sequence[Run], ask: str = "") -> Outcome:
        out = sum(abs(run.bend) > allowed for run in runs)
        numbers.update(runs=len(runs), outside=out, mean_deg=round(_mean(runs), 2))
        numbers["trim_after"] = round(session.trim.read(), 4)
        # 外れた回が残れば、補正では直らないばらつき
        return Outcome("straight", status, why, ask, numbers, "uneven" if out else "")

    session.say(f"今の補正のまま（{session.seconds:.1f}秒、許す曲がり ±{allowed:.1f}°）")
    runs = [session.forward(label="今のまま") for _ in range(FIRST_RUNS)]
    _steady(runs, allowed)
    if all(abs(run.bend) <= allowed for run in runs) and abs(_mean(runs)) <= allowed / 2:
        runs += [session.forward(label="今のまま") for _ in range(FINAL_RUNS - FIRST_RUNS)]
        _steady(runs, allowed)
        outside = sum(abs(run.bend) > allowed for run in runs)
        if not outside:
            return outcome(DONE, f"{len(runs)} 回とも範囲内。補正は変えない", runs)
        if abs(_mean(runs)) <= allowed / 2:
            return outcome(
                KEPT,
                f"{len(runs)} 回のうち {outside} 回外れたが、寄る向きは決まらず、変えない",
                runs,
                "車輪のがたつきと床を見てください",
            )
    before = runs
    numbers["mean_before_deg"] = round(_mean(before), 2)

    offset = _find_trim(session, _mean(before), saved, allowed)
    numbers["trim_tried"] = round(saved + offset, 4)
    if offset == 0:
        # 舵の刻みが粗い機体では、1つ変えると今より大きく逆へ曲がる
        more = FINAL_RUNS - len(before)
        runs = before + [session.forward(label="今のまま") for _ in range(max(0, more))]
        outside = sum(abs(run.bend) > allowed for run in runs)
        why = f"残る寄り（平均 {_mean(runs):+.1f}°）は補正の最小の幅より小さく、変えない"
        if outside:
            why += f"。{len(runs)} 回のうち {outside} 回外れた"
            return outcome(KEPT, why, runs, "車輪のがたつきと床を見てください")
        return outcome(DONE, why, runs)
    session.say(f"補正を {saved:+.3f} から {saved + offset:+.3f} へ保存し、測り直す")
    try:
        session.trim.save(saved + offset)
        after = [session.forward(label="保存した後") for _ in range(FINAL_RUNS)]
        better = _rms(after) < BETTER * _rms(before)
    except BaseException:
        # 途中で止まった値は、良くなったと確かめていないので残さない
        session.trim.save(saved)
        raise
    outside = sum(abs(run.bend) > allowed for run in after)
    if better and not outside:
        return outcome(DONE, f"{len(after)} 回とも範囲内になり、新しい補正を残した", after)
    if better:
        return outcome(
            IMPROVED,
            f"曲がりは平均 {_mean(before):+.1f}° から {_mean(after):+.1f}° になったが、"
            f"{len(after)} 回のうち {outside} 回外れた。新しい補正は残すが、合格ではない",
            after,
            "車輪のがたつきと床を見て、もう一度行ってください",
        )
    session.trim.save(saved)
    return outcome(
        KEPT, "測り直しても良くならず、前の値へ戻した", after, "機械の点検をしてください"
    )


def _find_trim(session: Session, bend: float, saved: float, allowed: float) -> float:
    """補正を保存せずに試し、曲がりが 0 になる値を求める。保存してある値からの差を返す"""
    trim = session.trim

    def snap(value: float) -> float:
        return round(value / trim.step) * trim.step

    session.say("補正の効き方を調べる")
    probe = snap(max(trim.step, 0.05))
    while True:
        offset = -math.copysign(probe, bend)
        tried = [session.forward(offset, label=f"補正 {offset:+.3f}") for _ in range(2)]
        slope = (_mean(tried) - bend) / offset
        if abs(_mean(tried) - bend) >= allowed:
            break
        probe = snap(probe * 2)
        if probe > MAX_TRIM:
            raise Stop(
                "補正を変えても曲がり方が変わらない",
                "左右の車輪の押す力と引きずりを見てください",
                "trim_no_effect",
            )
    if slope < 0:
        raise Stop("補正と逆の向きに曲がる", "舵と左右のモーターの配線を見てください", "reversed")
    best = snap(-bend / slope)
    for last in (False, True):
        if abs(saved + best) > MAX_TRIM:
            raise Stop(
                f"まっすぐにするには補正 {saved + best:+.2f} が要り、上限 {MAX_TRIM} を超える。"
                "補正で隠さず、機械を直す方がよい",
                "車輪を1つずつ指で回し、早く止まる車輪（引きずり）を探してください",
                "trim_too_big",
            )
        runs = [session.forward(best, label=f"補正 {best:+.3f}") for _ in range(FIRST_RUNS)]
        _steady(runs, allowed)
        if last:
            return best
        better = snap(best - _mean(runs) / slope)
        if better == best:
            return best
        best = better
    return best


# ------------------------------------------------------------ 手順書


@dataclass(frozen=True)
class Procedure:
    id: str
    title: str
    after: Tuple[str, ...]  # 先に済ませる手順
    passes: str  # 合格の条件
    missing: Callable[[Machine], str]  # 足りない物。空なら行える
    run: Callable[[Session], Outcome]


def _any_method(machine: Machine, quantity: str, names: Sequence[str]) -> str:
    """どれか1つがあればよい測り方。1つもなければ、それぞれに足りない物"""
    lacks = [lack for method, lack in options(machine, quantity) if method.name in names]
    return "" if "" in lacks else " か ".join(lacks)


def _needs(machine: Machine) -> str:
    return "。".join(
        filter(
            None,
            [
                "" if machine.sensor("distance", "front") else "前向きの距離センサー",
                # 走りながら向きを見られないと、曲がりすぎで止められず、戻ることもできない
                _any_method(machine, HEADING, ("gyro", "wheels")),
                _any_method(machine, TRAVEL, ("wheels", "front")),
            ],
        )
    )


PROCEDURES = (
    Procedure("power", "動く出力", (), "同じ出力で2回続けて動く", _needs, power_to_move),
    Procedure(
        "straight",
        "まっすぐ走る補正",
        ("power",),
        f"約{RUN_CM:g}cm を {FINAL_RUNS} 回走り、向きの変化がどれも ±{STRAIGHT_DEG:g}° 以内",
        _needs,
        straight,
    ),
)


def plan(machine: Machine) -> List[Tuple[Procedure, str]]:
    return [(procedure, procedure.missing(machine)) for procedure in PROCEDURES]


def calibrate(session: Session) -> List[Outcome]:
    """手順書を順に進める。どこかで止まったら、後の手順は行わない"""
    outcomes: List[Outcome] = []
    passed = set()
    for procedure, missing in plan(session.machine):
        if missing:
            why = f"この機体では行えない（足りない物: {missing}）"
            outcomes.append(Outcome(procedure.id, STOPPED, why))
            continue
        waiting = [name for name in procedure.after if name not in passed]
        if waiting:
            outcomes.append(Outcome(procedure.id, STOPPED, "先の手順が終わっていない"))
            continue
        session.say(f"■ {procedure.title}（合格: {procedure.passes}）")
        try:
            outcome = procedure.run(session)
        except Stop as stop:
            outcome = Outcome(procedure.id, STOPPED, str(stop), stop.ask, symptom=stop.symptom)
        finally:
            session.robot.stop()
        if outcome.status == DONE:
            passed.add(procedure.id)
        outcomes.append(outcome)
        session.say(f"→ {outcome.why}" + (f"。{outcome.ask}" if outcome.ask else ""))
    return outcomes
