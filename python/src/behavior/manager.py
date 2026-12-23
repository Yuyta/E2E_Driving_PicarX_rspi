"""行動管理: 会話・走行・安全のうち、今どれを優先するかを決める（ROADMAP の M5）

優先の順（上ほど強い）:
1. 人の「止まって」 …… いつでも受け、行動がなくても Pi へ停止を送る
2. Pi の安全 …… Pi が止めたら従う。ここから解除や再開はしない
3. 電池が少ない …… 走行をやめて充電を頼み、新しい走行を断る
4. 人の新しい頼み …… 走行中なら、今の走行を止めてから始める
5. 今の行動の続き

- 行動は同時に1つだけ。`tick` を約0.5秒ごとに呼ぶ。時刻は引数で受け取る
- 走り方は Pi の自律走行に任せ、ここからは分かれ道の向き（any / left / right）だけを送る
- 結果は `Report` で返す。`verified` が True の時だけ「着きました」「戻りました」と言う
- 今いる場所を見分けるもの（Locator）がなければ `go_to` と `return` を断る。最後に教わった場所は、
  その後に運ばれたかもしれないので、出発点として使わない
"""

import threading
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import httpx

from src.behavior.arrival import ARRIVED_SURE, MAX_AGE_S, SIDES, ArrivalCheck, Locator
from src.behavior.belief import PlaceBelief
from src.behavior.intents import DRIVING, EXPLORE, GO_TO, LOOK, RETURN, STOP, Intent
from src.e2e.end_reasons import end_reason_text
from src.e2e.intent import INTENT_ANY
from src.e2e.places.graph import PlaceError, PlaceGraph, PlaceStore, RouteStep
from src.picarx_client.client import AutopilotError

# 次の場所に着かないまま、この時間が過ぎたら止めて報告する
STEP_TIMEOUT_S = 90.0
# 止まってから、行き先にいるか確かめる時間
VERIFY_S = 6.0
# 行き先か、入らない場所に見えて止まったが、違う場所だった時に、また走り出してよい回数
MAX_RESUMES = 5
# 出発する時に、今いる場所と考える確からしさ。違っていても、走りながら直せる
START_SURE = 0.5
# 入らない場所が1回でも見えたら、すぐ止まって見直す。いる見込みがこれより低い時だけ、また走り出す
NO_GO_CHANCE = 0.2
EXPLORE_S = 120.0
# Pi と通信できない状態がこの時間続いたら、行動を終えて「分からない」と報告する
LOST_CONTACT_S = 5.0
HEALTH_PERIOD_S = 5.0

RUNNING = "running"
ARRIVED = "arrived"  # 着いたと確かめた
FINISHED = "finished"  # 頼まれたことを終えた（場所の確認を伴わないもの）
UNCONFIRMED = "unconfirmed"  # 止まったが、着いたか確かめられない
STOPPED = "stopped"  # 人が止めた、または別の頼みに替わった
FAILED = "failed"  # 進めなかった
REFUSED = "refused"  # 始めなかった

PI_ERRORS = (AutopilotError, httpx.HTTPError)


@dataclass(frozen=True)
class Report:
    """行動の結果。会話では text をそのまま話す"""

    outcome: str
    text: str
    intent: Optional[Intent] = None

    @property
    def verified(self) -> bool:
        return self.outcome == ARRIVED


@dataclass
class _Run:
    intent: Intent
    started: float
    goal: Optional[str] = None
    here: Optional[str] = None  # 最後に確かめた場所
    route: List[RouteStep] = field(default_factory=list)
    step_started: float = 0.0
    sent: str = INTENT_ANY
    check: Optional[ArrivalCheck] = None
    verify_until: float = 0.0
    resumes: int = 0
    lost_since: Optional[float] = None


class BehaviorManager:
    def __init__(
        self,
        client,
        places: Optional[PlaceStore] = None,
        locator: Optional[Locator] = None,
        look: Optional[Callable[[], str]] = None,
        on_report: Optional[Callable[[Report], None]] = None,
        explore_s: float = EXPLORE_S,
    ):
        self._client = client
        self._places = places or PlaceStore()
        self._locator = locator
        self._look = look
        self._on_report = on_report
        self._explore_s = explore_s
        self._lock = threading.RLock()
        self._run: Optional[_Run] = None
        self._belief = PlaceBelief()
        self._origin: Optional[str] = None  # 最後に出発した場所（return の行き先）
        self._battery = "unknown"
        self._next_health = 0.0
        self.last_report: Optional[Report] = None

    @property
    def active(self) -> Optional[Intent]:
        with self._lock:
            return self._run.intent if self._run else None

    # ------------------------------------------------------------------ 頼みを受ける

    def request(self, intent: Intent, now: float) -> Report:
        """意図を受ける。始めた時は RUNNING、断った時は REFUSED と理由を返す"""
        if intent.kind == STOP:
            return self._stop_by_human(intent)
        with self._lock:
            if intent.kind == LOOK:
                return self._look_around(intent)
            assert intent.kind in DRIVING
            graph = self._places.load()
            # 断る頼みのために、今の走行を止めたり、カメラを振ったりしない
            refusal = self._why_not(intent, graph, now) or self._no_way(intent, graph, now)
            if refusal:
                return Report(REFUSED, refusal, intent)
            if self._run is not None:
                error = self._halt()
                if error:
                    return Report(
                        REFUSED, f"今の走行を止められないので、始めていません（{error}）", intent
                    )
                self._finish(STOPPED, "新しい頼みを始めるため、前の走行をやめました。")
            return self._start(intent, graph, now)

    def _why_not(self, intent: Intent, graph: PlaceGraph, now: float) -> Optional[str]:
        """走行を始められない理由。Pi に聞く前に分かることだけ"""
        if intent.kind == GO_TO:
            place = graph.find(intent.place or "")
            if place is None:
                return f"「{intent.place}」という場所はまだ教わっていません。"
            if place.no_go:
                return f"「{place.name}」は入らない場所と教わったので、行きません。"
        if intent.kind == RETURN and (self._origin is None or self._origin not in graph.places):
            return "どこから出発したかを確かめていないので、戻れません。"
        if intent.kind in (GO_TO, RETURN) and self._locator is None:
            return "今いる場所を見分けられないので、自分で行くことはまだできません。"
        self._read_battery(now, force=True)
        if self._battery in ("low", "empty"):
            return "電池が少ないので走れません。充電をお願いします。"
        return None

    def _no_way(self, intent: Intent, graph: PlaceGraph, now: float) -> Optional[str]:
        """今いる場所を確かめ、そこから行けない理由を返す"""
        if self._run is None:
            self._look_for_here(graph, now)
        if intent.kind == EXPLORE:
            return None
        here = self._belief.place(START_SURE)
        if here is None or here not in graph.places:
            return "今いる場所が分からないので、出発できません。"
        goal = self._goal(intent, graph)
        if here != goal:
            try:
                graph.route(here, goal)
            except PlaceError as exc:
                return f"{exc}。"
        return None

    def _goal(self, intent: Intent, graph: PlaceGraph) -> str:
        return graph.get(intent.place).id if intent.kind == GO_TO else str(self._origin)

    def _start(self, intent: Intent, graph: PlaceGraph, now: float) -> Report:
        here = self._belief.place(START_SURE)
        run = _Run(intent, now, here=here, step_started=now)
        if intent.kind == EXPLORE:
            run.sent = self._explore_turn(graph, here)
            text = "見回りを始めます。"
        else:
            run.goal = self._goal(intent, graph)
            name = graph.places[run.goal].name
            if here is None:
                return Report(REFUSED, "今いる場所が分からないので、出発できません。", intent)
            run.route = graph.route(here, run.goal)
            if not run.route:
                # もう行き先に見える。走らずに、続けて確かめてから答える
                self._run = run
                self._begin_verify(run, now)
                return Report(RUNNING, f"「{name}」にいるか確かめます。", intent)
            run.sent = run.route[0].intent
            text = f"「{name}」へ向かいます。"
        try:
            if self._client.get_status_sync().cliff.guard_enabled:
                self._client.calibrate_floor_sync()
            self._client.autopilot_start_sync(intent=run.sent)
        except httpx.HTTPStatusError as exc:
            return Report(REFUSED, f"車が走行を断りました（{_message(exc)}）", intent)
        except AutopilotError as exc:
            return Report(REFUSED, f"車が走行を断りました（{exc}）", intent)
        except httpx.HTTPError:
            # 応答だけが届かず、走り始めているかもしれない
            self._halt()
            return Report(REFUSED, "車と通信できないので、始められません。", intent)
        if intent.kind != RETURN and here is not None:
            self._origin = here
        self._run = run
        return Report(RUNNING, text, intent)

    def _stop_by_human(self, intent: Intent) -> Report:
        """行動がなくても Pi へ送る（別の画面から始めた走行も止めるため）。

        通信中の tick を待たないよう、ロックを取る前に送る。その間に走行を始めていたら、もう一度送る
        """
        stopped = self._send_stop()
        with self._lock:
            if self._run is not None:
                stopped = self._send_stop()
            if stopped:
                return self._finish(STOPPED, "止まりました。", intent)
            return self._finish(
                FAILED,
                "止まったか確かめられません。緊急停止を使ってください。",
                intent,
            )

    def _send_stop(self) -> bool:
        try:
            return bool(self._client.stop_sync())
        except httpx.HTTPError:
            return False

    def _look_around(self, intent: Intent) -> Report:
        if self._run is not None:
            return Report(REFUSED, "走っている間は、カメラを振って見回せません。", intent)
        if self._look is None:
            return Report(REFUSED, "周りを見る準備ができていません。", intent)
        return Report(FINISHED, self._look(), intent)

    # ------------------------------------------------------------------ 続ける

    def tick(self, now: float) -> Optional[Report]:
        """1周分。行動が終わった時だけ Report を返す"""
        with self._lock:
            run = self._run
            if run is None:
                return None
            self._read_battery(now)
            if self._battery in ("low", "empty"):
                return self._halt_and_finish(
                    FAILED, "電池が少ないので、走るのをやめました。充電をお願いします。"
                )
            if run.check is not None:
                return self._verify(run, now)
            ended = self._pi_ended(run, now)
            if ended is not None:
                return ended
            graph = self._places.load()
            seen = graph.places.get(self._see(graph, now, moving=True) or "")
            if seen is not None and seen.no_go:
                return self._stop_and_look(run, now)
            here = self._belief.place()
            if run.intent.kind == EXPLORE:
                return self._explore(run, graph, here, now)
            return self._follow_route(run, graph, here, now)

    def _pi_ended(self, run: _Run, now: float) -> Optional[Report]:
        try:
            status = self._client.autopilot_status_sync()
        except PI_ERRORS:
            run.lost_since = run.lost_since if run.lost_since is not None else now
            if now - run.lost_since < LOST_CONTACT_S:
                return None
            self._halt()
            return self._finish(
                UNCONFIRMED, "車と通信できなくなりました。止まったかどうかも分かりません。"
            )
        run.lost_since = None
        if status.get("running"):
            return None
        reason = end_reason_text(status.get("stopped_reason")) or "理由は分かりません"
        self._record_failure(run)
        return self._finish(FAILED, f"{self._where(run)}止まりました（{reason}）。")

    def _explore(self, run: _Run, graph: PlaceGraph, here: Optional[str], now: float):
        if now - run.started >= self._explore_s:
            minutes = round(self._explore_s / 60, 1)
            return self._halt_and_finish(FINISHED, f"{minutes:g}分の見回りを終えました。")
        if here is not None and here != run.here and here in graph.places:
            self._record_move(run.here, here)
            run.here = here
            self._send_turn(run, self._explore_turn(self._places.load(), here))
        return None

    @staticmethod
    def _explore_turn(graph: PlaceGraph, here: Optional[str]) -> str:
        """通った回数が一番少ないつながりの向き。立ち入らない場所へは向けない"""
        if here is None or here not in graph.places:
            return INTENT_ANY
        exits = [
            link.passage(here)
            for link in graph.links
            if here in (link.a, link.b) and not graph.places[link.other(here)].no_go
        ]
        return min(exits, key=lambda p: p.traversals).intent if exits else INTENT_ANY

    def _follow_route(self, run: _Run, graph: PlaceGraph, here: Optional[str], now: float):
        if here is not None and here != run.here and here in graph.places:
            self._record_move(run.here, here)
            run.here = here
            run.step_started = now
            try:
                run.route = graph.route(here, run.goal)
            except PlaceError as exc:
                return self._halt_and_finish(FAILED, f"{self._where(run)}止まりました。{exc}。")
            if run.route:
                self._send_turn(run, run.route[0].intent)
        if here is not None and here == run.goal:
            return self._stop_and_look(run, now)
        if now - run.step_started > STEP_TIMEOUT_S:
            self._record_failure(run)
            return self._halt_and_finish(
                FAILED, f"{self._where(run)}進めなくなったので、止まりました。"
            )
        return None

    def _stop_and_look(self, run: _Run, now: float) -> Optional[Report]:
        """行き先か、入らない場所に見えた。止まってから見直して決める"""
        error = self._halt()
        if error:
            return self._finish(UNCONFIRMED, f"止まったか確かめられません（{error}）。")
        self._begin_verify(run, now)
        return None

    @staticmethod
    def _begin_verify(run: _Run, now: float) -> None:
        run.check = ArrivalCheck(str(run.goal), now)
        run.verify_until = now + VERIFY_S

    def _verify(self, run: _Run, now: float) -> Optional[Report]:
        """カメラの向きを変えて見直し、着いた・違う場所だった・分からない、を決める"""
        check, graph = run.check, self._places.load()
        direction = check.next_direction()
        if direction is not None:
            sighting = self._locator.locate(now, direction) if self._locator else None
            if check.update(sighting, now):
                self._belief.update(graph, sighting, moving=False)
        name = self._name(run.goal)
        if run.goal and check.goal_seen and self._belief.chance(run.goal) >= ARRIVED_SURE:
            verb = "戻りました" if run.intent.kind == RETURN else "着きました"
            return self._finish(ARRIVED, f"「{name}」に{verb}。")
        if check.next_direction() is not None and now < run.verify_until:
            return None
        for place in graph.places.values():
            if place.no_go and self._belief.chance(place.id) >= NO_GO_CHANCE:
                return self._finish(
                    FAILED, f"入らない場所の「{place.name}」に見えるので、止まりました。"
                )
        here = self._belief.place()
        if here is not None and here != run.goal and run.resumes < MAX_RESUMES:
            return self._resume(run, graph, here, now)
        near = f"「{name}」の近くで止まりましたが、着いたか" if run.goal else "止まりました。場所を"
        return self._finish(UNCONFIRMED, f"{near}確かめられません。")

    def _resume(self, run: _Run, graph: PlaceGraph, here: str, now: float) -> Optional[Report]:
        """見直したら別の場所だった。そこから、また走り出す"""
        try:
            if run.goal is None:
                turn = self._explore_turn(graph, here)
            else:
                run.route = graph.route(here, run.goal)
                turn = run.route[0].intent
            self._client.autopilot_start_sync(intent=turn)
        except (PlaceError, *PI_ERRORS) as exc:
            return self._halt_and_finish(FAILED, f"{self._where(run)}止まりました（{exc}）。")
        run.here, run.sent, run.step_started = here, turn, now
        run.check = None
        run.resumes += 1
        return None

    # ------------------------------------------------------------------ 共通

    def _look_for_here(self, graph: PlaceGraph, now: float) -> None:
        """止まっている時に、今いる場所を一から推定する。前の頼みの後に、運ばれたかもしれない"""
        self._belief = PlaceBelief(graph.last_place)
        for direction in (0, *SIDES):
            self._see(graph, now, moving=False, direction=direction)
            if self._belief.place(ARRIVED_SURE) is not None:
                return

    def _see(
        self, graph: PlaceGraph, now: float, moving: bool, direction: int = 0
    ) -> Optional[str]:
        """場所の見分けを1回使い、推定を進める。この1回で見えた場所を返す"""
        sighting = self._locator.locate(now, direction) if self._locator else None
        if sighting is None or now - sighting.at > MAX_AGE_S:
            return None
        self._belief.update(graph, sighting, moving)
        return sighting.place_id

    def _send_turn(self, run: _Run, turn: str) -> None:
        if turn == run.sent:
            return
        try:
            self._client.autopilot_intent_sync(turn)
            run.sent = turn
        except PI_ERRORS:
            pass  # 通信が続けて切れているかは _pi_ended が判断する

    def _read_battery(self, now: float, force: bool = False) -> None:
        """古い Pi のサーバーには自己診断がない。読めない時は前の値のままにし、Pi の安全に任せる"""
        if not force and now < self._next_health:
            return
        self._next_health = now + HEALTH_PERIOD_S
        try:
            self._battery = self._client.get_health_sync().battery
        except (httpx.HTTPError, ValueError):
            pass

    def _halt(self) -> Optional[str]:
        """Pi の自律走行を止める。止まったと確かめられなければ理由を返す"""
        try:
            status = self._client.autopilot_stop_sync(intervention=False)
        except PI_ERRORS as exc:
            return str(exc) or type(exc).__name__
        return "まだ走っています" if status.get("running") else None

    def _halt_and_finish(self, outcome: str, text: str) -> Report:
        error = self._halt()
        if error:
            return self._finish(
                UNCONFIRMED, "止まるように送りましたが、止まったか確かめられません。"
            )
        return self._finish(outcome, text)

    def _finish(self, outcome: str, text: str, intent: Optional[Intent] = None) -> Report:
        report = Report(outcome, text, self._run.intent if self._run else intent)
        self._run = None
        self.last_report = report
        if self._on_report is not None:
            self._on_report(report)
        return report

    def _name(self, place_id: Optional[str]) -> str:
        place = self._places.load().places.get(place_id or "")
        return place.name if place else "行き先"

    def _where(self, run: _Run) -> str:
        """「キッチンへ向かいましたが、最後に廊下を通った後で」"""
        text = f"「{self._name(run.goal)}」へ向かいましたが、" if run.goal else ""
        if run.here is not None:
            text += f"最後に「{self._name(run.here)}」を確かめた後で"
        return text

    def _record_move(self, src: Optional[str], dst: str) -> None:
        """つながっている場所へ移れたことを残す。次の道筋と見回りの選び方に使う"""
        with self._places.edit() as graph:
            if src in graph.places and graph.link(src, dst) is not None:
                graph.record_traversal(src, dst)
            graph.set_last_place(dst)

    def _record_failure(self, run: _Run) -> None:
        if not run.route:
            return
        step = run.route[0]
        with self._places.edit() as graph:
            if {step.place, step.next_place} <= set(graph.places) and graph.link(
                step.place, step.next_place
            ):
                graph.record_traversal(step.place, step.next_place, ok=False)


def _message(exc: httpx.HTTPStatusError) -> str:
    try:
        return str(exc.response.json().get("message") or exc.response.status_code)
    except (ValueError, AttributeError):
        return f"HTTP {exc.response.status_code}"
