"""行動管理の試験。模擬の家と車で、行き先への移動・見回り・停止と、報告が実際と合うことを確かめる"""

from types import SimpleNamespace

import httpx
import pytest

from src.behavior import manager as m
from src.behavior import simulate
from src.behavior.arrival import SIDES, ArrivalCheck, Sighting
from src.behavior.belief import PlaceBelief
from src.behavior.intents import Intent, IntentError, parse_intent
from src.e2e.places.graph import PlaceStore
from src.picarx_client.client import AutopilotError

TICK = 0.5


class House:
    """模擬の家と車。走っている間、意図の向きの隣の場所へ `travel` 周で移る"""

    def __init__(self, store, here, travel=4):
        self.store = store
        self.here = store.load().get(here).id
        self.travel = travel
        self.running = False
        self.turn = "any"
        self.battery = "ok"
        self.reason = None
        self.refuse = None
        self.offline = False
        self.blocked = False
        self.sees = True
        self.mistakes = []  # 次の何回かの、間違った見え方
        self.looked = []  # 見分けた向き
        self.calls = []
        self._left = travel

    # --- Pi の API
    def _call(self, name):
        self.calls.append(name)
        if self.offline:
            raise httpx.ConnectError("offline")

    def get_status_sync(self):
        self._call("status")
        return SimpleNamespace(cliff=SimpleNamespace(guard_enabled=True))

    def get_health_sync(self):
        self._call("health")
        return SimpleNamespace(battery=self.battery)

    def calibrate_floor_sync(self):
        self._call("calibrate")

    def autopilot_start_sync(self, intent):
        self._call("start")
        if self.refuse:
            raise AutopilotError(self.refuse)
        self.running, self.turn, self._left = True, intent, self.travel
        return {"run_id": "x"}

    def autopilot_intent_sync(self, intent):
        self._call("intent")
        self.turn = intent

    def autopilot_status_sync(self):
        self._call("autopilot_status")
        return {"running": self.running, "stopped_reason": self.reason}

    def autopilot_stop_sync(self, intervention):
        self._call("autopilot_stop")
        self.running = False
        return {"running": False}

    def stop_sync(self):
        self._call("stop")
        self.running = False
        return True

    # --- 場所の認識
    def locate(self, now, direction=0):
        assert not (self.running and direction), "走っている間は、カメラを振れない"
        self.looked.append(direction)
        here = self.mistakes.pop(0) if self.mistakes else self.here
        return Sighting(here if self.sees else None, now, direction)

    # --- 世界を進める
    def advance(self):
        if not self.running or self.blocked:
            return
        self._left -= 1
        if self._left > 0:
            return
        self._left = self.travel
        graph = self.store.load()
        for link in graph.links:
            if self.here in (link.a, link.b) and link.passage(self.here).intent == self.turn:
                self.here = link.other(self.here)
                return


@pytest.fixture
def store(tmp_path):
    store = PlaceStore(tmp_path / "graph.json")
    with store.edit() as graph:
        for name in ("リビング", "廊下", "キッチン", "寝室"):
            graph.add_place(name)
        graph.add_place("浴室", no_go=True)
        graph.connect("リビング", "廊下", "any", "any")
        graph.connect("廊下", "キッチン", "left", "any")
        graph.connect("廊下", "寝室", "right", "any")
    return store


def make(store, here="リビング", locator=True, travel=4, **kwargs):
    house = House(store, here, travel)
    reports = []
    manager = m.BehaviorManager(
        house, store, house if locator else None, on_report=reports.append, **kwargs
    )
    return house, manager, reports


def drive(house, manager, start=0.0, limit=600.0):
    now = start
    while now < start + limit:
        now += TICK
        house.advance()
        report = manager.tick(now)
        if report is not None:
            return report, now
    raise AssertionError("行動が終わらない")


# ------------------------------------------------------------------ 意図の形


def test_an_intent_carries_no_speed_or_time():
    assert parse_intent({"kind": "go_to", "place": "キッチン"}) == Intent("go_to", "キッチン")
    for data in (
        {"kind": "go_to", "place": "キッチン", "speed": 100},
        {"kind": "explore", "duration_ms": 9999},
        {"kind": "go_to"},
        {"kind": "go_to", "place": 3},
        {"kind": "stop", "place": "キッチン"},
        {"kind": "fly"},
        [],
    ):
        with pytest.raises(IntentError):
            parse_intent(data)


# ------------------------------------------------------------------ 到着の検証


def test_only_fresh_side_views_after_stopping_are_counted():
    check = ArrivalCheck("p1", stopped_at=10.0)
    left, right = SIDES
    assert not check.update(Sighting("p1", 9.9, left), 10.1)  # 止まる前の画像
    assert not check.update(Sighting("p1", 11.0, 0), 11.0)  # 正面は、走っていた時と同じ景色
    assert not check.update(Sighting("p1", 11.0, left), 19.0)  # 古い
    assert not check.goal_seen
    assert check.update(Sighting("p1", 11.0, left), 11.0) and check.goal_seen
    assert not check.update(Sighting("p1", 11.5, left), 11.5)  # 同じ向きは1回だけ数える
    assert check.next_direction() == right
    assert check.update(Sighting(None, 12.0, right), 12.0) and check.next_direction() is None


def test_one_mistake_does_not_move_the_car_to_another_room_on_the_map(store):
    graph = store.load()
    living, hall, kitchen = (graph.get(n).id for n in ("リビング", "廊下", "キッチン"))
    belief = PlaceBelief()
    for i in range(8):
        belief.update(graph, Sighting(living, i * 0.5), moving=True)
    belief.update(graph, Sighting(kitchen, 4.0), moving=True)
    assert belief.place() == living
    for i in range(8):  # 隣へ移って、続けて見えれば変わる
        belief.update(graph, Sighting(hall, 4.5 + i * 0.5), moving=True)
    assert belief.place() == hall


def test_looking_at_the_same_view_again_adds_nothing(store):
    graph = store.load()
    hall = graph.get("廊下").id
    belief = PlaceBelief()
    belief.update(graph, Sighting(hall, 0.0), moving=False)
    once = belief.chance(hall)
    for i in range(20):
        belief.update(graph, Sighting(hall, 1.0 + i), moving=False)
    assert belief.chance(hall) == pytest.approx(once)
    belief.update(graph, Sighting(hall, 30.0, SIDES[0]), moving=False)
    assert belief.chance(hall) > once


def test_the_last_place_only_settles_a_tie(store):
    graph = store.load()
    living, hall = graph.get("リビング").id, graph.get("廊下").id
    belief = PlaceBelief(last_place=living)
    belief.update(graph, Sighting(living, 0.0), moving=False)
    belief.update(graph, Sighting(hall, 0.0, SIDES[0]), moving=False)
    assert belief.place(m.START_SURE) == living
    carried = PlaceBelief(last_place=living)
    carried.update(graph, Sighting(hall, 0.0), moving=False)
    assert carried.place() == hall


# ------------------------------------------------------------------ 行き先への移動


def test_go_to_follows_the_route_and_reports_a_verified_arrival(store):
    house, manager, reports = make(store)
    assert manager.request(Intent("go_to", "キッチン"), 0.0).outcome == m.RUNNING
    report, _ = drive(house, manager)
    assert report.verified and "キッチン" in report.text
    assert not house.running and reports == [report]
    graph = store.load()
    assert graph.link("リビング", "廊下").passage(graph.get("リビング").id).traversals == 1
    assert graph.places[graph.last_place].name == "キッチン"


def test_return_goes_back_to_where_it_started(store):
    house, manager, _ = make(store)
    manager.request(Intent("go_to", "キッチン"), 0.0)
    _, now = drive(house, manager)
    assert manager.request(Intent("return"), now).outcome == m.RUNNING
    report, _ = drive(house, manager, now)
    assert report.verified and "リビング" in report.text and "戻りました" in report.text


def test_it_never_claims_arrival_when_the_place_cannot_be_confirmed(store):
    house, manager, _ = make(store)
    manager.request(Intent("go_to", "廊下"), 0.0)
    now = 0.0
    while manager._run.check is None:
        now += TICK
        house.advance()
        assert manager.tick(now) is None
    house.sees = False  # 止まった後に、場所が分からなくなった
    report, _ = drive(house, manager, now)
    assert report.outcome == m.UNCONFIRMED and "着きました" not in report.text


def test_no_progress_stops_the_car_and_tells_where(store):
    house, manager, _ = make(store)
    manager.request(Intent("go_to", "キッチン"), 0.0)
    house.blocked = True
    report, now = drive(house, manager)
    assert report.outcome == m.FAILED and not house.running
    assert "リビング" in report.text and now > m.STEP_TIMEOUT_S
    graph = store.load()
    assert graph.link("リビング", "廊下").passage(graph.get("リビング").id).failures == 1


def test_the_pi_ending_the_run_is_reported_with_its_reason(store):
    house, manager, _ = make(store)
    manager.request(Intent("go_to", "キッチン"), 0.0)
    house.running, house.reason = False, "段差から離れられません"
    report = manager.tick(1.0)
    assert report.outcome == m.FAILED and "段差から離れられません" in report.text


def test_already_there_is_confirmed_without_driving(store):
    house, manager, _ = make(store, here="キッチン")
    manager.request(Intent("go_to", "キッチン"), 0.0)
    report, _ = drive(house, manager)
    assert report.verified and "start" not in house.calls


@pytest.mark.parametrize(
    "intent, words",
    [
        (Intent("go_to", "月"), "まだ教わっていません"),
        (Intent("go_to", "浴室"), "入らない場所"),
        (Intent("return"), "戻れません"),
    ],
)
def test_impossible_requests_are_refused_before_moving(store, intent, words):
    house, manager, _ = make(store)
    report = manager.request(intent, 0.0)
    assert report.outcome == m.REFUSED and words in report.text
    assert "start" not in house.calls
    assert not house.looked  # 行けない頼みのために、カメラを振らない


def test_without_a_locator_the_last_taught_place_is_not_trusted(store):
    with store.edit() as graph:
        graph.set_last_place("リビング")
    house, manager, _ = make(store, locator=False)
    report = manager.request(Intent("go_to", "キッチン"), 0.0)
    assert report.outcome == m.REFUSED and "見分けられない" in report.text


def test_the_pi_can_refuse_and_its_reason_is_passed_on(store):
    house, manager, _ = make(store)
    house.refuse = "段差の校正が済んでいません"
    report = manager.request(Intent("go_to", "キッチン"), 0.0)
    assert report.outcome == m.REFUSED and house.refuse in report.text
    assert manager.active is None


# ------------------------------------------------------------------ 優先の順


def test_stop_reaches_the_pi_even_when_nothing_is_running(store):
    house, manager, _ = make(store)
    assert manager.request(Intent("stop"), 0.0).outcome == m.STOPPED
    assert house.calls == ["stop"]


def test_stop_ends_the_behavior_and_a_lost_stop_is_not_called_stopped(store):
    house, manager, _ = make(store)
    manager.request(Intent("go_to", "キッチン"), 0.0)
    assert manager.request(Intent("stop"), 1.0).outcome == m.STOPPED
    assert manager.active is None and not house.running
    manager.request(Intent("explore"), 2.0)
    house.offline = True
    report = manager.request(Intent("stop"), 3.0)
    assert report.outcome == m.FAILED and "緊急停止" in report.text
    assert manager.active is None


def test_a_low_battery_stops_driving_and_blocks_new_driving(store):
    house, manager, _ = make(store)
    manager.request(Intent("go_to", "キッチン"), 0.0)
    house.battery = "low"
    report, _ = drive(house, manager)
    assert report.outcome == m.FAILED and "充電" in report.text and not house.running
    assert manager.request(Intent("explore"), 100.0).outcome == m.REFUSED


def test_a_new_request_replaces_the_current_one_but_a_refused_one_does_not(store):
    house, manager, reports = make(store)
    manager.request(Intent("explore"), 0.0)
    assert manager.request(Intent("go_to", "浴室"), 1.0).outcome == m.REFUSED
    assert manager.active == Intent("explore") and house.running
    assert manager.request(Intent("go_to", "廊下"), 2.0).outcome == m.RUNNING
    assert manager.active == Intent("go_to", "廊下")
    assert [r.outcome for r in reports] == [m.STOPPED]


def test_looking_around_waits_until_the_car_stops(store):
    house, manager, _ = make(store, look=lambda: "机が見えます。")
    assert manager.request(Intent("look"), 0.0).text == "机が見えます。"
    manager.request(Intent("explore"), 1.0)
    assert manager.request(Intent("look"), 2.0).outcome == m.REFUSED


def test_a_short_loss_of_contact_is_ridden_out_and_a_long_one_is_unknown(store):
    house, manager, _ = make(store)
    manager.request(Intent("explore"), 0.0)
    house.offline = True
    assert manager.tick(1.0) is None
    house.offline = False
    assert manager.tick(2.0) is None
    house.offline = True
    report, _ = drive(house, manager, 2.0)
    assert report.outcome == m.UNCONFIRMED and "分かりません" in report.text


# ------------------------------------------------------------------ 見回り


def test_exploring_picks_the_less_travelled_way(store):
    house, manager, _ = make(store, here="廊下", explore_s=60.0)
    with store.edit() as graph:
        for _ in range(3):
            graph.record_traversal("廊下", "リビング")
            graph.record_traversal("廊下", "キッチン")
    manager.request(Intent("explore"), 0.0)
    assert house.turn == "right"  # 寝室はまだ行っていない
    report, now = drive(house, manager)
    assert report.outcome == m.FINISHED and not report.verified
    assert now >= 60.0 and not house.running


def test_a_no_go_place_stops_the_car(store):
    house, manager, _ = make(store)
    manager.request(Intent("explore"), 0.0)
    house.here = store.load().get("浴室").id
    assert manager.tick(1.0) is None and not house.running  # 1回見えただけで、すぐ止まる
    report, _ = drive(house, manager, 1.0)
    assert report.outcome == m.FAILED and "浴室" in report.text
    assert house.calls.count("start") == 1  # 走り直さない


def test_a_mistaken_no_go_place_is_checked_and_the_trip_goes_on(store):
    house, manager, _ = make(store)
    manager.request(Intent("go_to", "キッチン"), 0.0)
    house.mistakes = [store.load().get("浴室").id]
    assert manager.tick(0.5) is None and not house.running
    report, _ = drive(house, manager, 0.5)
    assert report.verified and "キッチン" in report.text


def test_a_mistaken_goal_is_checked_and_the_trip_goes_on(store):
    house, manager, _ = make(store, travel=30)
    manager.request(Intent("go_to", "キッチン"), 0.0)
    house.mistakes = [store.load().get("キッチン").id] * 12  # 走りながら、しばらく見間違える
    while manager._run.check is None:
        house.advance()
        assert manager.tick(manager._belief._at + TICK) is None
    house.mistakes = []
    report, _ = drive(house, manager, manager._belief._at)
    assert report.verified and house.here == store.load().get("キッチン").id


# ------------------------------------------------------------------ 仮の家で、たくさん試す


def test_many_trips_in_pretend_homes():
    """場所の見分けが目標どおり（見間違い 5%、分からない 20%）の時の成績"""
    result = simulate.measure(200, wrong=0.05, unknown=0.2, first_seed=30_000)
    assert result[simulate.RIGHT] >= 0.88
    assert result[simulate.FALSE] <= 0.01
    # 入らない場所が見えたら、すぐ止まる
    assert result["no_go_s"] <= 2.0
