"""行動管理の試験。模擬の家と車で、行き先への移動・見回り・停止と、報告が実際と合うことを確かめる"""

from types import SimpleNamespace

import httpx
import pytest

from src.behavior import manager as m
from src.behavior.arrival import CONFIRMATIONS, ArrivalCheck, Sighting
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
    def locate(self, now):
        return Sighting(self.here if self.sees else None, now)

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


def make(store, here="リビング", locator=True, **kwargs):
    house = House(store, here)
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


def test_arrival_needs_repeated_fresh_sightings_after_stopping():
    check = ArrivalCheck("p1", stopped_at=10.0)
    assert not check.update(Sighting("p1", 9.9), 10.1)  # 止まる前の画像
    for i in range(CONFIRMATIONS - 1):
        assert not check.update(Sighting("p1", 11.0 + i), 11.0 + i)
        assert not check.update(Sighting("p1", 11.0 + i), 11.1 + i)  # 同じ画像は数えない
    assert check.update(Sighting("p1", 14.0), 14.0)


def test_one_other_place_starts_the_count_again():
    check = ArrivalCheck("p1", stopped_at=0.0)
    seen = ["p1", "p1", "p2", "p1", "p1", "p1"]
    results = [check.update(Sighting(p, i + 1.0), i + 1.0) for i, p in enumerate(seen)]
    assert results == [False] * 5 + [True]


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
    report = manager.tick(1.0)
    assert report.outcome == m.FAILED and "浴室" in report.text and not house.running
