"""PC から離れた部屋の記録を受け取る試験。照合できた物だけを Pi から消すことを確かめる"""

import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from src.e2e.places import survey
from src.e2e.places.graph import PlaceStore
from src.e2e.places.images import CollectError, load_visits
from src.picarx_client.client import PicarxClient, SurveyError

FLOOR = [560, 707, 628]
IDLE = {"active": None, "last_error": None, "stored": []}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def active(done, phase="waiting", **extra):
    base = {"place_name": "寝室", "place_number": 1, "places": 1, "spots": 2, "id": None}
    return {**IDLE, "active": {**base, "spots_done": done, "phase": phase, **extra}}


class FakePi:
    """Pi の記録。`drops` 番目の要求（1から数える）で通信が切れる"""

    base_url = "http://pi"

    def __init__(self, drops=()):
        self.records, self.images, self.removed = {}, {}, []
        self.drops, self.calls, self.plans = set(drops), 0, []
        self.script = []  # 状態の要求に、先に順番に返す物

    def _call(self):
        self.calls += 1
        if self.calls in self.drops:
            raise httpx.ConnectError("out of reach")

    def add(self, survey_id, place, spots=2, floors=None, finished=True, dark=False):
        entries = []
        for n in range(spots):
            images = []
            for k, angle in enumerate((-50, 0, 50)):
                name, data = f"{n * 3 + k:04}.jpg", f"{survey_id} {n} {angle}".encode()
                self.images[survey_id, name] = data
                images.append(
                    {"file": name, "angle": angle, "bytes": len(data), "sha256": sha(data)}
                )
            floor = (floors or [FLOOR] * spots)[n]
            entry = {"spot": n, "floor": floor, "wifi_dbm": -60.0 - n, "dark": dark}
            entries.append({**entry, "images": images})
        record = {
            "format": 1,
            "id": survey_id,
            "place": place,
            "started_at": "2026-12-30T10:00:00",
            "finished_at": "2026-12-30T10:05:00" if finished else None,
            "planned_spots": spots,
            "spots": entries,
        }
        self.records[survey_id] = json.dumps(record, ensure_ascii=False).encode()

    def get_status_sync(self):
        return SimpleNamespace()

    def start_survey_sync(self, plan):
        self.plans.append(plan)
        return active(0)

    def survey_status_sync(self):
        self._call()
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            return step
        return {**IDLE, "stored": [{"id": i} for i in sorted(self.records)]}

    def survey_file_sync(self, survey_id, file=None):
        self._call()
        return self.images[survey_id, file] if file else self.records[survey_id]

    def remove_survey_sync(self, survey_id, sha256):
        self._call()
        if sha(self.records[survey_id]) != sha256:
            raise SurveyError("中身が違うので、消しません")
        del self.records[survey_id]
        self.removed.append(survey_id)


@pytest.fixture
def home(tmp_path):
    store = PlaceStore(tmp_path / "graph.json")
    with store.edit() as graph:
        place = graph.add_place("寝室")
    lines = []
    return SimpleNamespace(
        store=store,
        images=tmp_path / "images",
        place={"id": place.id, "name": "寝室"},
        lines=lines,
        text=lambda: "\n".join(lines),
        fetch=lambda pi: survey.fetch_all(
            pi, store, tmp_path / "images", lines.append, lambda s: None
        ),
        floors=lambda: [f["baseline"] for f in store.load().get("寝室").floors],
    )


ID = "20261230_100000"


def test_a_fetched_room_can_be_checked_later_and_leaves_the_car(home):
    pi = FakePi()
    pi.add(ID, home.place)
    assert home.fetch(pi) == 0
    (visit,) = load_visits(home.images)
    assert (visit.id, visit.place, visit.method) == (ID, home.place["id"], "look")
    assert [(s.spot, s.angle) for s in visit.shots[2:4]] == [(0, 50), (1, -50)]
    assert {k: len(v) for k, v in visit.spots().items()} == {0: 3, 1: 3}
    assert pi.removed == [ID]
    assert home.floors() == [FLOOR]
    assert "-61〜-60dBm" in home.text()


def test_a_drop_while_fetching_keeps_the_record_on_the_car(home):
    # 1: 一覧、2: 記録、3: 1枚目、4〜6: 2枚目が3回とも届かない
    pi = FakePi(drops=(4, 5, 6))
    pi.add(ID, home.place)
    with pytest.raises(survey.Disconnected):
        home.fetch(pi)
    assert pi.removed == [] and load_visits(home.images) == [] and home.floors() == []
    # つながった後に、同じ所へ受け取り直す
    assert home.fetch(pi) == 0
    assert pi.removed == [ID] and len(load_visits(home.images)[0].shots) == 6


def test_one_lost_packet_is_retried(home):
    pi = FakePi(drops=(4,))
    pi.add(ID, home.place)
    assert home.fetch(pi) == 0 and pi.removed == [ID]


def test_a_lost_delete_is_finished_without_saving_twice(home):
    pi = FakePi(drops=(9,))  # 一覧、記録、6枚の次が、消す指示
    pi.add(ID, home.place)
    with pytest.raises(survey.Disconnected):
        home.fetch(pi)
    assert pi.removed == [] and len(load_visits(home.images)) == 1
    assert home.fetch(pi) == 0
    assert pi.removed == [ID] and home.floors() == [FLOOR]


def test_a_broken_picture_is_reported_and_kept_on_the_car(home):
    pi = FakePi()
    pi.add(ID, home.place)
    pi.add("20261230_110000", home.place)
    pi.images[ID, "0003.jpg"] = b"broken"
    assert home.fetch(pi) == 1
    assert pi.removed == ["20261230_110000"]
    assert [v.id for v in load_visits(home.images)] == ["20261230_110000"]
    assert "0003.jpg" in home.text()


def test_a_picture_lost_on_this_pc_stops_the_delete(home):
    pi = FakePi(drops=(9,))
    pi.add(ID, home.place)
    with pytest.raises(survey.Disconnected):
        home.fetch(pi)
    (home.images / ID / "0001.jpg").unlink()
    assert home.fetch(pi) == 1 and pi.removed == []


@pytest.mark.parametrize("survey_id", ["..", "20261230_100000/../x", "notes"])
def test_strange_names_from_the_car_are_not_written(home, survey_id):
    pi = FakePi()
    pi.add(survey_id, home.place)
    assert home.fetch(pi) == 1
    assert pi.removed == [] and not home.images.exists()


def test_strange_picture_names_are_not_written(home):
    pi = FakePi()
    pi.add(ID, home.place)
    pi.records[ID] = pi.records[ID].replace(b"0000.jpg", b"../x.jpg")
    assert home.fetch(pi) == 1 and pi.removed == []


def test_a_room_stopped_before_the_first_spot_is_only_cleared(home):
    pi = FakePi()
    pi.add(ID, home.place, spots=0, finished=False)
    assert home.fetch(pi) == 0
    assert pi.removed == [ID] and load_visits(home.images) == [] and home.floors() == []


@pytest.mark.parametrize(
    "floors, message",
    [([FLOOR, [60, 70, 65]], "場所によって床が違う"), ([None, None], "測れませんでした")],
)
def test_uneven_or_dark_floors_are_not_remembered(home, floors, message):
    pi = FakePi()
    pi.add(ID, home.place, floors=floors)
    assert home.fetch(pi) == 0
    assert home.floors() == [] and message in home.text()


def test_dark_pictures_are_pointed_out(home):
    pi = FakePi()
    pi.add(ID, home.place, dark=True)
    assert home.fetch(pi) == 0 and "2か所は暗くて" in home.text()


def test_pictures_of_a_room_you_do_not_teach_have_no_place(home):
    pi = FakePi()
    pi.add(ID, {"id": None, "name": survey.UNKNOWN_NAME})
    assert home.fetch(pi) == 0
    assert load_visits(home.images)[0].place is None


def test_run_waits_through_the_gap_and_fetches_when_the_car_is_back(home):
    pi = FakePi()
    pi.add(ID, home.place)
    gone = httpx.ConnectTimeout("")
    pi.script = [active(0), gone, gone, active(1, "shooting"), IDLE]
    out = home.lines.append
    assert survey.run(pi, home.store, home.images, PLAN, out, lambda s: None) == 0
    assert pi.plans == [PLAN] and pi.removed == [ID]
    text = home.text()
    assert text.count("車と通信できなくなりました") == 1
    assert text.index("通信できなくなりました") < text.index("またつながりました")
    assert "1/2か所、写しています" in text


PLAN = {
    "places": [{"id": "p001", "name": "寝室"}],
    "spots": 2,
    "start_by": "voice",
    "first_wait_sec": 60,
    "next_wait_sec": 20,
}


def test_run_goes_on_when_the_car_leaves_again_while_fetching(home):
    pi = FakePi(drops=(4, 5, 6))  # 1: 様子、2: 一覧、3: 記録、4〜6: 1枚目
    pi.add(ID, home.place)
    out = home.lines.append
    assert survey.run(pi, home.store, home.images, PLAN, out, lambda s: None) == 0
    assert pi.removed == [ID] and "受け取りの途中で切れました" in home.text()


def main(home, pi, *args):
    files = ["--file", str(home.store.path), "--images", str(home.images)]
    return survey.main([*files, *args], client=pi)


def test_new_rooms_are_added_only_when_asked(home, monkeypatch, capsys):
    monkeypatch.setattr(survey.time, "sleep", lambda s: None)
    pi = FakePi()
    assert main(home, pi, "run", "寝室", "書斎") == 1
    assert "書斎" in capsys.readouterr().err and pi.plans == []
    assert main(home, pi, "run", "寝室", "書斎", "--teach", "--spots", "4") == 0
    (plan,) = pi.plans
    added = home.store.load().get("書斎").id
    assert plan["places"] == [home.place, {"id": added, "name": "書斎"}] and plan["spots"] == 4
    # 運ぶ時間は部屋によって違うので、頼まれなければ人の声を待つ
    assert plan["start_by"] == "voice"
    assert "「始めていいよ」と話しかけて" in capsys.readouterr().out
    assert main(home, pi, "run", "寝室", "--timer") == 0
    assert pi.plans[-1]["start_by"] == "timer"
    assert "60秒後に1か所目を写し" in capsys.readouterr().out
    assert main(home, pi, "run") == 1
    assert main(home, pi, "run", "寝室", "--unknown") == 1


def test_a_finished_command_tells_the_car_that_it_is_done(monkeypatch):
    ended, sent = [], []
    monkeypatch.setattr("src.picarx_client.client.atexit.register", ended.append)
    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: sent.append((url, kwargs)))
    client = PicarxClient.for_command(timeout=2.0)
    assert client.timeout == 2.0 and sent == []
    (goodbye,) = ended
    goodbye()
    ((url, kwargs),) = sent
    assert url == f"{client.base_url}/api/health/goodbye"
    assert kwargs["headers"] == client._headers

    def unreachable(url, **kwargs):
        raise httpx.ConnectError("out of reach")

    monkeypatch.setattr(httpx, "post", unreachable)
    goodbye()  # 届かなくても、コマンドの終わりを邪魔しない


def test_an_unknown_format_is_left_alone():
    raw = json.dumps({"format": 2, "id": ID, "spots": []}).encode()
    with pytest.raises(CollectError, match="形式の版"):
        survey._parse(ID, raw)


@pytest.mark.parametrize(
    "body, message",
    [({"json": {"message": "もう測っています"}}, "もう測っています"), ({}, "HTTP 409")],
)
def test_the_reason_from_the_car_is_shown(body, message):
    client = PicarxClient(base_url="http://pi", api_token="t")
    transport = httpx.MockTransport(lambda request: httpx.Response(409, **body))
    client._sync_client = httpx.Client(transport=transport)
    with pytest.raises(SurveyError, match=message):
        client.start_survey_sync(PLAN)


def test_an_old_server_asks_to_be_replaced():
    client = PicarxClient(base_url="http://pi", api_token="t")
    client._sync_client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(404))
    )
    with pytest.raises(SurveyError, match="入れ替えて"):
        client.survey_status_sync()
