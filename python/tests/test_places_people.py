"""写り込んだ人を見つけて照合から外す（places/people.py と、recognize.extract）"""

import json

import cv2
import httpx
import numpy as np
import pytest

from src.config import settings
from src.e2e.places import people, recognize
from src.e2e.places.graph import PlaceStore
from src.e2e.places.images import CollectError, VisitWriter, load_visits
from src.e2e.places.people import check_visits, draw_sheet, find_people, parse_boxes
from src.e2e.places.recognize import extract

BOX = (0.5, 0.25, 1.0, 1.0)


def jpeg(image):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def noise(seed, height=240, width=320):
    small = np.random.default_rng(seed).integers(0, 255, (height // 8, width // 8, 3), np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


@pytest.fixture
def visit(tmp_path):
    writer = VisitWriter(tmp_path / "images", "p001", "carry")
    for number in range(4):
        writer.add(jpeg(noise(number)), spot=number // 2)
    return writer.finish()


def test_answers_become_shares_of_the_picture():
    text = json.dumps(
        {
            "people": [
                {"part": "hand", "bbox_2d": [500, 250, 1000, 1100]},
                # 足の上には脚があるので、上端まで外す
                {"part": "left foot", "bbox_2d": [100, 600, 300, 900]},
                {"part": "hand", "bbox_2d": [400, 300, 400, 500]},  # 幅がない
            ]
        }
    )
    assert parse_boxes(text) == [BOX, (0.1, 0.0, 0.3, 0.9)]
    assert parse_boxes('{"people": []}') == []


def test_the_person_changes_nothing_in_the_features():
    """人の範囲に何が写っていても、同じ特徴になる"""
    room = noise(1)
    room = cv2.GaussianBlur(room, (0, 0), 1)
    with_person = room.copy()
    trousers = noise(2)[60:, 160:] // 3 + np.uint8([120, 20, 20])  # 青っぽい服
    with_person[60:, 160:] = trousers
    plain, hidden = extract(jpeg(with_person)), extract(jpeg(with_person), [BOX])
    inside = (plain.points[:, 0] > 160) & (plain.points[:, 1] > 60)
    assert inside.sum() > 20
    assert len(hidden.points) > 20
    assert not ((hidden.points[:, 0] > 160) & (hidden.points[:, 1] > 60)).any()
    same = extract(jpeg(room), [BOX])
    assert float(hidden.color @ same.color) > 0.99
    assert float(plain.color @ extract(jpeg(room)).color) < 0.99


def test_a_picture_hidden_by_a_person_is_not_used(visit):
    visit.shots[0].people = [(0.0, 0.0, 0.8, 0.5), (0.0, 0.3, 0.8, 0.9)]  # 重なりは1回だけ数える
    visit.shots[1].people = [(0.0, 0.5, 1.0, 1.0)]
    assert visit.shots[0].people_share() == pytest.approx(0.72, abs=0.02)
    assert [[p.name for p in paths] for paths in visit.spots().values()] == [
        ["0001.jpg"],
        ["0002.jpg", "0003.jpg"],
    ]


def test_each_picture_is_checked_once_and_remembered(visit, tmp_path):
    calls = []

    def find(data):
        calls.append(data)
        return [BOX] if len(calls) == 2 else []

    lines = []
    check_visits([visit], find, lines.append)
    assert len(calls) == 4 and "人が写っていた画像: 1枚" in lines[-1]
    (loaded,) = load_visits(tmp_path / "images")
    assert [bool(s.people) for s in loaded.shots] == [False, True, False, False]
    assert tuple(loaded.shots[1].people[0]) == BOX
    check_visits([loaded], find, lines.append)
    assert len(calls) == 4


def test_a_stopped_check_continues_where_it_ended(visit, tmp_path):
    answers = iter([[], [BOX], httpx.ConnectError("refused")])

    def find(data):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(CollectError, match="Ollama"):
        check_visits([visit], find, lambda _: None)
    (loaded,) = load_visits(tmp_path / "images")
    assert people.unchecked([loaded]) == 2


def test_an_unreadable_answer_is_left_for_the_next_time(visit):
    def find(data):
        raise ValueError("broken")

    lines = []
    check_visits([visit], find, lines.append)
    assert people.unchecked([visit]) == 4 and "調べられなかった画像: 4枚" in lines[-1]


def test_the_picture_stays_on_this_pc():
    requests = []

    def handler(request):
        requests.append(request)
        content = '{"people": [{"part": "hand", "bbox_2d": [500, 250, 1000, 1000]}]}'
        return httpx.Response(200, json={"message": {"content": content}})

    url = settings.ollama_base_url
    with httpx.Client(base_url=url, transport=httpx.MockTransport(handler)) as http:
        assert find_people(b"jpeg", http) == [BOX]
    assert str(requests[0].url).startswith(url)
    with httpx.Client(
        base_url=url, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    ) as http:
        with pytest.raises(ValueError, match="読めません"):
            find_people(b"jpeg", http)


def test_the_sheet_shows_only_pictures_with_people(visit):
    for shot in visit.shots:
        shot.people = []
    assert draw_sheet(visit) is None
    visit.shots[2].people = [BOX]
    assert draw_sheet(visit).shape == (244, 5 * 324, 3)
    assert draw_sheet(visit, only_people=False).shape == (244, 5 * 324, 3)


def test_scoring_goes_on_and_says_so_when_people_cannot_be_checked(tmp_path, monkeypatch, capsys):
    def offline(data, http):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(people, "find_people", offline)
    store = PlaceStore(tmp_path / "graph.json")
    with store.edit() as graph:
        ids = [graph.add_place(name).id for name in ("A", "B")]
    for number, place in enumerate([*ids, *ids]):
        writer = VisitWriter(tmp_path / "new", place, "carry")
        writer.visit.id = f"v{number}"  # 同じ秒に作るので、ID とフォルダを分ける
        writer.add(jpeg(noise(ids.index(place))), 0)
        (tmp_path / "images").mkdir(exist_ok=True)
        writer.finish().folder.rename(tmp_path / "images" / f"v{number}")
    argv = ["--file", str(store.path), "--images", str(tmp_path / "images")]
    assert recognize.main(argv) == 0
    captured = capsys.readouterr()
    assert "Ollama" in captured.err
    assert "人の写り込みを調べていない画像が4枚" in captured.out
