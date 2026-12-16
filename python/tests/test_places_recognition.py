"""場所の認識の試作: 画像の収集（places/images.py）と、正答率の測り方（places/recognize.py）"""

import base64
import functools
import json
import math
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest
import respx

from src.e2e.places import embed, images, people, recognize
from src.e2e.places.graph import PlaceStore
from src.e2e.places.images import (
    CollectError,
    VisitWriter,
    collect_carry,
    collect_look,
    load_visits,
)
from src.e2e.places.recognize import (
    METHODS,
    Answer,
    Guess,
    PlaceRecognizer,
    choose_threshold,
    evaluate,
    extract,
    summarize,
)
from src.picarx_client.client import CameraPanError
from src.vision.look_around import Shot


@pytest.fixture(autouse=True)
def nobody_in_the_pictures(monkeypatch):
    """テストから本物の画像認識（Ollama）を呼ばない"""
    monkeypatch.setattr(people, "find_people", lambda jpeg, http: [])


class FakeDino:
    """区画の平均の色を特徴にする。モデルのファイル（Git に入らない）がなくても試せる"""

    def run(self, names, inputs):
        pixels = inputs["pixel_values"][0]
        side = embed.GRID
        assert pixels.shape == (3, side * 14, side * 14)
        cells = pixels.reshape(3, side, 14, side, 14).mean(axis=(2, 4)).reshape(3, -1).T
        return [np.concatenate([np.zeros((1, 3)), cells]).astype(np.float32)[None]]


@pytest.fixture
def dino(monkeypatch):
    monkeypatch.setattr(embed, "available", lambda: True)
    monkeypatch.setattr(embed, "_session", lambda path: FakeDino())


def jpeg(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return encoded.tobytes()


def make_room(seed):
    """周りをぐるりと写した横長の絵。部屋ごとに物の形と並びが違う"""
    rng = np.random.default_rng(seed)
    room = np.full((300, 1200, 3), rng.integers(120, 200, 3), np.uint8)
    for _ in range(170):
        x, y = int(rng.integers(0, 1200)), int(rng.integers(0, 300))
        w, h = (int(v) for v in rng.integers(8, 70, 2))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(room, (x, y), (x + w, y + h), color, -1)
        else:
            cv2.ellipse(room, (x, y), (w // 2, h // 2), int(rng.integers(180)), 0, 360, color, -1)
    return room


def view(room, angle, rng):
    """`angle` 度の向きを写す。訪問ごとに位置、大きさ、明るさが少し違う"""
    x = 440 + angle * 6 + int(rng.integers(-30, 31))
    scale = rng.uniform(0.9, 1.1)
    matrix = np.float32([[scale, 0, -x * scale], [0, scale, -20]])
    picture = cv2.warpAffine(room, matrix, (320, 240), borderMode=cv2.BORDER_REFLECT)
    picture = picture * rng.uniform(0.7, 1.15) + rng.normal(0, 4, picture.shape)
    return jpeg(np.clip(picture, 0, 255).astype(np.uint8))


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    """3つの部屋を2回ずつ訪ねた画像"""
    root = tmp_path_factory.mktemp("home")
    store = PlaceStore(root / "graph.json")
    with store.edit() as graph:
        ids = [graph.add_place(name).id for name in ("部屋A", "部屋B", "部屋C")]
    rng = np.random.default_rng(1)
    for number, (visit, place) in enumerate((v, p) for v in range(2) for p in ids):
        folder = root / "images" / f"visit{number}"
        folder.mkdir(parents=True)
        shots = []
        for spot in range(2):
            for angle in (-50, 0, 50):
                name = f"{len(shots):04d}.jpg"
                (folder / name).write_bytes(view(make_room(ids.index(place)), angle, rng))
                shots.append({"file": name, "spot": spot, "angle": angle})
        (folder / images.VISIT_FILE).write_text(
            json.dumps(
                {
                    "version": 1,
                    "id": folder.name,
                    "place": place,
                    "method": "look",
                    "started_at": f"2026-12-{10 + visit}T10:00:00",
                    "shots": shots,
                }
            ),
            encoding="utf-8",
        )
    return root


# ---------------------------------------------------------------------- 当て方


@pytest.mark.parametrize("method, least", [("vlad", 0.75), ("match", 0.9)])
def test_rooms_are_told_apart_across_visits(home, method, least):
    visits = load_visits(home / "images")
    features = functools.cache(lambda path: extract(path.read_bytes()))
    answers, seconds = evaluate(visits, method, features)
    result = summarize(answers)
    assert result["questions"] == 12 and result["missing_place_questions"] == 12
    assert result["forced_accuracy"] == 1.0
    # 迷った時は「分からない」と答え、間違った部屋は答えない
    assert result["wrong"] == 0.0 and result["missing_place_wrong"] == 0.0
    assert result["accuracy"] >= least
    assert seconds > 0


def test_the_room_left_out_is_never_the_answer(home):
    visits = load_visits(home / "images")
    references = {v.place: [extract(p.read_bytes()) for p in v.spots()[0]] for v in visits[:3]}
    model = PlaceRecognizer("color").fit(references)
    query = references[visits[0].place]
    assert model.recognize(query).place == visits[0].place
    guess = model.recognize(query, exclude=visits[0].place)
    assert visits[0].place not in guess.scores


def test_pictures_without_features_are_not_similar_to_anything(home):
    visits = load_visits(home / "images")
    references = {v.place: [extract(p.read_bytes()) for p in v.spots()[0]] for v in visits[:3]}
    plain = extract(jpeg(np.full((240, 320, 3), 128, np.uint8)))
    for method in ("vlad", "match"):
        assert PlaceRecognizer(method).fit(references).recognize([plain]).confidence == 0.0


def test_too_few_features_explain_what_to_do():
    plain = extract(jpeg(np.full((240, 320, 3), 128, np.uint8)))
    with pytest.raises(CollectError, match="特徴点が少なすぎます"):
        PlaceRecognizer("vlad").fit({"p001": [plain], "p002": [plain]})


# ---------------------------------------------------------------------- 測り方


def fake_visits(*places):
    return [
        images.Visit(
            id=f"v{n}",
            place=place,
            method="look",
            started_at="2026-12-16T10:00:00",
            shots=[images.ShotRecord(f"v{n}.jpg", 0)],
            folder=images.Path("x"),
        )
        for n, place in enumerate(places)
    ]


def test_the_visit_being_scored_is_never_in_the_references():
    seen = []

    class Recorder:
        def __init__(self, method):
            pass

        def fit(self, references):
            self.references = references
            return self

        def recognize(self, query, exclude=None):
            used = {f for fs in self.references.values() for f in fs}
            seen.append((query[0], used, exclude))
            return Guess("a", 1.0, {})

    visits = fake_visits("a", "a", "b", "b", "c", None)
    answers, _ = evaluate(visits, "color", lambda p: p.name, recognizer=Recorder)
    assert all(query not in used for query, used, _ in seen)
    # 教えない場所の画像は手本にしない
    assert all("v5.jpg" not in used for _, used, _ in seen)
    # 1回しか訪ねていない c と、教えない場所は「分からない」が正しい
    truth = {a.visit: a.truth for a in answers if a.visit in ("v4", "v5")}
    assert truth == {"v4": None, "v5": None}


def answer(confidence, right, truth="a", visit="v"):
    return Answer(visit, 0, truth, truth if right else "z", confidence)


def test_the_threshold_keeps_wrong_answers_rare():
    answers = [answer(0.1 * n, right=n >= 3) for n in range(10)]
    assert choose_threshold(answers, 0.0) == pytest.approx(0.3)
    # 確かさが一番高い答えも間違いなら、何も答えない
    assert choose_threshold([answer(0.5, False)], 0.0) == math.inf
    # 手本にない場所の問いは、数が少なくても別に確かめる
    many = [answer(0.5, True) for _ in range(99)] + [answer(0.4, False, truth=None)]
    assert choose_threshold(many, 0.05) == 0.5


def test_accuracy_is_averaged_over_rooms_and_unknown_is_not_correct():
    answers = [answer(1, True, "a") for _ in range(8)]
    answers += [answer(1, True, "b"), answer(1, False, "b")]
    unsure = answer(0.1, True, "b")
    unsure.threshold = 0.5
    answers += [unsure, answer(1, False, None)]
    result = summarize(answers)
    assert result["accuracy"] == pytest.approx((1 + 1 / 3) / 2)
    assert result["places"]["b"] == {
        "questions": 3,
        "correct": pytest.approx(1 / 3),
        "unknown": pytest.approx(1 / 3),
        "wrong": pytest.approx(1 / 3),
    }
    assert result["missing_place_wrong"] == 1.0
    assert result["forced_accuracy"] == pytest.approx((1 + 2 / 3) / 2)


def test_the_hidden_area_is_left_out_of_the_dino_features(dino):
    image = np.zeros((240, 320, 3), np.uint8)
    image[:, :160] = (255, 0, 0)
    image[:, 160:] = (0, 0, 255)
    everything = extract(jpeg(image), dino=True).patches
    right = extract(jpeg(image), people=[(0.0, 0.0, 0.5, 1.0)], dino=True).patches
    assert len(everything) == 256 and 100 <= len(right) < 128
    # 残るのは右半分（赤）だけ
    assert np.allclose(right, right[0], atol=0.05)
    assert extract(jpeg(image)).patches is None


def test_what_is_in_every_room_does_not_count():
    """どの部屋にも写る床の特徴が大半でも、残りの違いで見分ける"""
    rng = np.random.default_rng(0)

    def unit(values):
        return values / np.linalg.norm(values, axis=-1, keepdims=True)

    floor, *things = unit(rng.normal(size=(3, 16)))
    sift = unit(np.abs(rng.normal(size=(40, 128))))

    def picture(thing):
        patches = np.concatenate([np.tile(floor, (200, 1)), np.tile(thing, (20, 1))])
        patches = np.float32(unit(patches + rng.normal(0, 0.02, patches.shape)))
        color = np.ones(192) / np.sqrt(192)
        return recognize.Features(np.zeros((40, 2)), np.float32(sift), color, patches)

    rooms = {f"p{n}": [picture(thing) for _ in range(3)] for n, thing in enumerate(things)}
    model = PlaceRecognizer("dino").fit(rooms)
    for n, thing in enumerate(things):
        guess = model.recognize([picture(thing)])
        # 床の分を引かなければ、差は 0.01 ほどしかない
        assert guess.place == f"p{n}" and guess.confidence > 0.1


@pytest.mark.skipif(not embed.available(), reason="DINOv2 のモデルは Git に入れない")
@pytest.mark.parametrize("method", recognize.DINO_METHODS)
def test_the_real_dino_model_tells_rooms_apart(home, method):
    visits = load_visits(home / "images")
    features = functools.cache(lambda path: extract(path.read_bytes(), dino=True))
    answers, _ = evaluate(visits, method, features)
    result = summarize(answers)
    assert result["forced_accuracy"] >= 0.9 and result["wrong"] == 0.0


def test_without_the_model_the_other_methods_are_still_measured(
    home, capsys, monkeypatch, tmp_path
):
    monkeypatch.setattr(embed, "MODEL_FILE", tmp_path / "none.onnx")
    argv = ["--file", str(home / "graph.json"), "--images", str(home / "images")]
    assert recognize.main(argv) == 0
    text = capsys.readouterr().out
    assert "match" in text and "dino_vlad" not in text
    assert embed.MODEL_URL in text
    assert recognize.main([*argv, "--method", "dino"]) == 1
    assert embed.MODEL_URL in capsys.readouterr().err


def test_the_command_reports_every_method(home, tmp_path, capsys, dino):
    out = tmp_path / "result.json"
    argv = ["--file", str(home / "graph.json"), "--images", str(home / "images")]
    assert recognize.main([*argv, "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "部屋A" in text and "90%" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert set(saved["methods"]) == set(METHODS)
    assert "部屋" not in json.dumps(saved, ensure_ascii=False)


def test_the_command_explains_what_is_missing(tmp_path, capsys):
    argv = ["--file", str(tmp_path / "g.json"), "--images", str(tmp_path / "none")]
    assert recognize.main(argv) == 1
    assert "2回以上" in capsys.readouterr().err


# ---------------------------------------------------------------------- 集め方


def test_look_saves_one_question_per_spot(tmp_path, capsys):
    replies = iter(["", "", "", "q"])
    results = iter([CameraPanError("走行中です"), None, None])

    async def look(client):
        error = next(results)
        if error:
            raise error
        return [Shot(a, base64.b64encode(b"x%d" % a).decode()) for a in (-50, 0, 50)]

    writer = VisitWriter(tmp_path, "p001", "look")
    collect_look(None, writer, ask=lambda _: next(replies), look=look)
    writer.finish()
    assert "走行中です" in capsys.readouterr().out
    (visit,) = load_visits(tmp_path)
    assert visit.place == "p001"
    assert {k: len(v) for k, v in visit.spots().items()} == {0: 3, 1: 3}
    assert visit.spots()[0][0].read_bytes() == b"x-50"


class Stream:
    """0.1秒ごとに1枚。1秒ごとの最後の1枚だけぶれていない"""

    last_error = "接続できません"

    def __init__(self, frames=True):
        self.now = 0.0
        self.frames = frames
        noise = np.random.default_rng(0).integers(0, 255, (60, 80, 3), np.uint8)
        self.sharp, self.blurred = jpeg(noise), jpeg(cv2.blur(noise, (9, 9)))

    def clock(self):
        return self.now

    def wait_for_frame(self, after_seq=0, timeout=0.5):
        self.now = round(self.now + 0.1, 3)
        if not self.frames:
            return None
        sharp = round(self.now * 10) % 10 == 9
        return SimpleNamespace(jpeg=self.sharp if sharp else self.blurred, seq=after_seq + 1)


def test_carry_keeps_the_sharpest_picture_of_each_second(tmp_path):
    stream = Stream()
    writer = VisitWriter(tmp_path, "p001", "carry")
    collect_carry(stream, writer, seconds=12, clock=stream.clock)
    visit = writer.finish()
    paths = [p for ps in visit.spots().values() for p in ps]
    assert len(paths) == 12
    assert all(p.read_bytes() == stream.sharp for p in paths)
    assert [len(ps) for ps in visit.spots().values()] == [5, 5, 2]


def test_carry_without_pictures_stops_and_saves_nothing(tmp_path):
    stream = Stream(frames=False)
    writer = VisitWriter(tmp_path, "p001", "carry")
    with pytest.raises(CollectError, match="接続できません"):
        collect_carry(stream, writer, seconds=30, clock=stream.clock)
    assert writer.finish() is None
    assert list(tmp_path.iterdir()) == []


def test_an_unfinished_visit_is_not_read(tmp_path):
    VisitWriter(tmp_path, "p001", "look").add(b"x", 0)
    assert load_visits(tmp_path) == []


def test_collecting_needs_a_taught_place(tmp_path, capsys):
    argv = ["--file", str(tmp_path / "g.json"), "--images", str(tmp_path / "images")]
    assert images.main([*argv, "look", "キッチン"]) == 1
    assert "まだありません" in capsys.readouterr().err
    assert images.main([*argv, "look"]) == 1
    assert images.main([*argv, "look", "キッチン", "--unknown"]) == 1
    assert not (tmp_path / "images").exists()


@respx.mock
def test_collecting_explains_that_the_robot_cannot_be_reached(tmp_path, capsys):
    respx.get(url__regex=r".*/api/status").mock(side_effect=httpx.ConnectTimeout("timed out"))
    argv = ["--file", str(tmp_path / "g.json"), "--images", str(tmp_path / "images")]
    assert images.main([*argv, "carry", "--unknown"]) == 1
    error = capsys.readouterr().err
    assert "つながりません" in error and "pi_server start" in error
    assert not (tmp_path / "images").exists()


def test_visits_of_removed_places_are_listed_but_not_used(home):
    graph = PlaceStore(home / "graph.json").load()
    visits = load_visits(home / "images")
    graph.remove_place("部屋A")
    assert "消した場所" in images.format_visits(visits, graph)
    assert len(recognize.usable_visits(visits, graph)) == 4
