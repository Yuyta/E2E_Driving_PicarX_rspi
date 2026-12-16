"""車を手で持って1周ずつ写す進行と判定（places/laps.py）と、その画面（places/carry_gui.py）"""

import json
import os
import time
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src.e2e.places import carry_gui  # noqa: E402
from src.e2e.places.graph import PlaceStore  # noqa: E402
from src.e2e.places.images import VisitWriter, load_visits  # noqa: E402
from src.e2e.places.laps import LAP_SEC, MOVE_SEC, LapSession  # noqa: E402

FPS = 15
PX_PER_DEG = 6  # 320px で水平画角 約53.5°
AROUND = 360 * PX_PER_DEG


def make_panorama(shapes=420):
    """部屋をぐるりと1周した絵。右端と左端はつながっている"""
    rng = np.random.default_rng(5)
    room = np.full((240, AROUND, 3), 170, np.uint8)
    for _ in range(shapes):
        x, y = int(rng.integers(0, AROUND)), int(rng.integers(0, 240))
        w, h = (int(v) for v in rng.integers(8, 60, 2))
        cv2.rectangle(room, (x, y), (x + w, y + h), tuple(int(c) for c in rng.integers(0, 255, 3)))
        cv2.circle(room, (x, y), w // 4, tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return np.concatenate([room, room[:, :320]], axis=1)


ROOM = make_panorama()
PLAIN = make_panorama(shapes=0)


def facing(angle, room=ROOM):
    x = round(angle * PX_PER_DEG) % AROUND
    ok, encoded = cv2.imencode(".jpg", room[:, x : x + 320], [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return encoded.tobytes()


class Carrier:
    """車を持つ人。合図で回し始め、合図で止まる。speeds は1周ごとの速さ（度/秒）"""

    def __init__(self, folder, speeds, laps, room=ROOM):
        self.now = 50.0
        self.cues = []
        self.speeds = iter(speeds)
        self.room = room
        self.angle = self.speed = 0.0
        self.camera_on = True
        self.writer = VisitWriter(folder, "p001", "carry")
        self.session = LapSession(self.writer, laps, self.cue, clock=lambda: self.now)

    def cue(self, kind, text):
        self.cues.append((kind, round(self.now, 1), text))
        if kind == "start":
            self.speed = next(self.speeds)
        elif kind in ("good", "redo", "done"):
            self.speed = 0.0

    def run(self, seconds=400.0):
        end = self.now + seconds
        while self.session.state != LapSession.DONE and self.now < end:
            self.now += 1 / FPS
            self.angle += self.speed / FPS
            if self.camera_on:
                self.session.on_frame(facing(self.angle, self.room))
            self.session.tick()
        return self.session.results

    def kinds(self):
        return [kind for kind, _, _ in self.cues]


def test_two_good_laps_are_cued_and_saved(tmp_path):
    person = Carrier(tmp_path, [24.0, -24.0], laps=2)  # どちら向きに回してもよい
    results = person.run()
    assert [r.ok for r in results] == [True, True]
    assert all(r.turned_deg == pytest.approx(360, abs=40) for r in results)
    lap = ["ready", "start", "half"]
    assert person.kinds() == ["move", *lap, "good", *lap, "done"]
    times = {kind: at for kind, at, _ in person.cues[:5]}
    assert times["start"] == pytest.approx(50 + MOVE_SEC, abs=0.2)
    assert times["half"] - times["start"] == pytest.approx(LAP_SEC / 2, abs=0.2)
    assert times["good"] - times["start"] == pytest.approx(LAP_SEC, abs=0.2)
    person.writer.finish()
    (visit,) = load_visits(tmp_path)
    # 1周は5秒ずつの3問。2周目の問いは1周目と混ざらない
    assert [len(p) for p in visit.spots().values()] == [5] * 6
    # 写した向きも残る。正が右回りで、周ごとに0から数え直す
    for shots, direction in ((visit.shots[:15], 1), (visit.shots[15:], -1)):
        turned = [s.turned * direction for s in shots if s.turned is not None]
        assert len(turned) >= 13 and turned == sorted(turned)
        assert turned[-1] == pytest.approx(350, abs=45)


@pytest.mark.parametrize("speed, reason", [(9.0, "回り足りません"), (48.0, "速すぎます")])
def test_a_bad_lap_is_repeated_and_not_saved(tmp_path, speed, reason):
    person = Carrier(tmp_path, [speed, 24.0], laps=1)
    results = person.run()
    assert [(r.spot, r.ok) for r in results] == [(0, False), (0, True)]
    assert reason in results[0].title
    redo = next(text for kind, _, text in person.cues if kind == "redo")
    assert reason in redo and "もう一度" in redo
    assert len(person.writer.finish().shots) == 15


def test_a_lap_that_never_fits_is_kept_with_a_mark(tmp_path):
    person = Carrier(tmp_path, [9.0] * 3, laps=1)
    results = person.run()
    assert [r.ok for r in results] == [False, False, True]
    assert results[-1].title == "確認が必要"


def test_a_plain_room_is_kept_because_the_room_is_the_reason(tmp_path):
    (result,) = Carrier(tmp_path, [24.0], laps=1, room=PLAIN).run()
    assert result.ok and result.turned_deg is None
    assert "模様が少なめ" in result.title


def test_the_lap_waits_until_the_camera_is_connected(tmp_path):
    person = Carrier(tmp_path, [24.0], laps=1)
    person.camera_on = False
    person.run(seconds=40)
    assert person.session.waiting_camera
    assert "start" not in person.kinds()
    person.camera_on = True
    assert [r.ok for r in person.run()] == [True]


def test_a_lap_with_a_lost_camera_is_repeated(tmp_path):
    person = Carrier(tmp_path, [24.0, 24.0], laps=1)
    person.run(seconds=MOVE_SEC + 5)
    person.camera_on = False
    person.run(seconds=11)
    person.camera_on = True
    results = person.run()
    assert [r.ok for r in results] == [False, True]
    assert "途切れました" in results[0].title


# ---------------------------------------------------------------------- 画面


class FakeClient:
    """カメラは1周分の映像を、声は送られた文を返す"""

    def __init__(self):
        self.spoken = []
        self.seq = 0
        self.frames = True
        self.voice_error = False
        self.stopped = False

    def open_camera_stream(self):
        return self

    def start(self):
        return self

    def stop(self):
        self.stopped = True

    def wait_for_frame(self, after_seq=0, timeout=0.5):
        if not self.frames:
            return None
        self.seq += 1
        return SimpleNamespace(jpeg=facing(self.seq * 2), seq=self.seq)

    async def speak(self, text):
        if self.voice_error:
            raise httpx.ConnectError("no speaker")
        self.spoken.append(text)
        return True


@pytest.fixture
def window(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    beeps = []
    monkeypatch.setattr(carry_gui, "beep", beeps.append)
    store = PlaceStore(tmp_path / "graph.json")
    with store.edit() as graph:
        graph.add_place("リビング")
    win = carry_gui.CarryWindow("リビング", FakeClient(), store, tmp_path / "images")
    win.timer.stop()  # 時間はテストが進める
    win.beeps = beeps
    yield win
    win.close()
    win.deleteLater()
    QApplication.processEvents()


def wait_until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def run_session(window, clock, until=lambda session: False):
    """`until` になるか終わるまで、時計を進めながら画面を更新する"""
    while window.session is not None and not until(window.session):
        clock["now"] += 1 / FPS
        window._poll()


def test_the_window_shows_each_lap_and_saves_the_visit(window, tmp_path):
    window.spin.setValue(1)
    window._toggle()
    assert not window.combo.isEnabled()
    clock = {"now": 0.0}
    window.session._clock = lambda: clock["now"]
    window.session._until = MOVE_SEC
    run_session(window, clock, lambda s: s.state == s.LAP and s.remaining() < 5)
    assert "回してください" in window.lbl_phase.text()
    assert window.cards[0].state.text() == "写しています"
    assert window.bar_time.value() > 90 and window.bar_turn.value() > 180
    run_session(window, clock)
    assert window.cards[0].state.text() == "OK"
    assert "全部できました" in window.lbl_phase.text()
    (visit,) = load_visits(tmp_path / "images")
    assert visit.place == "p001" and len(visit.shots) == 15
    assert "これまで 1回" in window.lbl_history.text() and "別の日" in window.lbl_history.text()
    wait_until(lambda: len(window.client.spoken) == 5 and len(window.beeps) == 4)
    assert window.client.spoken[2] == "回してください。"
    assert window.combo.isEnabled()


def test_ending_before_the_first_lap_saves_nothing(window, tmp_path):
    window._toggle()
    window._toggle()
    window._show_phase()
    assert "保存なし" in window.lbl_phase.text()
    assert list((tmp_path / "images").iterdir()) == []


def test_a_new_room_is_registered_only_after_asking(window, monkeypatch):
    answers = iter([QMessageBox.No, QMessageBox.Yes])
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: next(answers))
    window.combo.setEditText("書斎")
    assert "新しい部屋" in window.lbl_history.text()
    window._toggle()
    assert window.session is None and window.store.load().find("書斎") is None
    window._toggle()
    assert window.session.writer.visit.place == window.store.load().get("書斎").id


def test_the_window_tells_when_the_camera_or_the_voice_is_missing(window):
    window._poll()
    assert window.lbl_camera.text() == "カメラ OK"
    window.client.voice_error = True
    window._cue("half", "半分。")
    wait_until(lambda: window.voice.failed)
    window._poll()
    assert "車の声が出ません" in window.lbl_camera.text()
    window.client.frames = False
    window._last_frame = float("-inf")
    window._poll()
    assert "つながっていません" in window.lbl_camera.text()


def test_a_broken_place_file_is_explained(window, monkeypatch):
    window.store.path.write_text(json.dumps({"version": 99}), encoding="utf-8")
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append(a[-1]))
    window._toggle()
    assert window.session is None and "読めません" in shown[0]
