"""場所ごとの床の基準の試験。Pi の判断は変えず、違う床を知らせるだけであることを確かめる"""

from types import SimpleNamespace

import pytest

from src.e2e.places import floor
from src.e2e.places.graph import PlaceError, PlaceStore

BRIGHT = [1007, 1006, 991]
BRIGHT_OTHER_DAY = [1178, 1175, 1240]
RUG = [240, 250, 230]


@pytest.fixture
def store(tmp_path):
    store = PlaceStore(tmp_path / "graph.json")
    with store.edit() as graph:
        graph.add_place("リビング")
    return store


class FakePi:
    def __init__(self, baseline):
        self.baseline = baseline
        self.calibrated = 0

    def calibrate_floor_sync(self):
        self.calibrated += 1
        return True

    def get_status_sync(self):
        calibration = SimpleNamespace(baseline=self.baseline) if self.baseline else None
        return SimpleNamespace(cliff=SimpleNamespace(calibration=calibration))


def floors(store):
    return [f["baseline"] for f in store.load().get("リビング").floors]


def test_first_and_usual_floor_are_remembered_across_restarts(store):
    assert floor.check_floor(store, "リビング", BRIGHT).kind == floor.FIRST
    assert floor.check_floor(store, "リビング", BRIGHT_OTHER_DAY).kind == floor.SAME
    assert floors(PlaceStore(store.path)) == [BRIGHT, BRIGHT_OTHER_DAY]


def test_darker_floor_warns_and_is_not_mixed_in(store):
    floor.check_floor(store, "リビング", BRIGHT)
    result = floor.check_floor(store, "リビング", RUG)
    assert result.kind == floor.DIFFERENT and result.darker
    assert "遅れる" in result.text("リビング")
    assert floors(store) == [BRIGHT]


def test_one_dark_sensor_is_enough_to_differ(store):
    # 右だけコードの上に乗った時（2026-11-15 の実機で起きた形）
    floor.check_floor(store, "リビング", BRIGHT)
    assert floor.check_floor(store, "リビング", [1007, 1006, 420]).kind == floor.DIFFERENT


def test_brighter_floor_differs_without_the_cliff_warning(store):
    floor.check_floor(store, "リビング", RUG)
    result = floor.check_floor(store, "リビング", BRIGHT)
    assert result.kind == floor.DIFFERENT and not result.darker


def test_accepted_second_floor_becomes_usual(store):
    floor.check_floor(store, "リビング", BRIGHT)
    floor.check_floor(store, "リビング", RUG, accept=True)
    assert floor.check_floor(store, "リビング", RUG).kind == floor.SAME
    assert floor.check_floor(store, "リビング", BRIGHT).kind == floor.SAME


def test_history_is_limited(store):
    for _ in range(floor.MAX_FLOORS + 5):
        floor.check_floor(store, "リビング", BRIGHT)
    assert len(floors(store)) == floor.MAX_FLOORS


def test_unknown_place_is_refused_before_touching_the_car(store, capsys):
    pi = FakePi(BRIGHT)
    assert floor.main(["--file", str(store.path), "check", "月"], client=pi) == 1
    assert pi.calibrated == 0
    with pytest.raises(PlaceError):
        floor.check_floor(store, "月", BRIGHT)


def test_command_reports_a_different_floor(store, capsys):
    path = ["--file", str(store.path)]
    assert floor.main([*path, "check", "リビング"], client=FakePi(BRIGHT)) == 0
    assert floor.main([*path, "check", "リビング"], client=FakePi(RUG)) == 2
    assert "覚えていません" in capsys.readouterr().out
    assert floor.main([*path, "forget", "リビング"]) == 0
    assert floors(store) == []


def test_command_fails_without_a_calibration(store):
    assert floor.main(["--file", str(store.path), "check", "リビング"], client=FakePi(None)) == 1
