"""人が見る地図の絵（src/e2e/mapping/picture.py）"""

import math

import numpy as np
import pytest

from src.e2e.mapping import picture
from src.e2e.mapping.occupancy_grid import OccupancyGridMap


def grid_with(rows, events=()):
    """rows: (時刻, x, y, 向き, 距離 cm, 人の操作か)"""
    grid = OccupancyGridMap()
    grid.track = np.array(rows, dtype=np.float64)
    grid.events = list(events)
    grid.robot_x, grid.robot_y, grid.robot_theta = grid.track[-1, 1:4]
    return grid


def at(view, values, x, y):
    size = view.span / len(values)
    return values[int((view.top - y) / size), int((x - view.left) / size)]


def test_standing_still_counts_as_one_measurement():
    view = picture.survey(grid_with([(i * 0.1, 0, 0, 0, 50, 0) for i in range(30)]))
    assert at(view, view.free, 0.3, 0.0) == 1
    assert at(view, view.hit, 0.5, 0.0) == 1
    assert not view.good.any()
    assert view.shares()["weak"] == 1.0


def test_measurements_that_agree_are_good_and_the_rest_is_unknown():
    rows = [(i, i * 0.1, 0, 0, 80 - i * 10, 0) for i in range(5)]  # x=0.8 の壁へ近づく
    view = picture.survey(grid_with(rows))
    assert at(view, view.objects, 0.8, 0.0) and at(view, view.good, 0.8, 0.0)
    assert at(view, view.good, 0.6, 0.0) and not at(view, view.objects, 0.6, 0.0)
    assert not at(view, view.seen, 0.6, 0.6) and not at(view, view.seen, -0.2, 0.0)


def test_measurements_that_disagree_are_shown():
    rows = [(i, i * 0.1, 0, 0, 80 - i * 10 if i % 2 else 150, 0) for i in range(6)]
    view = picture.survey(grid_with(rows))
    assert at(view, view.conflict, 0.8, 0.0) and not at(view, view.good, 0.8, 0.0)
    assert view.shares()["conflict"] > 0


def test_unknown_distance_is_not_free_space():
    grid = grid_with([(i, i * 0.1, 0, 0, math.nan, 0) for i in range(5)])
    view = picture.survey(grid)
    assert not view.seen.any() and view.shares() is None
    result = picture.panels(grid)
    assert len(result["panels"]) == 1 and result["note"] == picture.NO_DISTANCE


def test_repeated_stops_are_one_mark_and_later_events_are_left_out():
    rows = [(i, i * 0.2, 0, 0, 150, i >= 3) for i in range(6)]
    events = [
        {"t": 1.0, "kind": "obstacle"},
        {"t": 1.1, "kind": "obstacle"},
        {"t": 4.0, "kind": "no_motion"},
        {"t": 60.0, "kind": "cliff"},
    ]
    grid = grid_with(rows, events)
    assert [(m["kind"], m["count"]) for m in picture.marks(grid)] == [
        ("obstacle", 2),
        ("no_motion", 1),
    ]
    view = picture.survey(grid)
    shape = picture.legend(grid, view, picture.SHAPE)
    assert {"auto", "human", "start", "end", "obstacle", "no_motion"} <= set(shape)
    assert "cliff" not in shape and "maybe" not in shape
    # 信頼度マップに描く印はスタックだけなので、凡例もそれだけ
    assert set(picture.legend(grid, view, picture.QUALITY)) & set(picture.MARKS) == {"no_motion"}


def test_legend_sample_is_the_same_mark_as_on_the_map():
    from PIL import Image, ImageDraw

    for kind in picture.MARKS:
        on_map = Image.new("RGBA", (picture.SAMPLE_W * 4, picture.SAMPLE_H * 4))
        center = (picture.SAMPLE_W * 2, picture.SAMPLE_H * 2)
        picture._pin(ImageDraw.Draw(on_map), center, {"kind": kind, "count": 1}, 4)
        expected = on_map.resize((picture.SAMPLE_W * 2, picture.SAMPLE_H * 2), Image.LANCZOS)
        assert np.array_equal(np.asarray(picture.sample(kind)), np.asarray(expected))
    for key in picture.LABELS:
        assert np.asarray(picture.sample(key))[..., 3].any()


@pytest.mark.parametrize("fonts", [picture.FONTS, ()])
def test_poster_is_drawn_with_and_without_a_japanese_font(monkeypatch, fonts):
    monkeypatch.setattr(picture, "FONTS", fonts)
    grid = grid_with([(i, i * 0.1, 0, 0, 80, i > 2) for i in range(5)], [{"t": 2, "kind": "cliff"}])
    assert picture.poster(grid, "地図", 300).width > 600
    assert picture.poster(OccupancyGridMap(), "地図", 300).width < 400


def test_track_is_saved_and_dropped_when_the_map_goes_on(tmp_path):
    grid = grid_with([(i, i * 0.1, 0, 0, 80, 0) for i in range(5)], [{"t": 2, "kind": "cliff"}])
    loaded = OccupancyGridMap.load(grid.save(tmp_path / "a.npz"))
    assert np.array_equal(loaded.track, grid.track) and loaded.events == grid.events
    loaded.update_odometry(50, 0, 100)  # 続きから走ると、記録と地図が合わなくなる
    assert loaded.track is None and loaded.events == []


def test_map_saved_before_the_track_was_added_still_opens(tmp_path):
    path = OccupancyGridMap().save(tmp_path / "old.npz")
    with np.load(path, allow_pickle=False) as data:
        old = {name: data[name] for name in data.files if name != "track"}
    np.savez(path, **old)
    assert OccupancyGridMap.load(path).track is None
