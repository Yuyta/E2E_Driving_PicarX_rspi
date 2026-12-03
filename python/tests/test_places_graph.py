import json

import pytest

from src.e2e.places import graph as places
from src.e2e.places.graph import PlaceError, PlaceGraph, PlaceStore, normalize_name


def home() -> PlaceGraph:
    """リビング - 廊下 - キッチン、廊下 - 浴室（立ち入らない）、リビング - 和室 - キッチン"""
    g = PlaceGraph()
    g.add_place("リビング")
    g.add_place("廊下")
    g.add_place("キッチン", aliases=["台所"])
    g.add_place("浴室", no_go=True)
    g.add_place("和室")
    g.connect("リビング", "廊下", intent="left", back_intent="right")
    g.connect("廊下", "キッチン", intent="right")
    g.connect("廊下", "浴室")
    g.connect("リビング", "和室")
    g.connect("和室", "キッチン")
    return g


def names(g, steps):
    return [g.places[s.place].name for s in steps] + (
        [g.places[steps[-1].next_place].name] if steps else []
    )


# ----------------------------------------------------------------------------- 名前


def test_names_ignore_width_case_spaces_and_room_suffix():
    assert normalize_name("ｷｯﾁﾝ") == normalize_name("キッチン")
    assert normalize_name("Living Room") == normalize_name("livingroom")
    assert normalize_name("キッチンの部屋") == normalize_name("キッチン")
    assert normalize_name("部屋") == "部屋"  # 名前が消えてしまう時は外さない


def test_find_by_name_alias_or_id():
    g = home()
    kitchen = g.get("キッチン")
    assert g.find("台所") is kitchen
    assert g.find(kitchen.id) is kitchen
    assert g.find("ｷｯﾁﾝの部屋") is kitchen
    assert g.find("書斎") is None
    with pytest.raises(PlaceError, match="書斎"):
        g.get("書斎")


@pytest.mark.parametrize("name", ["キッチン", "台所", "ｷｯﾁﾝ"])
def test_names_and_aliases_cannot_be_reused(name):
    g = home()
    with pytest.raises(PlaceError, match="もう"):
        g.add_place(name)
    with pytest.raises(PlaceError):
        g.add_alias("リビング", name)


@pytest.mark.parametrize("name", ["", "   ", "a" * 41, "二行\n目"])
def test_bad_names_are_refused(name):
    with pytest.raises(PlaceError):
        PlaceGraph().add_place(name)


def test_rename_keeps_the_id_and_links():
    g = home()
    kitchen = g.get("キッチン")
    g.update_place("キッチン", name="台所")  # 別名を正式な名前にする
    assert kitchen.name == "台所" and kitchen.aliases == []
    assert g.get("台所").id == kitchen.id
    assert [p.name for p in g.neighbors("台所")] == ["廊下", "和室"]


def test_removing_a_place_removes_its_links_and_last_place():
    g = home()
    g.set_last_place("廊下")
    g.remove_place("廊下")
    assert g.find("廊下") is None and g.last_place is None
    assert [p.name for p in g.neighbors("リビング")] == ["和室"]


# ----------------------------------------------------------------------------- つながりと道筋


def test_route_uses_the_intent_for_each_direction():
    g = home()
    g.disconnect("リビング", "和室")
    steps = g.route("リビング", "台所")
    assert names(g, steps) == ["リビング", "廊下", "キッチン"]
    assert [s.intent for s in steps] == ["left", "right"]
    back = g.route("キッチン", "リビング")
    assert [s.intent for s in back] == ["any", "right"]
    assert g.describe_route(steps) == "リビング →（左）→ 廊下 →（右）→ キッチン"


def test_route_never_goes_through_or_to_a_no_go_place():
    g = PlaceGraph()
    for name in ("A", "浴室", "B"):
        g.add_place(name)
    g.update_place("浴室", no_go=True)
    g.connect("A", "浴室")
    g.connect("浴室", "B")
    with pytest.raises(PlaceError, match="道筋がありません"):
        g.route("A", "B")
    with pytest.raises(PlaceError, match="立ち入らない"):
        g.route("A", "浴室")


def test_route_prefers_links_that_worked_before():
    g = home()
    # リビングからキッチンへは、廊下経由も和室経由も2歩
    for _ in range(3):
        g.record_traversal("リビング", "和室", ok=False)
    g.record_traversal("リビング", "廊下")
    assert names(g, g.route("リビング", "キッチン"))[1] == "廊下"
    for _ in range(5):
        g.record_traversal("リビング", "和室")
    assert names(g, g.route("リビング", "キッチン"))[1] == "和室"


def test_route_to_the_same_place_is_empty():
    g = home()
    assert g.route("リビング", "リビング") == []
    assert g.describe_route([]) == "もうそこにいます"


def test_connect_twice_changes_only_the_intent():
    g = home()
    g.record_traversal("リビング", "廊下")
    g.connect("廊下", "リビング", intent="left")
    link = g.link("リビング", "廊下")
    assert len(g.links) == 5
    assert link.passage(g.get("廊下").id).intent == "left"
    assert link.passage(g.get("リビング").id).intent == "left"  # 反対の向きはそのまま
    assert link.passage(g.get("リビング").id).traversals == 1


def test_bad_links_are_refused():
    g = home()
    with pytest.raises(PlaceError):
        g.connect("リビング", "リビング")
    with pytest.raises(PlaceError):
        g.connect("リビング", "廊下", intent="up")
    with pytest.raises(PlaceError):
        g.record_traversal("リビング", "キッチン")  # つながっていない


# ----------------------------------------------------------------------------- 保存


def test_save_and_load_keep_everything(tmp_path):
    g = home()
    g.update_place("和室", level=1, note="畳", map_xy=(1.5, -0.25))
    g.record_traversal("リビング", "廊下")
    g.set_last_place("キッチン")
    store = PlaceStore(tmp_path / "places" / "graph.json")
    path = store.save(g)
    assert [p.name for p in path.parent.iterdir()] == ["graph.json"]  # 作業用のファイルを残さない

    loaded = store.load()
    assert loaded.to_dict() == g.to_dict()
    assert loaded.get("和室").map_xy == (1.5, -0.25)
    assert loaded.get("台所").name == "キッチン"
    # ID は使い回さない
    assert loaded.add_place("書斎").id == "p006"


def test_missing_file_is_an_empty_graph(tmp_path):
    graph = PlaceStore(tmp_path / "none.json").load()
    assert graph.places == {} and graph.links == []


def test_unknown_version_and_broken_links_are_refused(tmp_path):
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(PlaceError, match="版"):
        PlaceStore(path).load()
    data = home().to_dict()
    data["links"].append({"a": "p001", "b": "p999"})
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PlaceError, match="知らない場所"):
        PlaceStore(path).load()


def test_fields_from_a_newer_version_are_ignored():
    data = home().to_dict()
    data["places"][0]["future_field"] = 1
    data["links"][0]["a_to_b"]["future_field"] = 2
    assert PlaceGraph.from_dict(data).get("リビング").name == "リビング"


# ----------------------------------------------------------------------------- コマンド


def test_command_line_builds_and_routes(tmp_path, capsys):
    f = str(tmp_path / "graph.json")
    for argv in (
        ["add", "リビング"],
        ["add", "キッチン", "--alias", "台所"],
        ["connect", "リビング", "キッチン", "--intent", "left", "--back", "right"],
        ["add", "浴室", "--no_go"],
    ):
        assert places.main(["--file", f, *argv]) == 0
    capsys.readouterr()
    assert places.main(["--file", f, "route", "リビング", "台所"]) == 0
    assert "リビング →（左）→ キッチン" in capsys.readouterr().out
    assert places.main(["--file", f, "route", "リビング", "浴室"]) == 1
    assert "立ち入らない" in capsys.readouterr().err
    assert places.main(["--file", f, "add", "台所"]) == 1  # 失敗した操作は保存しない
    assert len(PlaceStore(f).load().places) == 3
