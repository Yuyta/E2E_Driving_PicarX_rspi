"""事実の層: Control Center の画面と会話の窓口が、同じ所から同じ値を取る"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from src.e2e.registry import lineage
from src.facts.attention import attention
from src.facts.body import read_body, recent_stop_reasons
from src.facts.learning import SIDES, learning_facts
from src.facts.overview import Overview
from src.models import SafetyEvent


def test_sides_are_the_same_as_the_gate():
    from src.e2e.evaluation.gate import EXPECTATIONS

    assert SIDES == EXPECTATIONS


def test_overview_is_the_control_center_catalog(tmp_path):
    from src.gui.web.server import App

    app = App(base=tmp_path)
    expected = lineage.default_catalog(tmp_path)
    for catalog in (app.catalog(), Overview(tmp_path).read()):
        assert {**expected, "generated_at": "", "alerts": [], "backup": None} == {
            **catalog,
            "generated_at": "",
            "alerts": [],
        }
    assert learning_facts(app.catalog()) == learning_facts(expected)


def test_overview_is_read_again_when_asked(tmp_path):
    overview = Overview(tmp_path, max_age=60.0)
    empty = lineage.default_catalog(tmp_path)
    catalogs = [{**empty, "n": n} for n in (1, 2, 3)]
    with patch.object(lineage, "default_catalog", side_effect=catalogs):
        assert overview.read()["n"] == overview.read()["n"] == 1
        assert overview.read(fresh=True)["n"] == 2
        overview.forget()
        assert overview.read()["n"] == 3


async def test_body_keeps_what_could_be_read():
    client = MagicMock()
    client.get_status = AsyncMock(side_effect=httpx.ConnectError("down"))
    client.get_events = AsyncMock(side_effect=httpx.ConnectError("down"))
    assert (await read_body(client)).status is None

    client.get_status = AsyncMock(return_value="status")
    assert await read_body(client) == ("status", ())


def test_recent_stops_are_dangers_only():
    def event(number, reason, kind="reflex_stop"):
        return SafetyEvent(id=number, at_unix_ms=number, kind=kind, reason=reason)

    events = [event(1, "cliff"), event(2, "ttl_expired"), event(3, "obstacle")]
    events += [event(4, "obstacle", kind="emergency_stop"), event(5, "cliff"), event(6, "obstacle")]
    assert recent_stop_reasons(events) == ["obstacle", "cliff", "obstacle"]


def test_attention_starts_with_errors_and_says_what_to_do():
    sessions = [{"session_id": f"s{i}"} for i in range(5)]
    field = {"body_mismatch": 0, "fingerprint_mismatch": 0}
    checks = [
        {"level": "warn", "message": "注意の文"},
        {"level": "error", "message": "誤りの文"},
        {"level": "ok", "message": "よい"},
    ]
    model = {
        "version": "v1",
        "checks": checks,
        "field": field,
        "stage": "candidate",
        "usable": False,
    }
    summary = {
        "incomplete_sessions": sessions,
        "unused_sessions": [],
        "body_error": None,
        "deployed": {"version": None},
        "last_pi_run": None,
    }
    known = {"bodies": [{"id": "b1"}], "backup": {"at": "2099-01-01T00:00:00+0900"}}
    alerts = attention({"models": [model], "summary": summary, **known})

    # 同じモデルの注意は1件にまとめ、することを文に、理由を details に入れる
    assert [(a["level"], a["action"]) for a in alerts] == [
        ("error", "採否を決める"),
        ("info", "データを見る"),
    ]
    assert alerts[0]["text"] == "v1 を採用するか、まだ決めていません"
    assert alerts[0]["details"] == ["誤りの文", "注意の文"]
    assert alerts[1]["details"] == ["s0, s1, s2 ほか 2 件"]
    assert all(a["href"].startswith("#/") for a in alerts)

    def about(stage, deployed=None, usable=False, checks=()):
        changed = {**model, "stage": stage, "usable": usable, "checks": checks}
        now = {**summary, "incomplete_sessions": [], "deployed": {"version": deployed}}
        return [
            (a["level"], a["text"])
            for a in attention({"models": [changed], "summary": now, **known})
        ]

    assert about("candidate", "v1") == [
        ("warn", "Pi で使用中の v1 を採用するか、まだ決めていません")
    ]
    assert about("approved", "v1", usable=True) == []
    # 使わないと決めたモデルの注意は出さない。使用中なら知らせる
    assert about("rejected", checks=checks) == []
    assert about("rejected", "v1") == [("warn", "Pi で使用中の v1 は「有効」ではありません")]
    assert about("approved", "v9") == [("warn", "Pi で使用中の v9 の記録が、この PC にありません")]
