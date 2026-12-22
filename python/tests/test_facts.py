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
        assert {**expected, "generated_at": "", "alerts": []} == {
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
    model = {"version": "v1", "checks": checks, "field": field, "stage": "candidate"}
    summary = {
        "incomplete_sessions": sessions,
        "unused_sessions": [],
        "body_error": None,
        "deployed": {"version": None},
        "last_pi_run": None,
    }
    alerts = attention({"models": [model], "summary": summary, "bodies": [{"id": "b1"}]})

    assert [a["level"] for a in alerts] == ["error", "warn", "warn", "info"]
    assert all(a["action"] and a["href"].startswith("#/") for a in alerts)
    assert any(a["text"].endswith("5 件: s0, s1, s2 ほか 2 件") for a in alerts)
