"""Pi の自己診断を、PC が読んで言葉にする所と、余力の計測"""

import httpx

from src.agents.body_context import REASON_TEXT
from src.e2e import pi_headroom
from src.memory.events import summarize_event
from src.models import BlockedStatus, HealthReport, SafetyEvent, SafetyReason


def _event(kind, reason=None):
    return SafetyEvent(id=1, at_unix_ms=0, kind=kind, reason=reason)


def test_every_reason_has_words_and_unknown_ones_do_not_break_the_status():
    assert {r.value for r in SafetyReason} <= set(REASON_TEXT)
    blocked = BlockedStatus.model_validate({"forward": "a_newer_reason", "backward": None})
    assert blocked.forward is SafetyReason.UNKNOWN


def test_health_faults_are_remembered_in_words():
    assert "熱くなりすぎた" in summarize_event(_event("health_fault", "overheated"))
    assert "また走れる" in summarize_event(_event("health_recovered"))
    assert "電池切れが近い" in summarize_event(_event("reflex_stop", "battery_empty"))


class FakeClient:
    def __init__(self, autopilot):
        self.autopilot = autopilot
        self.temps = iter([60.0, 70.0, 65.0, 66.0])

    def get_health_sync(self):
        sample = {"cpu_temp_c": next(self.temps), "cpu_percent": None}
        return HealthReport(sample=sample, warnings=["wifi_weak"])

    def autopilot_status_sync(self):
        return self.autopilot


def _collect(autopilot, seconds=10):
    now = [0.0]

    def sleep(s):
        now[0] += s

    rows = pi_headroom.collect(FakeClient(autopilot), seconds, clock=lambda: now[0], sleep=sleep)
    return pi_headroom.summarize(rows)


def test_headroom_judges_the_loop_only_while_driving():
    driving = {"running": True, "phase": "driving", "cycle_ms": 66.7, "inference_ms": 8.1}
    summary = _collect(driving)
    assert summary["samples"] == 3
    assert summary["values"]["cpu_temp_c"] == {"min": 60, "median": 65, "max": 70, "count": 3}
    assert "cpu_percent" not in summary["values"]
    assert summary["loop_ok"] is True
    assert _collect({**driving, "cycle_ms": 125.0})["loop_ok"] is False
    assert _collect({**driving, "phase": "needs_help"})["loop_ok"] is None
    text = "\n".join(pi_headroom.summary_lines(_collect({"running": False})))
    assert "判定していません" in text and "wifi_weak" in text


def test_headroom_explains_an_old_or_missing_server(capsys):
    class Broken:
        def __init__(self, error):
            self.error = error

        def get_health_sync(self):
            raise self.error

    request = httpx.Request("GET", "http://pi/api/health")
    old = httpx.HTTPStatusError("404", request=request, response=httpx.Response(404))
    assert pi_headroom.main(["--seconds", "0"], Broken(old)) == 1
    assert "古く" in capsys.readouterr().err
    assert pi_headroom.main(["--seconds", "0"], Broken(httpx.ConnectError("x"))) == 1
    assert "つながりません" in capsys.readouterr().err
