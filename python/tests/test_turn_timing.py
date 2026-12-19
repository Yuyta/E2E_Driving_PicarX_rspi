import json
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.metrics import turn_timing
from src.metrics.turn_report import intent_table, load, summarize
from src.metrics.turn_timing import (
    ACK_AUDIO,
    REPLY_AUDIO,
    REPLY_READY,
    TIMINGS_ENV,
    TurnTiming,
    save,
    timings_path,
)
from src.voice.listener import Transcript
from src.voice.speaker import Speaker
from tests.test_gui_emergency_stop import (  # noqa: F401
    FakeRecorder,
    FakeTranscriber,
    send_chat,
    wait_until,
    window,
)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_marks_are_seconds_from_the_end_of_input_and_only_the_first_counts():
    clock = Clock()
    timing = TurnTiming("text", clock=clock)
    clock.now = 101.2
    timing.mark(REPLY_READY)
    clock.now = 101.9
    timing.mark(REPLY_AUDIO)
    clock.now = 105.0
    timing.mark(REPLY_AUDIO)

    record = timing.record()
    assert record["reply_ready_sec"] == 1.2
    assert record["reply_audio_sec"] == pytest.approx(1.9)
    assert record["first_audio_sec"] == pytest.approx(1.9)
    assert "返事の作成 1.2秒" in timing.summary()


def test_acknowledgement_counts_as_the_first_audio():
    clock = Clock()
    timing = TurnTiming("voice", stt_sec=2.4, clock=clock)
    clock.now = 102.6
    timing.mark(ACK_AUDIO)
    clock.now = 112.0
    timing.mark(REPLY_AUDIO)
    assert timing.first_audio() == pytest.approx(2.6)
    assert timing.summary().startswith("文字起こし 2.4秒、相づち 2.6秒")


def test_records_hold_no_conversation_text(tmp_path):
    path = tmp_path / "t.jsonl"
    timing = TurnTiming("text")
    timing.model = "gemini-3.5-flash-lite"
    save(timing, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert set(record) == {"at", "input", "kind", "model", "ok", "stt_sec", "first_audio_sec"}


def test_the_operator_chat_is_counted_apart():
    timing = TurnTiming("text", surface="operator")
    timing.kind, timing.ok = "answer", True
    assert {key[0] for key in summarize([timing.record()])} == {"operator:answer"}


def test_records_hold_the_route_when_the_agent_reports_one(tmp_path):
    path = tmp_path / "t.jsonl"
    timing = TurnTiming("voice")
    timing.route = "direct:search_local"
    save(timing, path)
    assert json.loads(path.read_text(encoding="utf-8"))["route"] == "direct:search_local"


def test_report_can_split_by_route_and_skip_older_rows(tmp_path):
    path = tmp_path / "t.jsonl"
    base = {"kind": "llm", "model": "neuracpu", "input": "voice", "ok": True}
    rows = [
        {**base, "at": "2026-11-27T13:00:00+00:00", "reply_audio_sec": 99.0},
        {
            **base,
            "at": "2026-12-13T10:00:00+00:00",
            "route": "fast:forward",
            "reply_audio_sec": 0.9,
        },
        {
            **base,
            "at": "2026-12-13T10:01:00+00:00",
            "route": "fast:forward",
            "reply_audio_sec": 1.1,
        },
        {**base, "at": "2026-12-13T10:02:00+00:00", "reply_audio_sec": 5.0},
        {
            **base,
            "at": "2026-12-13T10:03:00+00:00",
            "route": "direct:search_local",
            "reply_audio_sec": 6.0,
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    table = summarize(load(path), by_route=True, since="2026-12-13")
    assert set(table) == {
        ("llm", "neuracpu", "voice", "fast:forward"),
        ("llm", "neuracpu", "voice", "direct:search_local"),
        ("llm", "neuracpu", "voice", "-"),  # 道のない行
    }
    assert table[("llm", "neuracpu", "voice", "fast:forward")]["n"] == "2"
    # 分けなければ従来どおり（--since の前の行は数えない）
    assert summarize(load(path), since="2026-12-13")[("llm", "neuracpu", "voice")]["n"] == "4"


def test_tests_never_write_to_the_real_data_directory():
    assert timings_path() == Path(os.environ[TIMINGS_ENV])
    assert "turn_timings" not in str(timings_path())


def test_report_groups_by_kind_and_model_with_median_and_p90(tmp_path):
    path = tmp_path / "t.jsonl"
    rows = [
        {"kind": "llm", "model": "lite", "input": "text", "ok": True, "reply_audio_sec": v}
        for v in (1.0, 2.0, 3.0, 4.0, 10.0)
    ]
    rows.append(
        {"kind": "llm", "model": "lite", "input": "text", "ok": False, "reply_audio_sec": 99}
    )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")

    table = summarize(load(path))
    cells = table[("llm", "lite", "text")]
    assert cells["n"] == "5"
    assert cells["reply_audio_sec"] == "3.0 / 10.0"
    assert cells["ack_audio_sec"] is None


@pytest.mark.asyncio
async def test_speaker_reports_when_the_first_sentence_is_queued():
    order = []
    client = AsyncMock()
    client.speak = AsyncMock(side_effect=lambda text: order.append(text) or True)
    await Speaker(client).say(
        "一文目です。二文目です。", on_first_sentence=lambda: order.append("*")
    )
    assert order == ["一文目です。", "*", "二文目です。"]


@pytest.mark.asyncio
async def test_speaker_estimates_when_the_pi_finishes_reading():
    clock = Clock()
    client = AsyncMock()
    client.speak = AsyncMock(return_value=True)
    client.stop_speech_sync = lambda: None
    speaker = Speaker(client, clock=clock)
    await speaker.say("一二三四五六。七八九十一二。")  # 7文字ずつ2文
    # 2文目は1文目を読み終えてから読む: 100 + 7/6 + 7/6
    assert speaker.busy_until == pytest.approx(100 + 14 / 6)
    assert not speaker.sending()
    speaker.interrupt()  # 止めたら読み終わりを待たない
    assert speaker.busy_until == 0.0


def saved_records():
    path = timings_path()
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_gui_records_a_chat_turn(window):  # noqa: F811
    win, client, app = window

    with (
        patch("src.agents.graph.create_agent_graph"),
        patch.object(
            win,
            "_invoke_agent_with_recovery",
            AsyncMock(
                return_value={"messages": [HumanMessage("電池どう？"), AIMessage("76%です。")]}
            ),
        ),
        patch.object(win, "_remember_turn"),
    ):
        send_chat(win, "電池どう？")
        assert wait_until(lambda: len(saved_records()) == 1, app)

    record = saved_records()[0]
    assert (record["input"], record["kind"], record["ok"]) == ("text", "llm", True)
    assert record["reply_ready_sec"] <= record["reply_audio_sec"]
    assert "route" not in record  # 道を返さない Agent（Gemini など）
    assert wait_until(lambda: "[Time]" in win.chat_history.toPlainText(), app)


def test_gui_records_the_route_the_agent_took(window):  # noqa: F811
    win, client, app = window

    async def answer():
        turn_timing.report_route("direct:search_local")  # NeuraCPU の Agent が報告する
        return {"messages": [HumanMessage("▲は何秒？"), AIMessage("0.4秒です。")]}

    with (
        patch("src.agents.graph.create_agent_graph", return_value=object()),
        patch.object(win, "_invoke_agent_with_recovery", AsyncMock(side_effect=answer)),
        patch.object(win, "_remember_turn"),
    ):
        send_chat(win, "▲は何秒？")
        assert wait_until(lambda: len(saved_records()) == 1, app)

    assert saved_records()[0]["route"] == "direct:search_local"


def test_gui_records_voice_turns_with_transcription_time(window):  # noqa: F811
    win, client, app = window
    client.stop_sync.return_value = True
    win._recorder = FakeRecorder()
    win._transcriber = FakeTranscriber(Transcript("止まって"))
    win._on_talk_pressed()
    win._on_talk_released()
    assert wait_until(lambda: len(saved_records()) == 1, app)

    record = saved_records()[0]
    assert (record["input"], record["kind"]) == ("voice", "stop")
    assert record["stt_sec"] is not None
    assert record["stopped_sec"] <= record["reply_audio_sec"]


def test_deferred_answer_waits_until_the_conversation_is_quiet(window, monkeypatch):  # noqa: F811
    """検索の準備中に聞かれた質問の答えは、考え中のターンが終わって少したってから話す"""
    from src.agents.local_agent import Reply
    from src.gui import app as gui_app

    win, client, app = window
    client.speak = AsyncMock(return_value=True)
    monkeypatch.setattr(gui_app, "DEFERRED_GAP_SEC", 0.2)
    monkeypatch.setattr(gui_app, "DEFERRED_POLL_SEC", 0.02)
    win._turns_in_flight = 1  # 別の会話を考え中
    reply = Reply("「天気は」の件ですが、晴れです。", "「天気は」の件ですが、晴れです。")

    async def deliver():
        win._on_deferred_reply("天気は？", reply)

    with patch.object(win, "_remember_reply") as remember:
        win._async_call(deliver()).result(timeout=2)
        assert not wait_until(lambda: client.speak.await_count > 0, app, timeout=0.5)

        win._turns_in_flight = 0
        win._last_activity = time.monotonic()
        assert wait_until(lambda: client.speak.await_count > 0, app)
    assert "の件ですが、晴れです" in win.chat_history.toPlainText()
    assert client.speak.await_args_list[0].args[0].startswith("「天気は」の件ですが")
    assert win._chat_messages[-1].content == reply.text
    remember.assert_called_once_with(reply.speech)


def test_failed_turns_are_recorded_as_not_ok(window):  # noqa: F811
    win, _, app = window
    with (
        patch("src.agents.graph.create_agent_graph"),
        patch.object(win, "_invoke_agent_with_recovery", AsyncMock(side_effect=TimeoutError)),
    ):
        send_chat(win, "こんにちは")
        assert wait_until(lambda: len(saved_records()) == 1, app)
    assert saved_records()[0]["ok"] is False


def test_intent_table_counts_route_and_judge_pairs():
    records = [
        {
            "ok": True,
            "at": "2026-12-20T01",
            "route": "state",
            "intent": "state",
            "intent_margin": 0.8,
        },
        {
            "ok": True,
            "at": "2026-12-20T02",
            "route": "state",
            "intent": "state",
            "intent_margin": 0.4,
        },
        {
            "ok": True,
            "at": "2026-12-20T03",
            "route": "chat",
            "intent": "state",
            "intent_margin": 0.1,
        },
        {"ok": True, "at": "2026-12-20T04", "route": "chat"},  # 判定器の記録がない古い行
        {
            "ok": True,
            "at": "2026-12-19T00",
            "route": "chat",
            "intent": "chat",
            "intent_margin": 0.5,
        },
    ]
    table = intent_table(records, since="2026-12-20")
    assert table == {("state", "state"): (2, pytest.approx(0.6)), ("chat", "state"): (1, 0.1)}
    assert list(table)[0] == ("state", "state")  # 多い組み合わせから
