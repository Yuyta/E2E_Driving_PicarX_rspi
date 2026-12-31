import asyncio
import os
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from langchain_core.messages import AIMessage
from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QGroupBox, QLabel, QPushButton, QScrollArea  # noqa: E402

from src.config import ModelPreset  # noqa: E402
from src.gui import messages  # noqa: E402
from src.gui.app import (  # noqa: E402
    LOCAL_AGENT_TIMEOUT_SEC,
    MANUAL_DRIVE_MS,
    PicarxMainWindow,
)
from src.gui.async_runner import AsyncRunner  # noqa: E402
from src.memory.store import MemoryStore  # noqa: E402
from src.models import MIN_MOVING_SPEED, DriveDirection, RobotStatus  # noqa: E402
from src.voice.listener import (  # noqa: E402
    NO_SPEECH,
    NO_SPEECH_SECONDS,
    SAMPLE_RATE,
    TOO_QUIET,
    SpeechEnd,
    Transcript,
)


def test_async_runner_submit_does_not_block_caller():
    runner = AsyncRunner()
    try:
        started = time.monotonic()
        future = runner.submit(asyncio.sleep(0.3, result="done"))
        assert time.monotonic() - started < 0.1
        assert future.result(timeout=2) == "done"
    finally:
        runner.close()


def test_async_runner_close_cancels_pending_work():
    runner = AsyncRunner()
    future = runner.submit(asyncio.sleep(30))
    time.sleep(0.05)
    runner.close()
    assert future.cancelled()


def robot_status(emergency=False, blocked=None, cm=100.0):
    return RobotStatus.model_validate(
        {
            "mode": "emergency_stop" if emergency else "idle",
            "emergency_stop": emergency,
            "steer_angle": 0,
            "blocked": {"forward": blocked, "backward": blocked},
            "sensors": {
                "distance": {"cm": cm, "age_ms": 20},
                "floor": {"values": [900, 910, 905], "cliff": [False] * 3, "age_ms": 20},
                "battery": {"voltage": 7.86, "percent": 72, "age_ms": 100},
            },
            "cliff": {"guard_enabled": True},
            "reflex": {"hz": 40, "max_interval_ms": 30},
            "camera": {"running": True, "fps": 30, "frames": 1},
            "latest_event_id": 0,
        }
    )


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    client = MagicMock()
    client.get_status = AsyncMock(return_value=robot_status())
    client.get_camera_snapshot = AsyncMock(side_effect=RuntimeError("no camera"))
    client.speak = AsyncMock(return_value=True)
    # VLM の読み込みと先読みは、本物の Ollama と Pi に行かないよう偽物にする
    vision_patch = patch("src.gui.app.shared_vision")
    vision_patch.start().return_value.warm_up = AsyncMock(return_value=True)
    # どの AI でも NeuraCPU の検索サーバーを背景で起こすので、本物を起動しないよう偽物にする
    search_patch = patch("src.neuracpu.client.shared_client")
    search_patch.start().return_value.embedding_id.return_value = ""
    # Whisper の読み込みはテストごとに行わない。音声のテストは偽物を入れる
    with (
        patch("src.gui.app.PicarxClient", return_value=client),
        patch.object(PicarxMainWindow, "_init_voice"),
    ):
        win = PicarxMainWindow()
    win.poll_timer.stop()
    win.camera_timer.stop()
    yield win, client, app
    vision_patch.stop()
    search_patch.stop()
    win.close()
    # Linux では、ウィジェットを Python の終了処理に任せるとクラッシュする
    win.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def wait_until(predicate, app, timeout=10.0):  # 満たせばすぐ返る。重い時だけ長く待つ
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_controls_do_not_overlap_and_fit_the_default_window(window):
    win, _, app = window
    scroll = win.findChild(QScrollArea, "controlColumnScrollArea")
    camera = win.findChild(QGroupBox, "cameraGroup")
    preview = win.findChild(QLabel, "cameraPreview")
    groups = [
        win.findChild(QGroupBox, name)
        for name in (
            "cameraGroup",
            "manualControlsGroup",
        )
    ]
    assert scroll is not None and camera is not None
    assert preview is not None
    assert all(groups)

    win.resize(980, 700)
    win.show()
    app.processEvents()
    for index, first in enumerate(groups):
        for second in groups[index + 1 :]:
            assert not first.geometry().intersects(second.geometry())
    assert scroll.verticalScrollBar().maximum() > 0

    # 最初に開く大きさでは、手動操作までスクロールせずに見える
    win.resize(1180, 820)
    app.processEvents()
    assert scroll.verticalScrollBar().maximum() == 0


def test_emergency_stop_reaches_robot_while_agent_is_busy(window):
    win, client, app = window
    release = threading.Event()

    async def slow_agent_call():
        await asyncio.get_running_loop().run_in_executor(None, release.wait, 5)

    called = threading.Event()
    client.emergency_stop_sync.side_effect = lambda: called.set() or True

    started = time.monotonic()
    win._async_call(slow_agent_call())
    win._on_emergency_stop()
    assert time.monotonic() - started < 0.5, "UI thread was blocked"

    assert called.wait(timeout=2)
    assert wait_until(lambda: "緊急停止" in win.lbl_safety.text(), app)
    release.set()


def test_emergency_stop_runs_even_if_event_loop_is_blocked(window):
    win, client, _ = window
    release = threading.Event()

    async def blocks_the_loop():
        release.wait(5)

    called = threading.Event()
    client.emergency_stop_sync.side_effect = lambda: called.set() or True

    win._async_call(blocks_the_loop())
    time.sleep(0.05)
    win._on_emergency_stop()
    try:
        assert called.wait(timeout=2)
    finally:
        release.set()


def test_chat_turn_is_saved_to_memory(window, tmp_path):
    win, _, _ = window
    store = MemoryStore(tmp_path / "memory.db")
    with patch("src.gui.app.get_memory_store", return_value=store):
        win._remember_turn("電池どう？", "7.60Vです")
    saved = MemoryStore(tmp_path / "memory.db").previous_session_messages()
    assert [(m.role, m.content) for m in saved] == [
        ("user", "電池どう？"),
        ("assistant", "7.60Vです"),
    ]


def test_place_talk_is_not_saved_to_the_memory_sent_to_gemini(window, tmp_path):
    win, _, app = window
    store = MemoryStore(tmp_path / "memory.db")
    win._agent_model = win.current_model
    win._agent_graph = fake_graph(
        {"messages": [AIMessage(content="覚えました", additional_kwargs={"local_only": True})]},
        {"messages": [AIMessage(content="どうも")]},
    )
    with patch("src.gui.app.get_memory_store", return_value=store):
        for text, shown in (("ここはキッチンだよ", "覚えました"), ("こんにちは", "どうも")):
            win._chat_messages.clear()
            win._start_agent_turn(text)
            assert wait_until(lambda: shown in win.chat_history.toPlainText(), app)
    saved = MemoryStore(tmp_path / "memory.db").previous_session_messages()
    assert [m.content for m in saved] == ["こんにちは", "どうも"]


def test_memory_failure_does_not_stop_the_chat(window):
    win, _, app = window
    with patch("src.gui.app.get_memory_store", side_effect=OSError("disk full")):
        win._remember_turn("こんにちは", "こんにちは")
    assert wait_until(lambda: "記憶に保存できません" in win.chat_history.toPlainText(), app)


def fake_graph(*results):
    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=list(results))
    return graph


def run_recovery(win, first_graph, created_graphs):
    win._agent_graph = first_graph
    win.current_model = ModelPreset.GEMINI_FLASH
    created = []

    def create(preset):
        created.append(preset)
        return created_graphs[preset]

    with patch.object(win, "_create_agent_graph", side_effect=create):
        return asyncio.run(win._invoke_agent_with_recovery()), created


@pytest.mark.parametrize(
    "error",
    [
        OSError("network unreachable"),
        RuntimeError("ConnectError: getaddrinfo failed"),
        RuntimeError("API key not valid"),
    ],
)
def test_network_or_key_failure_goes_straight_to_local_llm(window, error):
    win, _, _ = window
    answer = {"messages": []}
    local = fake_graph(answer)

    result, created = run_recovery(win, fake_graph(error), {ModelPreset.OLLAMA_LOCAL: local})

    assert result is answer
    assert created == [ModelPreset.OLLAMA_LOCAL]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand."),
        asyncio.TimeoutError(),
        RuntimeError("ReadTimeout: The read operation timed out"),
        # 無料枠の上限はモデルごとなので、Flash-Lite は使えることがある
        RuntimeError("429 RESOURCE_EXHAUSTED. GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
    ],
)
def test_busy_silent_or_exhausted_gemini_goes_to_flash_lite_without_waiting(window, error):
    win, _, _ = window
    answer = {"messages": []}
    first = fake_graph(error)
    lite = fake_graph(answer)

    result, created = run_recovery(win, first, {ModelPreset.GEMINI_FLASH_LITE: lite})

    assert result is answer
    # 混雑は数秒では直らないので、同じモデルでやり直さない
    assert first.ainvoke.await_count == 1
    assert created == [ModelPreset.GEMINI_FLASH_LITE]


def test_busy_flash_lite_falls_back_to_the_local_llm(window):
    win, _, _ = window
    busy = RuntimeError("503 UNAVAILABLE")
    answer = {"messages": []}
    local = fake_graph(answer)

    result, created = run_recovery(
        win,
        fake_graph(busy),
        {ModelPreset.GEMINI_FLASH_LITE: fake_graph(busy), ModelPreset.OLLAMA_LOCAL: local},
    )

    assert result is answer
    assert created == [ModelPreset.GEMINI_FLASH_LITE, ModelPreset.OLLAMA_LOCAL]


def test_busy_flash_lite_selected_by_the_user_goes_to_the_local_llm(window):
    win, _, _ = window
    answer = {"messages": []}
    local = fake_graph(answer)
    with patch.object(win, "_create_agent_graph", side_effect=lambda preset: local) as create:
        win.current_model = ModelPreset.GEMINI_FLASH_LITE
        win._agent_graph = fake_graph(RuntimeError("503 UNAVAILABLE"))
        assert asyncio.run(win._invoke_agent_with_recovery()) is answer
    create.assert_called_once_with(ModelPreset.OLLAMA_LOCAL)


def test_gemini_requests_are_bounded_and_not_retried_inside_the_library():
    from src.llm_factory import GEMINI_TIMEOUT_SEC, LLMFactory

    llm = LLMFactory.create(ModelPreset.GEMINI_FLASH, api_key="test-key")
    assert llm.timeout == GEMINI_TIMEOUT_SEC
    assert llm.max_retries == 0


def test_programming_errors_are_not_hidden_by_the_fallback(window):
    win, _, _ = window
    with pytest.raises(ValueError):
        run_recovery(win, fake_graph(ValueError("bad state")), {})


def test_local_llm_failure_is_reported_not_retried(window):
    win, _, _ = window
    win.current_model = ModelPreset.OLLAMA_LOCAL
    win._agent_graph = fake_graph(ConnectionError("ollama is not running"))
    with pytest.raises(ConnectionError):
        asyncio.run(win._invoke_agent_with_recovery())


@pytest.mark.parametrize("preset", [ModelPreset.OLLAMA_LOCAL, ModelPreset.NEURACPU])
def test_local_presets_get_the_longer_timeout_and_no_gemini_fallback(window, preset):
    win, _, _ = window
    win.current_model = preset
    win._agent_graph = fake_graph(ConnectionError("ollama is not running"))
    with (
        patch("src.gui.app.asyncio.wait_for", side_effect=asyncio.wait_for) as wait_for,
        patch.object(win, "_create_agent_graph") as create,
        pytest.raises(ConnectionError),
    ):
        asyncio.run(win._invoke_agent_with_recovery())
    assert wait_for.call_args.kwargs["timeout"] == LOCAL_AGENT_TIMEOUT_SEC
    create.assert_not_called()


def test_neuracpu_is_offered_in_the_model_list_and_warms_up(window):
    win, _, _ = window
    index = win.model_combo.findData(ModelPreset.NEURACPU)
    assert index >= 0
    assert "NeuraCPU" in win.model_combo.itemText(index)
    with patch("src.neuracpu.client.shared_client") as shared:
        win.model_combo.setCurrentIndex(index)
    shared.return_value.warm_up.assert_called_once()
    assert shared.return_value.warm_up.call_args.kwargs["preload"] is not None
    assert win.current_model == ModelPreset.NEURACPU


def test_gemini_starts_only_the_search_server_for_the_guide(window):
    """Gemini でも担当外の案内に意味の近さを使う。ローカル LLM はメモリに読み込まない"""
    win, _, _ = window
    neuracpu = win.model_combo.findData(ModelPreset.NEURACPU)
    with patch("src.neuracpu.client.shared_client"):
        win.model_combo.setCurrentIndex(neuracpu)
    with patch("src.neuracpu.client.shared_client") as shared:
        win.model_combo.setCurrentIndex(win.model_combo.findData(ModelPreset.GEMINI_FLASH_LITE))
    shared.return_value.warm_up.assert_called_once()
    assert shared.return_value.warm_up.call_args.kwargs["preload"] is None


def send_chat(win, text):
    win.chat_input.setText(text)
    win._on_send_chat()


def test_stop_word_stops_at_once_without_the_llm(window, tmp_path):
    win, client, app = window
    client.stop_sync.return_value = True
    store = MemoryStore(tmp_path / "memory.db")
    with (
        patch.object(win, "_start_agent_turn") as agent,
        patch("src.gui.app.get_memory_store", return_value=store),
    ):
        send_chat(win, "止まって！")
        assert wait_until(lambda: "停止しました" in win.chat_history.toPlainText(), app)
        assert wait_until(lambda: client.speak.await_count == 1, app)
    client.stop_sync.assert_called_once()
    agent.assert_not_called()


def test_failed_fast_stop_falls_back_to_the_llm(window):
    win, client, app = window
    client.stop_sync.side_effect = RuntimeError("unreachable")
    with patch.object(win, "_start_agent_turn") as agent:
        send_chat(win, "ストップ")
        assert wait_until(lambda: agent.called, app)
    agent.assert_called_once_with("ストップ")
    assert wait_until(lambda: "停止に失敗" in win.chat_history.toPlainText(), app)


def test_refused_fast_stop_falls_back_to_the_llm(window):
    win, client, app = window
    client.stop_sync.return_value = False
    with patch.object(win, "_start_agent_turn") as agent:
        send_chat(win, "止まれ")
        assert wait_until(lambda: agent.called, app)


def test_stop_with_more_instructions_stops_and_continues_with_the_llm(window):
    win, client, app = window
    client.stop_sync.return_value = True
    text = "そこで止まって、それから右を見て"
    with patch.object(win, "_start_agent_turn") as agent:
        send_chat(win, text)
        assert wait_until(lambda: agent.called, app)
    client.stop_sync.assert_called_once()
    agent.assert_called_once_with(text)


def test_other_words_go_to_the_llm_without_stopping(window):
    win, client, _ = window
    with patch.object(win, "_start_agent_turn") as agent:
        send_chat(win, "そのへんでもういいよ")
    client.stop_sync.assert_not_called()
    agent.assert_called_once_with("そのへんでもういいよ")


def test_stop_misheard_as_wait_does_not_wait_for_the_llm(window):
    """声の「止まって」が「待って」と書き起こされ、止まるまで約3秒かかった（2026-12-31）"""
    win, client, app = window
    client.stop_sync.return_value = True
    with patch.object(win, "_start_agent_turn") as agent:
        send_chat(win, "待って")
        assert wait_until(lambda: "停止しました。" in win.chat_history.toPlainText(), app)
        assert wait_until(lambda: client.speak.await_count == 1, app)
    client.stop_sync.assert_called_once_with()
    agent.assert_not_called()


def test_failed_emergency_stop_is_reported(window):
    win, client, app = window
    client.emergency_stop_sync.side_effect = RuntimeError("unreachable")

    win._on_emergency_stop()

    assert wait_until(lambda: "緊急停止に失敗" in win.chat_history.toPlainText(), app)
    assert "緊急停止" not in win.lbl_safety.text()


def test_emergency_stop_status_survives_telemetry_poll_until_reset(window):
    win, client, app = window
    client.emergency_stop_sync.return_value = True
    client.reset_emergency_stop = AsyncMock(return_value=True)

    win._on_emergency_stop()
    assert wait_until(lambda: "緊急停止" in win.lbl_safety.text(), app)

    # 停止の前に聞いた古い状態が後から届いても、表示は戻らない
    win._show_status(robot_status(), win._emergency_changed_at - 1)
    assert win.lbl_distance.text() == "100 cm"
    assert "緊急停止" in win.lbl_safety.text()

    client.get_status.return_value = robot_status(emergency=True, cm=50.0)
    win._poll_telemetry()
    assert wait_until(lambda: win.lbl_distance.text() == "50 cm", app)
    assert "緊急停止" in win.lbl_safety.text()

    win._on_emergency_reset()
    assert wait_until(lambda: "緊急停止" not in win.lbl_safety.text(), app)
    client.reset_emergency_stop.assert_awaited_once()


def test_new_message_interrupts_the_previous_reply(window):
    win, client, app = window
    stopped = threading.Event()
    client.stop_speech_sync.side_effect = lambda: stopped.set() or True
    with patch.object(win, "_start_agent_turn"):
        send_chat(win, "電池どう？")
    assert stopped.wait(2)


def test_emergency_stop_also_stops_speech(window):
    win, client, _ = window
    stopped = threading.Event()
    client.emergency_stop_sync.return_value = True
    client.stop_speech_sync.side_effect = lambda: stopped.set() or True
    win._on_emergency_stop()
    assert stopped.wait(2)


def test_reply_is_spoken_sentence_by_sentence(window):
    win, client, app = window
    client.speak = AsyncMock(return_value=True)
    win._async_call(win._say("前に進みました。次はどうしますか？")).result(timeout=2)
    assert [c.args[0] for c in client.speak.await_args_list] == [
        "前に進みました。",
        "次はどうしますか？",
    ]


def test_speech_failure_is_shown_not_raised(window):
    win, client, app = window
    client.speak = AsyncMock(side_effect=RuntimeError("TTS生成エラー"))
    win._async_call(win._say("こんにちは。")).result(timeout=2)
    assert wait_until(lambda: "読み上げできません" in win.chat_history.toPlainText(), app)


class FakeRecorder:
    def __init__(self, audio=None, error=None):
        self.audio = audio if audio is not None else np.zeros(SAMPLE_RATE, dtype=np.float32)
        self.error = error
        self.recording = False

    def start(self):
        if self.error:
            raise self.error
        self.recording = True

    def recent(self, seconds):
        return self.audio

    def stop(self):
        self.recording = False
        return self.audio


class FakeTranscriber:
    def __init__(self, result):
        self.result = result

    def transcribe(self, audio):
        return self.result


def test_talking_interrupts_speech_and_sends_the_words_like_typed_text(window):
    win, client, app = window
    win._recorder = FakeRecorder()
    win._transcriber = FakeTranscriber(Transcript("電池どう？"))
    stopped = threading.Event()
    client.stop_speech_sync.side_effect = lambda: stopped.set() or True

    with patch.object(win, "_start_agent_turn") as agent:
        win._on_talk_pressed()
        assert win._recorder.recording
        assert stopped.wait(2)
        win._on_talk_released()
        assert wait_until(lambda: agent.called, app)
    agent.assert_called_once_with("電池どう？")
    assert "あなた (🎤): 電池どう？" in win.chat_history.toPlainText()


def test_spoken_stop_word_uses_the_fast_stop(window):
    win, client, app = window
    client.stop_sync.return_value = True
    win._recorder = FakeRecorder()
    win._transcriber = FakeTranscriber(Transcript("止まって"))
    with patch.object(win, "_start_agent_turn") as agent:
        win._on_talk_pressed()
        win._on_talk_released()
        assert wait_until(lambda: client.speak.await_count == 1, app)
    client.stop_sync.assert_called_once()
    agent.assert_not_called()


def test_unheard_voice_is_reported_and_not_sent(window):
    win, _, app = window
    win._recorder = FakeRecorder()
    win._transcriber = FakeTranscriber(Transcript("", TOO_QUIET))
    with patch.object(win, "_start_agent_turn") as agent:
        win._on_talk_pressed()
        win._on_talk_released()
        assert wait_until(lambda: TOO_QUIET in win.chat_history.toPlainText(), app)
    agent.assert_not_called()


class FakeSpeechEnd:
    ready = True

    def __init__(self):
        self.heard = self.done = False

    def start(self):
        self.heard = self.done = False

    def ended(self, recent):
        return self.done


def one_click(win):
    win._on_talk_pressed()
    win._on_talk_released()


def test_one_click_listens_until_the_words_end(window):
    win, _, app = window
    win._recorder = FakeRecorder()
    win._speech_end = FakeSpeechEnd()
    win._transcriber = FakeTranscriber(Transcript("電池どう？"))
    with patch.object(win, "_start_agent_turn") as agent:
        one_click(win)
        assert win._recorder.recording and "聞いています" in win.btn_talk.text()
        # ダブルクリックしても、録音は続く
        one_click(win)
        assert win._recorder.recording
        agent.assert_not_called()
        win._speech_end.done = True
        assert wait_until(lambda: agent.called, app)
    agent.assert_called_once_with("電池どう？")
    # 自動で送った時は、話し終わりを待った時間も応答時間に入る
    assert win._turn_timing.sent == "auto"
    assert win._turn_timing.stt_sec >= SpeechEnd.QUIET_SECONDS
    assert not win._recorder.recording and not win._listen_timer.isActive()
    assert "押して話す" in win.btn_talk.text()


def test_a_second_click_sends_at_once(window):
    win, _, app = window
    win._recorder = FakeRecorder()
    win._speech_end = FakeSpeechEnd()
    win._transcriber = FakeTranscriber(Transcript("電池どう？"))
    with patch.object(win, "_start_agent_turn") as agent:
        one_click(win)
        win._talk_started -= 2
        one_click(win)
        assert not win._recorder.recording
        assert wait_until(lambda: agent.called, app)
    agent.assert_called_once_with("電池どう？")
    assert win._turn_timing.sent == "button"


def test_listening_stops_when_nobody_speaks(window):
    win, _, app = window
    win._recorder = FakeRecorder()
    win._speech_end = FakeSpeechEnd()
    with patch.object(win, "_start_agent_turn") as agent:
        one_click(win)
        win._talk_started -= NO_SPEECH_SECONDS
        assert wait_until(lambda: NO_SPEECH in win.chat_history.toPlainText(), app)
    assert not win._recorder.recording
    agent.assert_not_called()


def test_holding_the_button_does_not_cut_a_long_pause(window):
    win, _, app = window
    win._recorder = FakeRecorder()
    win._speech_end = FakeSpeechEnd()
    win._speech_end.done = True
    win._transcriber = FakeTranscriber(Transcript("電池どう？"))
    with patch.object(win, "_start_agent_turn") as agent:
        win._on_talk_pressed()
        win._talk_started -= 2
        assert not win._listen_timer.isActive() and win._recorder.recording
        win._on_talk_released()
        assert wait_until(lambda: agent.called, app)


def test_missing_microphone_is_reported(window):
    win, _, app = window
    win._recorder = FakeRecorder(error=OSError("no input device"))
    win._transcriber = FakeTranscriber(Transcript("x"))
    win._on_talk_pressed()
    win._on_talk_released()
    assert wait_until(lambda: "マイクを使えません" in win.chat_history.toPlainText(), app)


def test_voice_button_explains_how_to_install_when_libraries_are_missing(window):
    win, _, app = window
    with patch("src.gui.app.importlib.util.find_spec", return_value=None):
        win._init_voice()
    assert not win.btn_talk.isEnabled()
    assert "--extra voice" in win.btn_talk.toolTip()


def test_look_questions_are_acknowledged_before_the_slow_answer(window):
    win, client, app = window
    with (
        patch("src.agents.graph.create_agent_graph"),
        patch.object(win, "_invoke_agent_with_recovery", AsyncMock(side_effect=TimeoutError)),
    ):
        win._start_agent_turn("何が見える？")
        assert wait_until(lambda: client.speak.await_count >= 1, app)
    assert client.speak.await_args_list[0].args[0] == "見てみます。"
    assert "見てみます。" in win.chat_history.toPlainText()


def test_face_requests_are_acknowledged_before_looking_around(window):
    win, client, app = window
    with (
        patch("src.agents.graph.create_agent_graph"),
        patch.object(win, "_invoke_agent_with_recovery", AsyncMock(side_effect=TimeoutError)),
    ):
        win._start_agent_turn("ねえ、こっち見て")
        assert wait_until(lambda: client.speak.await_count >= 1, app)
    assert client.speak.await_args_list[0].args[0] == "見回してみます。"
    assert "見回してみます。" in win.chat_history.toPlainText()


def test_model_selector_shows_the_model_actually_used(window):
    win, _, _ = window
    from src.config import settings

    assert win.model_combo.currentData() == settings.default_model
    assert win.current_model == settings.default_model


def test_look_questions_start_looking_before_the_llm_decides(window):
    win, client, app = window
    from src.gui import app as gui_app

    with (
        patch("src.agents.graph.create_agent_graph"),
        patch.object(win, "_invoke_agent_with_recovery", AsyncMock(side_effect=TimeoutError)),
    ):
        win._start_agent_turn("何が見える？")
        vision = gui_app.shared_vision.return_value
        assert wait_until(lambda: vision.prefetch.called, app)
    vision.prefetch.assert_called_once_with("何が見える？")


def test_window_does_not_claim_safety_before_the_car_answers(window):
    win, client, app = window
    assert "走れます" not in win.lbl_safety.text()

    client.get_status.side_effect = httpx.ConnectError("no route")
    win._poll_telemetry()
    assert wait_until(lambda: win.lbl_safety.text() == messages.DISCONNECTED, app)
    assert win.lbl_distance.text() == win.lbl_battery.text() == "不明"


def test_status_shows_sensors_and_why_the_car_cannot_go(window):
    win, client, app = window
    client.get_status.return_value = robot_status(blocked="obstacle", cm=9.0)
    win._poll_telemetry()
    assert wait_until(lambda: win.lbl_safety.text() == messages.OBSTACLE, app)
    assert (win.lbl_floor.text(), win.lbl_battery.text()) == ("平ら", "72%・7.9 V")

    win._show_status(robot_status(blocked="cliff_uncalibrated"), time.monotonic())
    assert win.lbl_safety.text() == "前進できません: 段差の校正が未完了"
    win._show_status(robot_status(), time.monotonic())
    assert win.lbl_safety.text() == messages.READY


def test_emergency_stop_made_elsewhere_is_shown(window):
    win, _, _ = window
    win._show_status(robot_status(emergency=True), time.monotonic())
    assert win.lbl_safety.text() == messages.EMERGENCY
    # 通信が切れても、止めたことは消さない
    win._show_status(None, time.monotonic())
    assert win.lbl_safety.text() == messages.EMERGENCY
    # ほかの画面で解除した時は、次の状態で戻る
    win._show_status(robot_status(), time.monotonic())
    assert win.lbl_safety.text() == messages.READY


def test_manual_drive_uses_a_speed_that_moves_and_reports_refusal(window):
    win, client, app = window
    client.move = AsyncMock(return_value=True)
    forward = next(b for b in win.findChildren(QPushButton) if b.text() == "▲")
    forward.click()
    assert wait_until(lambda: win.lbl_manual.text() == "前進を送りました", app)
    client.move.assert_awaited_once_with(DriveDirection.FORWARD, MIN_MOVING_SPEED, MANUAL_DRIVE_MS)

    request = httpx.Request("POST", "http://car/api/drive/move")
    refused = httpx.Response(409, json={"reason": "obstacle"}, request=request)
    client.move.side_effect = httpx.HTTPStatusError("409", request=request, response=refused)
    forward.click()
    assert wait_until(lambda: "障害物が近い" in win.lbl_manual.text(), app)


def test_chat_text_is_shown_as_written(window):
    win, _, _ = window
    win.chat_history.append(messages.chat_html(messages.ROBOT, "1. <b>椅子</b>\n2. 机"))
    assert win.chat_history.toPlainText().splitlines()[-2:] == ["PiCar-X: 1. <b>椅子</b>", "2. 机"]
