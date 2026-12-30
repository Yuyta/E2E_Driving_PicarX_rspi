"""音声入力のテスト。マイクと Whisper は偽物に置き換え、CI では音声ライブラリを使わない"""

from types import SimpleNamespace

import numpy as np
import pytest

from src.voice.listener import (
    INITIAL_PROMPT,
    MAX_GAIN,
    MAX_SECONDS,
    NOT_HEARD,
    SAMPLE_RATE,
    TOO_QUIET,
    TOO_SHORT,
    Recorder,
    SpeechEnd,
    Transcriber,
    normalize,
)


def speech(seconds=1.0, peak=0.03):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (peak * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class FakeStream:
    def __init__(self, callback):
        self.callback = callback
        self.started = self.stopped = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def feed(self, audio):
        self.callback(audio.reshape(-1, 1), len(audio), None, None)


class FakeWhisper:
    def __init__(self, text="こんにちは"):
        self.text = text
        self.received = None

    def transcribe(self, audio, **kwargs):
        self.received = (audio, kwargs)
        return [SimpleNamespace(text=self.text)], None


def test_quiet_voice_is_raised_but_gain_is_limited():
    quiet = speech(peak=0.026)  # 実測の内蔵マイクのピーク
    assert np.max(np.abs(normalize(quiet))) == pytest.approx(0.5, rel=0.01)

    noise = speech(peak=0.001)
    assert np.max(np.abs(normalize(noise))) == pytest.approx(0.001 * MAX_GAIN, rel=0.01)


def test_recorder_returns_what_was_heard_between_press_and_release():
    streams = []
    recorder = Recorder(stream_factory=lambda cb: streams.append(FakeStream(cb)) or streams[-1])
    recorder.start()
    assert recorder.recording
    streams[0].feed(speech(0.5))
    streams[0].feed(speech(0.5))

    audio = recorder.stop()
    assert not recorder.recording
    assert len(audio) == SAMPLE_RATE
    assert streams[0].stopped and streams[0].closed


def test_recorder_keeps_only_the_newest_recording():
    streams = []
    recorder = Recorder(stream_factory=lambda cb: streams.append(FakeStream(cb)) or streams[-1])
    recorder.start()
    streams[-1].feed(speech(0.5))
    recorder.stop()
    recorder.start()
    streams[-1].feed(speech(0.25))
    assert len(recorder.stop()) == SAMPLE_RATE // 4


def test_very_long_recordings_are_cut():
    streams = []
    recorder = Recorder(stream_factory=lambda cb: streams.append(FakeStream(cb)) or streams[-1])
    recorder.start()
    streams[0].feed(speech(MAX_SECONDS + 2))
    assert len(recorder.stop()) == int(MAX_SECONDS * SAMPLE_RATE)


def test_stop_without_recording_returns_nothing():
    assert len(Recorder(stream_factory=FakeStream).stop()) == 0


def test_transcriber_uses_japanese_and_normalized_audio():
    whisper = FakeWhisper("  電池どう？ ")
    transcriber = Transcriber("small", model_factory=lambda name: whisper)
    result = transcriber.transcribe(speech(peak=0.026))

    assert result.text == "電池どう？"
    assert result.problem is None
    audio, options = whisper.received
    assert options["language"] == "ja"
    assert options["vad_filter"] is True
    assert np.max(np.abs(audio)) == pytest.approx(0.5, rel=0.01)


@pytest.mark.parametrize(
    "audio, problem",
    [(speech(0.2), TOO_SHORT), (speech(peak=0.001), TOO_QUIET)],
)
def test_short_or_silent_audio_is_not_sent_to_whisper(audio, problem):
    # 無音から「ご視聴ありがとうございました」のような文を作らせない
    loaded = []
    transcriber = Transcriber("small", model_factory=lambda name: loaded.append(name))
    assert transcriber.transcribe(audio).problem == problem
    assert loaded == []


def test_nothing_recognized_is_reported():
    transcriber = Transcriber("small", model_factory=lambda name: FakeWhisper(""))
    assert transcriber.transcribe(speech()).problem == NOT_HEARD


def test_model_is_loaded_once_and_can_be_chosen_by_environment(monkeypatch):
    monkeypatch.setenv("PICARX_WHISPER_MODEL", "large-v3-turbo")
    loaded = []
    transcriber = Transcriber(model_factory=lambda name: loaded.append(name) or FakeWhisper())
    transcriber.load()
    transcriber.transcribe(speech())
    assert loaded == ["large-v3-turbo"]


def test_transcriber_gives_whisper_common_phrases_but_no_motion_commands():
    from src.vision.local_vlm import MOTION_WORDS

    whisper = FakeWhisper("止まって")
    Transcriber("small", model_factory=lambda name: whisper).transcribe(speech(peak=0.026))
    prompt = whisper.received[1]["initial_prompt"]
    assert prompt == INITIAL_PROMPT
    assert "止まって" in prompt
    # 聞き取れない時に手がかりの文がそのまま出ても、車が動き出さないようにする
    assert not MOTION_WORDS.search(prompt)


@pytest.mark.parametrize(
    "heard, expected",
    [
        ("富士山の高さは", "富士山の高さは？"),
        ("どこにあるんですか", "どこにあるんですか？"),
        ("前回は何の話をしたっけ", "前回は何の話をしたっけ？"),
        ("こんにちは", "こんにちは"),
        ("少し前に進んで", "少し前に進んで"),
        ("止まって", "止まって"),
        ("右に曲がって", "右に曲がって"),
        ("もう終わり。", "もう終わり。"),
    ],
)
def test_question_mark_is_added_to_unpunctuated_questions(heard, expected):
    from src.voice.listener import add_question_mark

    assert add_question_mark(heard) == expected


def test_reazonspeech_wrapper_reads_the_recognizer_result():
    from src.voice.listener import LEAD_SILENCE_SECONDS, ReazonSpeech

    heard = []

    class FakeStream:
        def __init__(self):
            self.result = SimpleNamespace(text="")

        def accept_waveform(self, rate, audio):
            self.rate = rate
            heard.append(audio)
            self.result.text = "あなたの名前を教えて"

    class FakeRecognizer:
        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream):
            assert stream.rate == SAMPLE_RATE

    voice = speech()
    segments, _ = ReazonSpeech(FakeRecognizer()).transcribe(voice, language="ja", beam_size=1)
    assert [s.text for s in segments] == ["あなたの名前を教えて"]
    # 押してすぐの声には前の無音がないので、足して渡す（足さないと「止まって」が「待って」になる）
    lead = int(LEAD_SILENCE_SECONDS * SAMPLE_RATE)
    assert not heard[0][:lead].any() and np.array_equal(heard[0][lead:], voice)


def test_default_model_is_reazonspeech(monkeypatch):
    monkeypatch.delenv("PICARX_WHISPER_MODEL", raising=False)
    loaded = []
    transcriber = Transcriber(model_factory=lambda name: loaded.append(name) or FakeWhisper())
    transcriber.load()
    assert loaded == ["reazonspeech"]


def test_recent_audio_can_be_read_while_recording():
    streams = []
    recorder = Recorder(stream_factory=lambda cb: streams.append(FakeStream(cb)) or streams[-1])
    assert len(recorder.recent(1.0)) == 0
    recorder.start()
    for value in (0.1, 0.2, 0.3):
        streams[0].feed(np.full(SAMPLE_RATE, value, dtype=np.float32))
    recent = recorder.recent(1.5)
    assert len(recent) == int(1.5 * SAMPLE_RATE)
    assert recent[0] == pytest.approx(0.2) and recent[-1] == pytest.approx(0.3)
    assert len(recorder.stop()) == 3 * SAMPLE_RATE


def loud_is_voice(audio):
    """音のある区切りを声とみなす、偽の VAD"""
    return (np.abs(audio.reshape(-1, SpeechEnd.FRAME)).max(axis=1) > 0.01).astype(np.float32)


def listen(detector, audio):
    """0.1秒ごとに見て、話し終わったと言った時刻（秒）。言わなければ None"""
    detector.start()
    step, window = SAMPLE_RATE // 10, int(SpeechEnd.WINDOW_SECONDS * SAMPLE_RATE)
    for end in range(step, len(audio) + 1, step):
        if detector.ended(audio[max(0, end - window) : end]):
            return end / SAMPLE_RATE
    return None


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def test_talking_ends_after_a_silence_but_not_in_a_short_pause():
    detector = SpeechEnd(vad_factory=lambda: loud_is_voice)
    assert not detector.ready and not detector.ended(speech(1.0))
    detector.load()
    assert detector.ready
    words = np.concatenate([silence(2), speech(1), silence(0.6), speech(1), silence(2)])
    assert listen(detector, words) == pytest.approx(4.6 + SpeechEnd.QUIET_SECONDS, abs=0.15)


def test_silence_and_a_short_knock_are_not_talking():
    detector = SpeechEnd(vad_factory=lambda: loud_is_voice)
    detector.load()
    assert listen(detector, silence(5)) is None
    assert listen(detector, np.concatenate([silence(1), speech(0.1), silence(4)])) is None
    assert not detector.heard


def test_the_end_of_a_real_voice_model_is_found():
    """合成した声と、faster-whisper に入っている本物の VAD で確かめる（音声の部品がある時だけ）"""
    pytest.importorskip("faster_whisper")
    from src.voice.eval_asr import synthesize

    detector = SpeechEnd()
    detector.load()
    voice = synthesize("緊急停止ボタンはどこにありますか", 0.05, 20.0, 1.0, 0)
    audio = np.concatenate([silence(0.5), voice, silence(2)])
    end = listen(detector, audio)
    assert end is not None and len(voice) / SAMPLE_RATE < end < len(voice) / SAMPLE_RATE + 1.7
