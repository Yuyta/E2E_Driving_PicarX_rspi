"""PC のマイクで「押して話す」音声入力を行う。

- 1回押すと録音を始め、話し終わるのを待って自動で止める（SpeechEnd）。押し続けた時は、
  離すまでを録音する。車のマイクは使わないので、PC のそばで話す
- 音声はメモリ上だけで扱い、ファイルに保存しない（個人情報を残さない）
- 文字起こしは PC のローカルで行い、音声をクラウドへ送らない

文字起こしの既定は ReazonSpeech（日本語専用、sherpa-onnx で CPU 実行）。発話の長さだけを
計算するので、30秒分を毎回計算する Whisper small より約30倍速く（約0.08秒 対 約2.4秒）、
合成音声の評価で読みの誤りも少なかった（2026-11-26、src.voice.eval_asr）。
環境変数 PICARX_WHISPER_MODEL に Whisper のモデル名（small など）を入れると Whisper を使う。

`sounddevice`、`faster-whisper`、`sherpa-onnx`、`numpy` は `uv sync --extra voice` で入れる。
入っていなくても GUI は起動できるよう、使う時に読み込む。
"""

import os
import re
import threading
from pathlib import Path
from typing import Callable, List, NamedTuple, Optional

SAMPLE_RATE = 16000
WHISPER_MODEL_ENV = "PICARX_WHISPER_MODEL"
WHISPER_FALLBACK_MODEL = "small"
REAZONSPEECH = "reazonspeech"
DEFAULT_WHISPER_MODEL = REAZONSPEECH  # 既定のモデル名（名前は互換のため残す）
REAZONSPEECH_REPO = "reazon-research/reazonspeech-k2-v2"
REAZONSPEECH_FILES = {
    "encoder": "encoder-epoch-99-avg-1.int8.onnx",
    "decoder": "decoder-epoch-99-avg-1.int8.onnx",
    "joiner": "joiner-epoch-99-avg-1.int8.onnx",
    "tokens": "tokens.txt",
}
# 聞き取りで優先する語（Whisper の手がかりの文と同じ役目）。強さ 2.0 で、調整に使っていない文の
# 読みの誤りが 3.1% → 2.7% に減った。走行の語は入れない（聞き違いで動き出さないように）
HOTWORDS = (
    "名前",
    "緊急停止",
    "ボタン",
    "ハンドル",
    "カメラ",
    "センサー",
    "電池",
    "コントロールセンター",
    "マニュアル",
    "録画",
    "天気",
    "ニュース",
    "右",
    "左",
)
HOTWORDS_SCORE = 2.0
# ReazonSpeech に渡す前に、声の前へ足す無音。押してすぐ話すと、前に無音がなく、マイクが開くまでの
# 約0.15〜0.25秒で頭も切れる。そのままだと「止まって」が「待って」「えっ」になった。
# 合成音声で比べた（2026-12-31、0.25秒より 0.5秒が良い）: 頭を 0〜0.1秒 切った「止まって」45回で、
# 止まる言葉と分かったのは 18回 → 43回。前に無音のない普段の文の、読みの誤りは 32.0% → 4.9%
LEAD_SILENCE_SECONDS = 0.5
ASR_THREADS = 4
# ReazonSpeech は「？」を付けない。質問の終わり方なら補う（Agent は「？」も質問の手がかりにする）。
# 「止まって」「曲がって」のような頼みごとに付けないよう、「って」は質問の終わり方に入れない
QUESTION_END = re.compile(
    r"(か|の|かな|っけ|は|どこ|何|なに|いつ|誰|だれ|どう|どれ|いくつ|いくら|なんで|なぜ)$"
)
GREETING_END = re.compile(r"(こんにちは|こんばんは)$")
# 短すぎる録音は押し間違いとみなす
MIN_SECONDS = 0.4
# これより短く押して離したら、押し続けずに話す（話し終わりを自動で見つける）
CLICK_SECONDS = 0.4
# 押してからこの時間、声がなければ録音をやめる
NO_SPEECH_SECONDS = 6.0
MAX_SECONDS = 30.0
# これより小さい音は声として扱わない。無音から文を作る誤認識を防ぐ
MIN_PEAK = 0.005
# 内蔵マイクの音が小さいので、ピークがこの値になるまで大きくする
TARGET_PEAK = 0.5
MAX_GAIN = 30.0
# よく使う言い回しを手がかりとして渡す。手がかりがないと「止まって」が
# 「ご視聴ありがとうございました。」になることがあった（2026-11-07、合成音声で確認）。
# 聞き取れない時に手がかりの文がそのまま出ることがあるので、動く指示は入れない
# 会話の話題の語を並べると、合成音声の評価で文字の誤りが減った（2026-11-25、src.voice.eval_asr）。
# 聞き取れない時にこの文がそのまま出ても車が動かないよう、走行の語（前進、後退など）は入れない。
# 「止まって」は、手がかりがないと別の文になった（2026-11-07）ので残す
INITIAL_PROMPT = (
    "PiCar-X というロボットカーとの会話。止まって。話題の例: 名前、緊急停止、ボタン、右、左、"
    "ハンドル、カメラ、センサー、電池、コントロールセンター、マニュアル、録画、天気、ニュース。"
)

VOICE_EXTRA_HINT = "音声入力には `uv sync --extra voice` が必要です"
TOO_SHORT = "短すぎて聞き取れませんでした。ボタンを押したまま話してください。"
TOO_QUIET = "声が小さくて聞き取れませんでした。マイクに近づいて話してください。"
NOT_HEARD = "聞き取れませんでした。もう一度お願いします。"
NO_SPEECH = "声が聞こえなかったので、録音をやめました。"


class Transcript(NamedTuple):
    """文字起こしの結果。`text` が空の時は `problem` に利用者へ伝える文がある"""

    text: str
    problem: Optional[str] = None
    seconds: float = 0.0


def normalize(audio):
    """ピークを揃える。増幅は上限までにして、雑音だけを大きくしすぎない"""
    import numpy as np

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak <= 0:
        return audio
    gain = min(TARGET_PEAK / peak, MAX_GAIN)
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def check_audio(audio) -> Optional[str]:
    """文字起こしに回す前の確認。問題があれば利用者へ伝える文を返す"""
    import numpy as np

    if len(audio) < MIN_SECONDS * SAMPLE_RATE:
        return TOO_SHORT
    if float(np.max(np.abs(audio))) < MIN_PEAK:
        return TOO_QUIET
    return None


class Recorder:
    """start から stop までを録音する"""

    def __init__(self, stream_factory: Optional[Callable] = None):
        self._stream_factory = stream_factory
        self._chunks: List = []
        self._lock = threading.Lock()
        self._stream = None

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self._stream is not None:
            return
        with self._lock:
            self._chunks = []
        factory = self._stream_factory or _default_stream
        self._stream = factory(self._on_audio)
        self._stream.start()

    def stop(self):
        """録音を止めて音声を返す。録音していなければ空の配列を返す"""
        import numpy as np

        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        with self._lock:
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(chunks).astype(np.float32)
        return audio[: int(MAX_SECONDS * SAMPLE_RATE)]

    def recent(self, seconds: float):
        """録音を続けたまま、直近の音声を返す"""
        import numpy as np

        need, chunks = int(seconds * SAMPLE_RATE), []
        with self._lock:
            for chunk in reversed(self._chunks):
                chunks.append(chunk)
                need -= len(chunk)
                if need <= 0:
                    break
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks[::-1]).astype(np.float32)[-int(seconds * SAMPLE_RATE) :]

    def _on_audio(self, data, frames, time, status) -> None:
        with self._lock:
            self._chunks.append(data[:, 0].copy())


def _default_stream(callback):
    import sounddevice as sd

    return sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback)


class SpeechEnd:
    """話し終わりを見つける。声かどうかは、faster-whisper に入っている Silero VAD で見分ける。

    合成した声90例（静か、内蔵マイク、雑音と早口）で比べて決めた（2026-12-23）。0.8秒までの
    言いよどみで切ったのは0例、声のない雑音を声と言ったのは0例、話し終わりから約1秒で気づく。
    人の声では、まだ測っていない。長く考えながら話す時は、ボタンを押し続ければ切れない
    """

    WINDOW_SECONDS = 3.0
    QUIET_SECONDS = 0.8  # これだけ静かなら話し終わり
    THRESHOLD = 0.3  # 声らしさ。0.5 では、0.8秒の間で1例切れた
    MIN_SPEECH_SECONDS = 0.2  # これより短い音（物音）は声としない
    FRAME = 512  # Silero VAD が1回に見る長さ

    def __init__(self, vad_factory: Optional[Callable] = None):
        self._vad_factory = vad_factory or _load_vad
        self._vad: Optional[Callable] = None
        self.heard = False

    @property
    def ready(self) -> bool:
        return self._vad is not None

    def load(self) -> None:
        """モデルを読み込む。GUI の起動時に別スレッドで呼ぶ"""
        import numpy as np

        vad = self._vad_factory()
        vad(np.zeros(self.FRAME, dtype=np.float32))  # 最初の1回は遅いので、先に済ませる
        self._vad = vad

    def start(self) -> None:
        self.heard = False

    def ended(self, recent) -> bool:
        """直近の音声（WINDOW_SECONDS）を見て、話し終わったか。声が始まるまでは False"""
        import numpy as np

        usable = len(recent) // self.FRAME * self.FRAME
        if not usable or self._vad is None:
            return False
        voiced = np.ravel(self._vad(normalize(recent[-usable:]))) >= self.THRESHOLD
        frame_seconds = self.FRAME / SAMPLE_RATE
        self.heard = self.heard or voiced.sum() * frame_seconds >= self.MIN_SPEECH_SECONDS
        last = np.flatnonzero(voiced)
        quiet = len(voiced) - 1 - last[-1] if len(last) else len(voiced)
        return self.heard and quiet * frame_seconds >= self.QUIET_SECONDS


def _load_vad() -> Callable:
    from faster_whisper.vad import get_vad_model

    return get_vad_model()


def add_question_mark(text: str) -> str:
    """句読点のない文字起こしで、質問の終わり方なら「？」を付ける"""
    if not text or text[-1] in "。．.？?！!、":
        return text
    if QUESTION_END.search(text) and not GREETING_END.search(text):
        return text + "？"
    return text


class Transcriber:
    """ローカルで日本語を文字にする。モデルは最初に使う時に読み込む"""

    def __init__(self, model_name: Optional[str] = None, model_factory: Optional[Callable] = None):
        self.model_name = model_name or os.getenv(WHISPER_MODEL_ENV) or DEFAULT_WHISPER_MODEL
        self._model_factory = model_factory or _load_whisper
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """モデルを読み込む。数秒かかるので、GUI の起動時に別スレッドで呼ぶ"""
        with self._lock:
            if self._model is None:
                self._model = self._model_factory(self.model_name)

    def transcribe(self, audio) -> Transcript:
        problem = check_audio(audio)
        if problem:
            return Transcript("", problem)
        self.load()
        segments, _ = self._model.transcribe(
            normalize(audio),
            language="ja",
            beam_size=1,
            vad_filter=True,
            initial_prompt=INITIAL_PROMPT,
        )
        text = add_question_mark("".join(segment.text for segment in segments).strip())
        seconds = len(audio) / SAMPLE_RATE
        return Transcript(text, None if text else NOT_HEARD, seconds)


class _Segment(NamedTuple):
    text: str


class ReazonSpeech:
    """sherpa-onnx で ReazonSpeech を動かす。faster-whisper と同じ形の transcribe を持つ"""

    def __init__(self, recognizer):
        self._recognizer = recognizer

    def transcribe(self, audio, **_whisper_options):
        import numpy as np

        lead = np.zeros(int(LEAD_SILENCE_SECONDS * SAMPLE_RATE), dtype=np.float32)
        audio = np.concatenate([lead, audio])
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        self._recognizer.decode_stream(stream)
        return [_Segment(stream.result.text)], None


def _reazonspeech_files() -> dict:
    from huggingface_hub import hf_hub_download

    try:
        # ダウンロード済みなら、起動のたびに更新を確かめに行かない
        return {
            key: hf_hub_download(REAZONSPEECH_REPO, name, local_files_only=True)
            for key, name in REAZONSPEECH_FILES.items()
        }
    except Exception:
        return {
            key: hf_hub_download(REAZONSPEECH_REPO, name)
            for key, name in REAZONSPEECH_FILES.items()
        }


def _load_reazonspeech() -> ReazonSpeech:
    import tempfile

    import sherpa_onnx

    files = _reazonspeech_files()
    hotwords = Path(tempfile.gettempdir()) / "picarx_hotwords.txt"
    hotwords.write_text("\n".join(HOTWORDS) + "\n", encoding="utf-8")
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=files["encoder"],
        decoder=files["decoder"],
        joiner=files["joiner"],
        tokens=files["tokens"],
        num_threads=ASR_THREADS,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="modified_beam_search",
        max_active_paths=4,
        hotwords_file=str(hotwords),
        hotwords_score=HOTWORDS_SCORE,
        modeling_unit="cjkchar",
    )
    return ReazonSpeech(recognizer)


def _load_whisper(name: str):
    if name == REAZONSPEECH:
        try:
            return _load_reazonspeech()
        except ImportError:
            # sherpa-onnx がない環境では、これまでどおり Whisper を使う
            name = WHISPER_FALLBACK_MODEL
    from faster_whisper import WhisperModel

    try:
        # ダウンロード済みなら、起動のたびに更新を確かめに行かない
        return WhisperModel(name, device="cpu", compute_type="int8", local_files_only=True)
    except Exception:
        return WhisperModel(name, device="cpu", compute_type="int8")
