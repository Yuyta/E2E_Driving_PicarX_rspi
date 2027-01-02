import asyncio
import base64
import importlib.util
import sqlite3
import sys
import threading
import time
from collections import deque

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src import qt_theme as theme
from src.agents.face_user import ACKNOWLEDGEMENT as FACE_ACKNOWLEDGEMENT
from src.agents.face_user import asks_to_face
from src.agents.place_talk import LOCAL_ONLY
from src.agents.stop_intent import StopIntent, parse_stop_intent
from src.config import ModelPreset, settings
from src.gui import messages
from src.gui.async_runner import AsyncRunner
from src.i18n import tr
from src.memory.events import EventRecorder
from src.memory.store import get_memory_store
from src.metrics import turn_timing
from src.metrics.turn_timing import (
    ACK_AUDIO,
    REPLY_AUDIO,
    REPLY_READY,
    STOPPED,
    TurnTiming,
    track_route,
)
from src.models import MIN_MOVING_SPEED, DriveDirection
from src.picarx_client.client import PicarxClient
from src.qt_theme import APP_STYLE
from src.vision.local_vlm import ACKNOWLEDGEMENT, is_look_question, shared_vision
from src.voice.breath import preload as preload_breath
from src.voice.listener import (
    CLICK_SECONDS,
    MAX_SECONDS,
    NO_SPEECH,
    NO_SPEECH_SECONDS,
    VOICE_EXTRA_HINT,
    Recorder,
    SpeechEnd,
    Transcriber,
)
from src.voice.speaker import Speaker

AGENT_TIMEOUT_SEC = 60.0
# ローカル LLM は最初の読み込みに時間がかかる
LOCAL_AGENT_TIMEOUT_SEC = 120.0
# PC の CPU で動かすモデル。Gemini が使えない時の切り替え先にはならない
LOCAL_PRESETS = (ModelPreset.OLLAMA_LOCAL, ModelPreset.NEURACPU)
MODEL_LABELS = {ModelPreset.NEURACPU: tr("NeuraCPU（CPU・資料と Web を自動で検索）")}
# 検索の準備中に聞かれた質問の答えは、会話がこの秒数だけ静かになってから話す
# （考え中・録音中・読み上げ中でなく、最後の発言や返事から数秒たってから）
DEFERRED_GAP_SEC = 3.0
DEFERRED_POLL_SEC = 0.5
# 手動操作の1回分。車が動く最低の速度で、5cm ほど進む時間（2026-12-31 に測った。0.4 秒だと約12cm）
MANUAL_DRIVE_MS = 250
TALK_LABEL = tr("🎤 押して話す")
# 1回押して話している間に、話し終わったかを見る間隔。1回の計算は約5ミリ秒
LISTEN_CHECK_MS = 100


def preset_name(preset: ModelPreset) -> str:
    return MODEL_LABELS.get(preset, preset.value)


class PicarxMainWindow(QMainWindow):
    """PiCar-X ローカルPC管理GUI（デスクトップアプリ）"""

    # 背景スレッドからUIスレッドへ処理を渡すためのシグナル
    _ui_call = Signal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PiCar-X Agentic AI Controller")
        self.resize(1180, 820)

        self.client = PicarxClient()
        self._speaker = Speaker(self.client, on_error=self._on_speech_stop_failed)
        # 読点を足す処理の読み込みに約0.5秒かかるので、最初の返事の前に済ませておく
        threading.Thread(target=preload_breath, daemon=True).start()
        self._events = EventRecorder(self.client, lambda: get_memory_store())
        self._event_error = None
        self.current_model = settings.default_model
        self._agent_graph = None
        self._agent_model = None
        self._chat_messages = []
        self._camera_request_active = False
        self._emergency_active = False
        # 緊急停止と解除を最後に送った時刻。それより前に聞いた状態で表示を戻さないため
        self._emergency_changed_at = 0.0

        self._runner = AsyncRunner()
        self._ui_call.connect(self._run_on_ui, Qt.QueuedConnection)

        self._recorder = None
        self._speech_end = SpeechEnd()
        self._talk_started = 0.0
        # 1回押して話している間だけ、話し終わったかを見る
        self._listen_timer = QTimer(self)
        self._listen_timer.setInterval(LISTEN_CHECK_MS)
        self._listen_timer.timeout.connect(self._check_speech_end)
        self._transcriber = None
        # 次に始まる会話の応答時間。入力を受けた時に作り、Agent の処理へ渡す
        self._turn_timing = None
        # 会話の切れ目を知るため: 考え中の Agent のターンの数と、最後に話した・話しかけられた時刻
        self._turns_in_flight = 0
        self._last_activity = 0.0
        # 検索の準備ができてから答える質問の答え（利用者の発言, Reply）と、それを話す処理
        self._deferred_replies = deque()
        self._deferred_delivery = None

        self._init_ui()
        self._init_timer()
        self._init_voice()
        self._warm_up_vision()
        self._warm_up_model(self.current_model)

    def _init_ui(self):
        self.setStyleSheet(APP_STYLE)
        self.setWindowTitle(tr("会話・手動操作 — PiCar-X"))
        self.setMinimumSize(980, 700)
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        page = QVBoxLayout(central_widget)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)

        # 上の帯: 画面の名前、安全の状態、緊急停止（いつでも押せる場所に置く）
        bar, bar_right = theme.header(
            tr("会話・手動操作"), tr("PiCar-X と話す・カメラを見る・手で動かす")
        )
        # つながるまでは「安全」と言わない
        self.lbl_safety = theme.pill(messages.CHECKING)
        bar_right.addWidget(self.lbl_safety)
        header_stop = QPushButton(tr("■ 緊急停止"))
        header_stop.setObjectName("estop")
        header_stop.setToolTip(tr("車体を止めます。解除するまで走行を受け付けません"))
        header_stop.clicked.connect(self._on_emergency_stop)
        bar_right.addWidget(header_stop)
        page.addWidget(bar)

        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)
        page.addLayout(main_layout, 1)

        # 左の列: カメラとセンサー、手動操作
        left_layout = QVBoxLayout()
        left_layout.setSpacing(14)
        left_layout.setContentsMargins(0, 0, 6, 0)

        camera_group = QGroupBox(tr("車の今"))
        camera_group.setObjectName("cameraGroup")
        camera_layout = QVBoxLayout(camera_group)
        camera_layout.setSpacing(10)
        self.camera_label = QLabel(tr("カメラに接続しています…"))
        self.camera_label.setObjectName("cameraPreview")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setWordWrap(True)
        # 画像の大きさで列の幅が変わらないようにする
        self.camera_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.camera_label.setMinimumHeight(200)
        self.camera_label.setMaximumHeight(280)
        self.camera_label.setStyleSheet(
            f"background: {theme.CAMERA_BG}; color: #8d93a0; border-radius: 10px;"
        )
        camera_layout.addWidget(self.camera_label)

        sensor_layout = QHBoxLayout()
        sensor_layout.setSpacing(8)
        self.lbl_distance = QLabel("—")
        self.lbl_floor = QLabel("—")
        self.lbl_battery = QLabel("—")
        for label, value in (
            (tr("前方の距離"), self.lbl_distance),
            (tr("床"), self.lbl_floor),
            (tr("電池"), self.lbl_battery),
        ):
            sensor_layout.addWidget(theme.tile(label, value, small=True), 1)
        camera_layout.addLayout(sensor_layout)
        left_layout.addWidget(camera_group)

        control_group = QGroupBox(tr("手動操作"))
        control_group.setObjectName("manualControlsGroup")
        grid = QGridLayout(control_group)
        grid.setSpacing(8)

        def pad(text, tip, name, action):
            button = QPushButton(text)
            button.setObjectName("pad")
            button.setToolTip(tip)
            button.setAccessibleName(name)
            button.setFixedSize(84, 50)
            button.clicked.connect(lambda: self._manual(name, action))
            return button

        speed, seconds = MIN_MOVING_SPEED, MANUAL_DRIVE_MS / 1000
        pads = (
            (
                "▲",
                tr(f"前進（速さ {speed}、{seconds:g} 秒）"),
                tr("前進"),
                0,
                1,
                DriveDirection.FORWARD,
            ),
            ("◀", tr("舵を左へ"), tr("舵を左へ"), 1, 0, -30),
            ("●", tr("舵を中央へ"), tr("舵を中央へ"), 1, 1, 0),
            ("▶", tr("舵を右へ"), tr("舵を右へ"), 1, 2, 30),
            (
                "▼",
                tr(f"後退（速さ {speed}、{seconds:g} 秒）"),
                tr("後退"),
                2,
                1,
                DriveDirection.BACKWARD,
            ),
        )
        pad_grid = QGridLayout()
        pad_grid.setSpacing(8)
        for text, tip, name, row, column, value in pads:
            if isinstance(value, DriveDirection):

                def action(direction=value):
                    return self.client.move(direction, speed, MANUAL_DRIVE_MS)
            else:

                def action(angle=value):
                    return self.client.steer(angle)

            pad_grid.addWidget(pad(text, tip, name, action), row, column)
        pad_row = QHBoxLayout()
        pad_row.addStretch(1)
        pad_row.addLayout(pad_grid)
        pad_row.addStretch(1)
        grid.addLayout(pad_row, 0, 0)

        # 押した結果をボタンのすぐ下に出す（動かない理由を探さなくて済むように）
        self.lbl_manual = QLabel(tr("▲▼ は押すたびに少しだけ動きます"))
        self.lbl_manual.setObjectName("hint")
        self.lbl_manual.setAlignment(Qt.AlignCenter)
        self.lbl_manual.setWordWrap(True)
        grid.addWidget(self.lbl_manual, 1, 0)

        # 緊急停止は上の帯にだけ置く。解除は、止まっている時に目立たせる
        self.btn_reset = QPushButton(tr("緊急停止を解除"))
        self.btn_reset.clicked.connect(self._on_emergency_reset)
        btn_calibrate = QPushButton(tr("床を校正"))
        btn_calibrate.setToolTip(tr("車体を床に置いた状態で、段差検知の基準を測ります"))
        btn_calibrate.clicked.connect(self._on_calibrate_floor)
        actions = QHBoxLayout()
        actions.addWidget(self.btn_reset)
        actions.addWidget(btn_calibrate)
        grid.addLayout(actions, 2, 0)
        left_layout.addWidget(control_group)
        left_layout.addStretch(1)

        left_content = QWidget()
        left_content.setLayout(left_layout)
        left_scroll = QScrollArea()
        left_scroll.setObjectName("controlColumnScrollArea")
        left_scroll.setFrameShape(QScrollArea.NoFrame)
        left_scroll.setSizeAdjustPolicy(QAbstractScrollArea.AdjustIgnored)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setWidget(left_content)
        main_layout.addWidget(left_scroll, 2)

        # 右の列: 会話と Agent の考えた過程
        chat_group = QGroupBox(tr("会話"))
        chat_group.setObjectName("chatGroup")
        chat_vbox = QVBoxLayout(chat_group)
        chat_vbox.setSpacing(10)

        model_layout = QHBoxLayout()
        model_label = QLabel(tr("使うモデル"))
        model_label.setObjectName("muted")
        model_layout.addWidget(model_label)
        self.model_combo = QComboBox()
        for preset in ModelPreset:
            is_default = tr("（既定）") if preset == settings.default_model else ""
            self.model_combo.addItem(f"{preset_name(preset)}{is_default}", preset)
        # 一覧の先頭ではなく、実際に使う既定のモデルを表示する
        self.model_combo.setCurrentIndex(self.model_combo.findData(self.current_model))
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_layout.addWidget(self.model_combo, 1)
        chat_vbox.addLayout(model_layout)

        self.chat_history = QTextEdit()
        self.chat_history.setObjectName("chatHistory")
        self.chat_history.setReadOnly(True)
        # 会話・エージェントログの肥大化で、長時間利用時の再描画が遅くなるのを防ぐ。
        self.chat_history.document().setMaximumBlockCount(4000)
        self.chat_history.document().setDefaultStyleSheet(
            f"b {{ color: {theme.ACCENT_HOVER}; }} i {{ color: {theme.MUTED}; }}"
        )
        self.chat_history.setPlaceholderText(
            tr("下の欄に入力するか、「🎤 押して話す」を押して話しかけてください")
        )
        chat_vbox.addWidget(self.chat_history)

        input_layout = QHBoxLayout()
        input_layout.setSpacing(8)
        self.chat_input = QLineEdit()
        self.chat_input.setObjectName("chatInput")
        self.chat_input.setPlaceholderText(tr("話しかける（例: 前の障害物までの距離を測って）"))
        self.chat_input.returnPressed.connect(self._on_send_chat)
        input_layout.addWidget(self.chat_input, 1)

        btn_send = QPushButton(tr("送信"))
        btn_send.setObjectName("primary")
        btn_send.clicked.connect(self._on_send_chat)
        input_layout.addWidget(btn_send)

        # 会話は PC のマイクで聞く。車のマイクは、測定の合図だけに使う
        self.btn_talk = QPushButton(TALK_LABEL)
        self.btn_talk.setObjectName("talk")
        self.btn_talk.setToolTip(
            tr(
                "1回押して話すと、話し終わった時に自動で送ります。\n"
                "押し続けて話し、離した時に送ることもできます。"
            )
        )
        self.btn_talk.pressed.connect(self._on_talk_pressed)
        self.btn_talk.released.connect(self._on_talk_released)
        input_layout.addWidget(self.btn_talk)
        chat_vbox.addLayout(input_layout)

        main_layout.addWidget(chat_group, 3)

    def _init_timer(self):
        # センサー値の定期取得（2秒間隔でトークン・帯域節約）
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll_telemetry)
        self.poll_timer.start(2000)

        self.camera_timer = QTimer(self)
        self.camera_timer.timeout.connect(self._on_camera_tick)
        self.camera_timer.start(1000)

    def _on_model_changed(self, index: int):
        preset = self._coerce_model_preset(self.model_combo.itemData(index))
        if preset:
            self.current_model = preset
            self._agent_graph = None
            self._agent_model = None
            self.chat_history.append(
                messages.note_html(tr(f"モデルを {preset_name(preset)} に切り替えました"))
            )
            self._warm_up_model(preset)

    @staticmethod
    def _coerce_model_preset(value):
        if isinstance(value, ModelPreset):
            return value
        try:
            return ModelPreset(value)
        except (TypeError, ValueError):
            return None

    def _poll_telemetry(self):
        asked_at = time.monotonic()

        async def task():
            try:
                status = await self.client.get_status()
            except Exception:
                self._ui(lambda: self._show_status(None, asked_at))
                return
            self._ui(lambda: self._show_status(status, asked_at))
            await self._record_events()

        self._async_call(task())

    async def _record_events(self):
        """安全イベントを記憶へ保存する。失敗は内容が変わった時だけ表示する。"""
        try:
            await self._events.poll()
        except (OSError, sqlite3.Error, httpx.HTTPError, ValueError) as error:
            message = str(error)
            if message != self._event_error:
                self._event_error = message
                self._append_chat(
                    messages.error_html(tr(f"出来事を記憶に保存できません: {message}"))
                )
        else:
            self._event_error = None

    def _show_status(self, status, asked_at: float) -> None:
        self.lbl_distance.setText(messages.distance_text(status))
        self.lbl_floor.setText(messages.floor_text(status))
        self.lbl_battery.setText(messages.battery_text(status))
        if status is not None and asked_at > self._emergency_changed_at:
            self._emergency_active = status.emergency_stop
            theme.set_object_name(self.btn_reset, "primary" if status.emergency_stop else "")
        # つながらない間も、緊急停止したことは表示に残す
        if self._emergency_active:
            self._set_safety(messages.EMERGENCY, "bad")
        elif status is None or not status.emergency_stop:
            self._set_safety(*messages.safety_state(status))

    def _set_safety(self, text: str, level: str) -> None:
        self.lbl_safety.setText(text)
        theme.set_level(self.lbl_safety, level)

    def _manual(self, name: str, action) -> None:
        """手動操作を送り、結果をボタンの下に出す"""

        async def task():
            try:
                await action()
            except Exception as exc:
                text, level = tr(f"{name}できません: {messages.explain(exc)}"), "bad"
            else:
                text, level = tr(f"{name}を送りました"), ""
            self._ui(lambda: self._show_manual(text, level))

        self._async_call(task())

    def _show_manual(self, text: str, level: str) -> None:
        self.lbl_manual.setText(text)
        theme.set_level(self.lbl_manual, level)

    def _on_emergency_stop(self):
        # LLMの処理や共有イベントループの状態に左右されないよう、専用スレッドで送信する
        threading.Thread(target=self._send_emergency_stop, daemon=True).start()
        self._speaker.interrupt()

    def _on_speech_stop_failed(self, error):
        self._append_chat(
            messages.error_html(tr(f"読み上げを止められません: {messages.explain(error)}"))
        )

    def _send_emergency_stop(self):
        try:
            self.client.emergency_stop_sync()
        except Exception as exc:
            error = exc
            self._ui(
                lambda: self._append_chat(
                    messages.error_html(
                        tr(
                            f"緊急停止に失敗しました: {messages.explain(error)}。"
                            "車が動いていたら、車体の電源を切ってください"
                        )
                    )
                )
            )
        else:
            self._ui(self._show_emergency_active)

    def _show_emergency_active(self):
        self._emergency_active = True
        self._emergency_changed_at = time.monotonic()
        self._set_safety(messages.EMERGENCY, "bad")
        theme.set_object_name(self.btn_reset, "primary")

    def _on_emergency_reset(self):
        async def task():
            try:
                await self.client.reset_emergency_stop()
            except Exception as exc:
                error = exc
                self._ui(
                    lambda: self._append_chat(
                        messages.error_html(
                            tr(f"緊急停止を解除できません: {messages.explain(error)}")
                        )
                    )
                )
            else:
                self._ui(self._show_emergency_cleared)

        self._async_call(task())

    def _on_calibrate_floor(self):
        async def task():
            try:
                await self.client.calibrate_floor()
            except Exception as exc:
                error = exc
                self._ui(
                    lambda: self._append_chat(
                        messages.error_html(tr(f"床を校正できません: {messages.explain(error)}"))
                    )
                )
            else:
                self._ui(lambda: self._append_chat(messages.note_html(tr("床を校正しました"))))

        self._async_call(task())

    def _show_emergency_cleared(self):
        self._emergency_active = False
        self._emergency_changed_at = time.monotonic()
        # 走れるかどうかは、次に車へ聞いた状態で決める
        self._set_safety(messages.CHECKING, "")
        theme.set_object_name(self.btn_reset, "")

    def _on_camera_tick(self):
        # 最小化している間は、見ていない画像のために Pi と通信しない
        if self.isMinimized() or not self.isVisible():
            return
        self._refresh_camera()

    def _refresh_camera(self):
        if self._camera_request_active:
            return
        self._camera_request_active = True

        async def task():
            try:
                data = await self.client.get_camera_snapshot()
                image = QImage.fromData(base64.b64decode(data.image_base64), "JPEG")
                if image.isNull():
                    raise ValueError(tr("Pi側から有効なJPEG画像が返されませんでした"))
                self._ui(lambda: self._show_camera(image))
            except Exception as e:
                message = tr(f"カメラの画像を取得できません\n{messages.explain(e)}")
                self._ui(lambda: self.camera_label.setText(message))
            finally:
                self._camera_request_active = False

        self._async_call(task())

    def _show_camera(self, image: QImage) -> None:
        """縦横の比を変えずに、枠に収まる大きさで出す"""
        self.camera_label.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.camera_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    def _init_voice(self):
        """音声入力を準備する。必要なライブラリがなければボタンを無効にする"""
        if not all(importlib.util.find_spec(name) for name in ("sounddevice", "faster_whisper")):
            self.btn_talk.setEnabled(False)
            self.btn_talk.setToolTip(VOICE_EXTRA_HINT)
            return
        self._recorder = Recorder()
        self._transcriber = Transcriber()
        # モデルの読み込みに数秒かかるので、最初に話す前に済ませておく
        threading.Thread(target=self._preload_transcriber, daemon=True).start()

    def _preload_transcriber(self):
        try:
            self._transcriber.load()
        except Exception as error:
            message = str(error)
            self._append_chat(messages.error_html(tr(f"音声認識を準備できません: {message}")))
            return
        try:
            self._speech_end.load()
        except Exception as error:
            # 押し続ければ話せるので、使い方だけを伝える
            note = tr(
                f"話し終わりを自動で見つけられないので、ボタンを押し続けて話してください: {error}"
            )
            self._append_chat(messages.note_html(note))

    def _on_talk_pressed(self):
        if self._recorder is None:
            self._append_chat(messages.error_html(VOICE_EXTRA_HINT))
            return
        if self._listen_timer.isActive():
            # 話している途中にもう一度押したら、そこまでをすぐ送る。ダブルクリックでは送らない
            if time.monotonic() - self._talk_started > 2 * CLICK_SECONDS:
                self._finish_talk()
            return
        # 話し始めたら、読み上げ中の返事を止める
        self._speaker.interrupt()
        self._last_activity = time.monotonic()
        try:
            self._recorder.start()
        except Exception as error:
            self._append_chat(messages.error_html(tr(f"マイクを使えません: {error}")))
            return
        self._talk_started = time.monotonic()
        self._show_talk(tr("● 録音中（離すと送信）"))

    def _on_talk_released(self):
        if self._recorder is None or not self._recorder.recording or self._listen_timer.isActive():
            return
        if time.monotonic() - self._talk_started < CLICK_SECONDS and self._speech_end.ready:
            self._speech_end.start()
            self._listen_timer.start()
            self._show_talk(tr("● 聞いています（話し終わると送信）"))
            return
        self._finish_talk()

    def _check_speech_end(self):
        """1回押して話している間、話し終わったら送る。声がなければやめる"""
        elapsed = time.monotonic() - self._talk_started
        if self._speech_end.ended(self._recorder.recent(SpeechEnd.WINDOW_SECONDS)):
            self._finish_talk(quiet=SpeechEnd.QUIET_SECONDS)
        elif elapsed >= MAX_SECONDS:
            self._finish_talk()
        elif elapsed >= NO_SPEECH_SECONDS and not self._speech_end.heard:
            self._stop_recording()
            self._append_chat(messages.note_html(NO_SPEECH))

    def _show_talk(self, label):
        """ボタンの文字。録音している間は色も変えて、聞いていることが分かるようにする"""
        self.btn_talk.setText(label)
        theme.set_property(self.btn_talk, "recording", "false" if label == TALK_LABEL else "true")

    def _stop_recording(self):
        self._listen_timer.stop()
        self._show_talk(TALK_LABEL)
        return self._recorder.stop()

    def _finish_talk(self, quiet=0.0):
        """録音を止めて文字にし、送る。`quiet` は話し終わってからの秒数（応答時間に含める）"""
        audio = self._stop_recording()
        released = time.monotonic() - quiet
        transcriber = self._transcriber

        async def task():
            try:
                result = await asyncio.to_thread(transcriber.transcribe, audio)
                stt_sec = round(time.monotonic() - released, 3)
            except Exception as error:
                message = str(error)
                self._append_chat(messages.error_html(tr(f"声を文字にできません: {message}")))
                return
            if result.problem:
                self._append_chat(messages.note_html(result.problem))
                return
            sent = "auto" if quiet else "button"
            timing = TurnTiming("voice", started=released, stt_sec=stt_sec, sent=sent)
            self._ui(lambda: self._submit_text(result.text, voice=True, timing=timing))

        self._async_call(task())

    def _on_send_chat(self):
        text = self.chat_input.text().strip()
        if not text:
            return
        self.chat_input.clear()
        self._submit_text(text)

    def _submit_text(self, text, voice=False, timing=None):
        """文字入力と音声入力の共通の入口"""
        self._turn_timing = timing or TurnTiming("voice" if voice else "text")
        label = f"{messages.YOU} (🎤)" if voice else messages.YOU
        self.chat_history.append(messages.chat_html(label, text))
        # 話しかけられたら、前の返事の読み上げを止める
        self._speaker.interrupt()
        self._last_activity = time.monotonic()

        intent = parse_stop_intent(text)
        if intent != StopIntent.NONE:
            # 共有のイベントループに左右されないよう、専用スレッドで送る
            threading.Thread(target=self._send_fast_stop, args=(text, intent), daemon=True).start()
            return
        self._start_agent_turn(text)

    def _take_turn_timing(self):
        timing, self._turn_timing = self._turn_timing, None
        return timing or TurnTiming("text")

    def _finish_turn_timing(self, timing, ok=True):
        """応答時間を保存して表示する。保存に失敗しても会話は止めない"""
        timing.ok = ok
        try:
            turn_timing.save(timing)
        except OSError as error:
            self._append_chat(messages.error_html(tr(f"応答時間を保存できません: {error}")))
        if ok and timing.summary():
            self._append_chat(messages.note_html(timing.summary()))

    def _send_fast_stop(self, text, intent):
        """LLM を通さず停止する。失敗や続きの指示があれば LLM へ渡す。"""
        timing = self._turn_timing
        try:
            stopped = self.client.stop_sync()
            if stopped and timing:
                timing.mark(STOPPED)
            failure = None if stopped else tr("Pi が停止を受け付けませんでした")
        except Exception as exc:
            stopped = False
            failure = messages.explain(exc)

        if stopped and intent == StopIntent.ONLY_STOP:
            self._ui(
                lambda: self._append_chat(messages.chat_html(messages.ROBOT, "停止しました。"))
            )
            self._remember_turn(text, "停止しました。")
            timing = self._take_turn_timing()
            timing.kind = "stop"

            async def speak_and_record():
                await self._say("停止しました。", timing, REPLY_AUDIO)
                self._finish_turn_timing(timing)

            self._async_call(speak_and_record())
            return
        if stopped:
            self._ui(
                lambda: self._append_chat(
                    messages.note_html(tr("停止しました。続きを考えています…"))
                )
            )
        else:
            self._ui(
                lambda: self._append_chat(
                    messages.error_html(tr(f"停止に失敗しました: {failure}。AI からも試します"))
                )
            )
        self._ui(lambda: self._start_agent_turn(text))

    def _start_agent_turn(self, text):
        timing = self._take_turn_timing()
        self.chat_history.append(
            messages.note_html(tr(f"考えています…（{preset_name(self.current_model)}）"))
        )
        if self._is_look_turn(text):
            timing.kind = "look"
            # 画像の認識に約10秒かかるので、先に返事をしておく
            self.chat_history.append(messages.chat_html(messages.ROBOT, ACKNOWLEDGEMENT))
            self._async_call(self._say(ACKNOWLEDGEMENT, timing, ACK_AUDIO))
            # Gemini が look を使うと決める前に見始める
            self._async_call(self._prefetch_look(text))
        elif asks_to_face(text):
            timing.kind = "look"
            # 見回して人を探すのに10秒以上かかるので、先に返事をしておく
            self.chat_history.append(messages.chat_html(messages.ROBOT, FACE_ACKNOWLEDGEMENT))
            self._async_call(self._say(FACE_ACKNOWLEDGEMENT, timing, ACK_AUDIO))

        async def task():
            self._turns_in_flight += 1
            try:
                await run_turn()
            finally:
                self._turns_in_flight -= 1
                self._last_activity = time.monotonic()

        async def run_turn():
            # このターンの道だけを受け取る（並行する別のターンの道と混ざらない）
            route = track_route()
            try:
                speech_text = self._speech_text_from_command(text)
                if speech_text is not None:
                    timing.kind = "speech_command"
                    self._remove_pending_user_message(text)
                    self._append_chat(messages.chat_html(messages.ROBOT, "発話します。"))
                    await self._say(speech_text, timing, REPLY_AUDIO)
                    self._finish_turn_timing(timing)
                    return

                from src.agents.graph import create_agent_graph

                if self._agent_graph is None or self._agent_model != self.current_model:
                    self._agent_graph = create_agent_graph(preset=self.current_model)
                    self._agent_model = self.current_model
                    # NeuraCPU は検索の準備中に聞かれた質問に、準備ができてからあとで答える
                    set_handler = getattr(self._agent_graph, "set_deferred_handler", None)
                    if callable(set_handler):
                        set_handler(self._on_deferred_reply)

                self._chat_messages.append(HumanMessage(content=text))
                result = await self._invoke_agent_with_recovery()
                timing.mark(REPLY_READY)
                # 切り替えた時は、実際に答えたモデルを記録する
                timing.model = self._agent_model.value if self._agent_model else None
                timing.route = route.value
                timing.intent, timing.intent_margin = route.intent, route.intent_margin
                history = result.get("messages", [])
                response, speech = self._reply_from_messages(history)
                self._chat_messages.extend(history[len(self._chat_messages) :])
                # 記憶は Gemini にも渡すので、場所と学習状況の話は残さない（どちらも元の記録がある）
                if not (history and history[-1].additional_kwargs.get(LOCAL_ONLY)):
                    self._remember_turn(text, speech)
                self._append_chat(messages.chat_html(messages.ROBOT, response))
                await self._say(speech, timing, REPLY_AUDIO)
                self._finish_turn_timing(timing)
            except asyncio.TimeoutError:
                self._remove_pending_user_message(text)
                self._append_chat(
                    messages.error_html(
                        tr("AI の返事が時間内に来ませんでした。もう一度話しかけてください")
                    )
                )
                self._finish_turn_timing(timing, ok=False)
            except Exception as exc:
                self._remove_pending_user_message(text)
                self._append_chat(messages.error_html(messages.explain(exc)))
                self._finish_turn_timing(timing, ok=False)

        self._async_call(task())

    @staticmethod
    def _warm_up_model(preset):
        """NeuraCPU は検索の準備（埋め込みモデルと索引）に数秒以上かかるので、選んだ時に始める。

        ほかの AI でも、担当外の案内に文の意味の近さを使うので、検索サーバーだけは起こす
        （PC の中で動き、外へは送らない。ローカル LLM は読み込まない）
        """
        from src.agents.research_agent import build_examples, warm_up_models
        from src.neuracpu.client import shared_client

        preload = warm_up_models if preset == ModelPreset.NEURACPU else None
        shared_client().warm_up(then=build_examples, preload=preload)

    def _is_look_turn(self, text):
        """カメラで見る発言か。NeuraCPU は「画面に何がある？」を資料の質問として扱う"""
        if not is_look_question(text):
            return False
        if self.current_model == ModelPreset.NEURACPU:
            from src.agents.utterance_rules import LOCAL_CUES

            return not LOCAL_CUES.search(text)
        return True

    def _warm_up_vision(self):
        """見る質問の VLM は読み込みに約5.6秒かかるので、起動時に読み込んでおく"""
        self._async_call(shared_vision().warm_up())

    @staticmethod
    async def _prefetch_look(text):
        shared_vision().prefetch(text)

    def _on_deferred_reply(self, said, reply):
        """検索の準備中に聞かれた質問の答え（Agent の背景のタスクから呼ばれる）。

        すぐには話さず、前の会話が終わって数秒たってから、聞かれた順に話す
        """
        self._deferred_replies.append((said, reply))
        if self._deferred_delivery is None or self._deferred_delivery.done():
            self._deferred_delivery = asyncio.ensure_future(self._deliver_deferred())

    def _conversation_is_quiet(self, now):
        """考え中・録音中・読み上げ中でなく、最後の発言や返事から DEFERRED_GAP_SEC たったか"""
        recording = self._recorder is not None and self._recorder.recording
        if self._turns_in_flight or recording or self._speaker.sending():
            return False
        last = max(self._last_activity, self._speaker.busy_until)
        return now - last >= DEFERRED_GAP_SEC

    async def _deliver_deferred(self):
        while self._deferred_replies:
            while not self._conversation_is_quiet(time.monotonic()):
                await asyncio.sleep(DEFERRED_POLL_SEC)
            _, reply = self._deferred_replies.popleft()
            speech = reply.speech or reply.text
            self._append_chat(messages.chat_html(messages.ROBOT, reply.text))
            # 次の判断で、あとで答えた内容も会話の流れとして読む
            self._chat_messages.append(
                AIMessage(content=reply.text, additional_kwargs={"speech": speech})
            )
            self._remember_reply(speech)
            await self._say(speech)
            self._last_activity = time.monotonic()

    def _remember_reply(self, response):
        """あとで答えた返事を保存する（利用者の発言は聞かれた時に保存済み）"""
        try:
            get_memory_store().add_message("assistant", response)
        except (OSError, sqlite3.Error) as error:
            self._append_chat(messages.error_html(tr(f"会話を記憶に保存できません: {error}")))

    async def _say(self, text, timing=None, mark=None):
        """発話はすべて Speaker を通す。読み上げに失敗しても会話は続ける。"""
        on_first = (lambda: timing.mark(mark)) if timing and mark else None
        try:
            await self._speaker.say(text, on_first_sentence=on_first)
        except Exception as error:
            self._append_chat(
                messages.error_html(tr(f"読み上げできません: {messages.explain(error)}"))
            )

    @classmethod
    def _reply_from_messages(cls, messages):
        """画面に出す文章と、読み上げて記憶する文章を返す"""
        # 今の発言への返事だけを探す。前の返事まで戻ると、同じ話をもう一度してしまう
        message = None
        for candidate in reversed(messages):
            if isinstance(candidate, HumanMessage):
                break
            if isinstance(candidate, AIMessage) and candidate.content:
                message = candidate
                break
        if message is None:
            fallback = "応答を取得できませんでした。"
            return fallback, fallback
        response = cls._extract_response_text(message.content)
        return response, message.additional_kwargs.get("speech") or response

    def _remember_turn(self, user_text, response):
        """会話を保存する。保存に失敗しても応答は止めない。"""
        try:
            memory = get_memory_store()
            memory.add_message("user", user_text)
            memory.add_message("assistant", response)
        except (OSError, sqlite3.Error) as error:
            self._append_chat(messages.error_html(tr(f"会話を記憶に保存できません: {error}")))

    async def _invoke_agent_with_recovery(self):
        state = {"messages": self._chat_messages}
        config = {"recursion_limit": 20}

        async def invoke(timeout=AGENT_TIMEOUT_SEC):
            return await asyncio.wait_for(
                self._agent_graph.ainvoke(state, config=config), timeout=timeout
            )

        try:
            if self.current_model in LOCAL_PRESETS:
                return await invoke(LOCAL_AGENT_TIMEOUT_SEC)
            return await invoke()
        except Exception as error:
            if self.current_model in LOCAL_PRESETS or not self._is_model_unavailable(error):
                raise
            first_error = error

        # 混雑、応答なし、上限超過は、Flash-Lite なら答えられることがある。通信断は直らない
        if self._should_try_flash_lite(first_error):
            self._append_chat(
                messages.note_html(
                    tr("Gemini が混雑中か上限に達しています。Flash-Lite で答えます…")
                )
            )
            self._agent_graph = self._create_agent_graph(ModelPreset.GEMINI_FLASH_LITE)
            try:
                return await invoke()
            except Exception as error:
                if not self._is_model_unavailable(error):
                    raise

        self._append_chat(messages.note_html(tr("Gemini が使えないため、PC の中の AI で答えます…")))
        self._agent_graph = self._create_agent_graph(ModelPreset.OLLAMA_LOCAL)
        return await invoke(LOCAL_AGENT_TIMEOUT_SEC)

    @staticmethod
    def _is_model_busy(error):
        message = str(error).upper()
        return "503" in message or "UNAVAILABLE" in message or "高負荷" in message

    def _should_try_flash_lite(self, error):
        """Flash が使えない時も Flash-Lite は答えられた（2026-11-06）。

        混雑と応答なしのほか、無料枠の上限も対象にする。
        上限はモデルごとで、Flash は1日20回しかない。
        """
        if self.current_model == ModelPreset.GEMINI_FLASH_LITE:
            return False
        if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
            return True
        message = f"{type(error).__name__} {error}".upper()
        return self._is_model_busy(error) or any(
            word in message for word in ("TIMEOUT", "TIMED OUT", "429", "RESOURCE_EXHAUSTED")
        )

    @classmethod
    def _is_model_unavailable(cls, error):
        """別のモデルへ切り替えれば解決しそうなエラーかどうか"""
        if isinstance(error, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError)):
            return True
        message = f"{type(error).__name__} {error}".upper()
        return cls._is_model_busy(error) or any(
            word in message
            for word in (
                "429",
                "RESOURCE_EXHAUSTED",
                "QUOTA",
                "CONNECT",
                "TIMEOUT",
                "NAME RESOLUTION",
                "GETADDRINFO",
                "API_KEY",
                "API KEY",
            )
        )

    def _create_agent_graph(self, preset):
        from src.agents.graph import create_agent_graph

        self._agent_model = preset
        return create_agent_graph(preset=preset)

    def _remove_pending_user_message(self, text):
        if self._chat_messages and isinstance(self._chat_messages[-1], HumanMessage):
            if self._chat_messages[-1].content == text:
                self._chat_messages.pop()

    @staticmethod
    def _speech_text_from_command(command):
        normalized = command.strip()
        speech_prefixes = ("喋って", "しゃべって", "話して", "発話して")
        if not normalized.startswith(speech_prefixes):
            return None

        speech_text = normalized
        for prefix in speech_prefixes:
            if speech_text.startswith(prefix):
                speech_text = speech_text[len(prefix) :].strip()
                break

        if speech_text.startswith(("「", "『")) and speech_text.endswith(("」", "』")):
            speech_text = speech_text[1:-1].strip()
        return speech_text or "こんにちは。PiCar-Xです。"

    @staticmethod
    def _extract_response_text(content):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            return "\n".join(part for part in text_parts if part) or "応答を取得できませんでした。"
        return str(content)

    def _async_call(self, coro):
        """コルーチンを背景のイベントループで実行し、すぐに戻る"""
        return self._runner.submit(coro)

    def _ui(self, callback) -> None:
        """背景スレッドからUIスレッドで処理を実行する"""
        self._ui_call.emit(callback)

    @staticmethod
    def _run_on_ui(callback) -> None:
        callback()

    def _append_chat(self, html: str) -> None:
        self._ui(lambda: self.chat_history.append(html))

    def closeEvent(self, event):
        if self._recorder is not None and self._recorder.recording:
            self._stop_recording()
        self.poll_timer.stop()
        self.camera_timer.stop()
        self._runner.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = PicarxMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
