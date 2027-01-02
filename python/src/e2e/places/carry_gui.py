"""場所の画像を、車を手で持って集める画面（進行と判定は laps.py）

画面を見ていなくても進められるように、始まり、半分、終わりと1周ごとの結果を、手に持った車の声と
PC の音で知らせる。車輪は動かさない。画像は PC の中の `data/places/images/` だけに置く。

使い方:
    uv run python -m src.e2e.places.carry_gui
    uv run python -m src.e2e.places.carry_gui --place リビング
"""

import argparse
import asyncio
import queue
import sys
import threading
import time
from typing import List, Optional

import httpx
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src import qt_theme as theme
from src.e2e.places.graph import PlaceError, PlaceStore
from src.e2e.places.images import VisitWriter, default_images_dir, load_visits
from src.e2e.places.laps import DEFAULT_LAPS, LAP_SEC, MOVE_SEC, STALE_SEC, LapSession
from src.e2e.sound import beep
from src.i18n import tr
from src.picarx_client.client import PicarxClient

POLL_MS = 25
MAX_LAPS = 6
# 場所（地図のピン）を撮る（カメラの枠）
ICON = (
    '<path d="M2 7V4.5A2.5 2.5 0 0 1 4.5 2H7M17 2h2.5A2.5 2.5 0 0 1 22 4.5V7'
    'M22 17v2.5a2.5 2.5 0 0 1-2.5 2.5H17M7 22H4.5A2.5 2.5 0 0 1 2 19.5V17"/>'
    '<path d="M12 18.5s-4.8-4.4-4.8-8.2a4.8 4.8 0 0 1 9.6 0c0 3.8-4.8 8.2-4.8 8.2z"/>'
    '<circle cx="12" cy="10.3" r="1" fill="white"/>'
)
# 始まりは高い音を1回、終わりは下がる2回、やり直しは低い音を3回。声が聞こえなくても区別できる
SOUNDS = {
    "ready": ((660, 120),),
    "start": ((1320, 450),),
    "half": ((990, 120),),
    "good": ((990, 200), (660, 350)),
    "done": ((990, 200), (660, 200), (1320, 500)),
    "redo": ((440, 200), (440, 200), (440, 350)),
}


class CarVoice:
    """車のスピーカーへの発話。順に送り、失敗しても収集は止めない（PC の音は鳴る）"""

    def __init__(self, client):
        self._client = client
        self._queue: queue.Queue = queue.Queue()
        self.failed = False
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text: str) -> None:
        self._queue.put(text)

    def close(self) -> None:
        self._queue.put(None)

    def _run(self) -> None:
        while (text := self._queue.get()) is not None:
            try:
                asyncio.run(self._client.speak(text))
                self.failed = False
            except httpx.HTTPError:
                self.failed = True


class LapCard(QFrame):
    """1か所分の結果"""

    def __init__(self, number: int):
        super().__init__()
        self.setObjectName("tile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 10)
        layout.setSpacing(4)
        caption = QLabel(tr(f"{number}か所目"))
        caption.setObjectName("tileLabel")
        self.state = theme.pill(tr("まだ"))
        self.detail = QLabel("")
        self.detail.setObjectName("hint")
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(48)
        self.detail.setAlignment(Qt.AlignTop)
        for widget in (caption, self.state, self.detail):
            layout.addWidget(widget)

    def show_state(self, text: str, level: str = "", detail: str = "") -> None:
        if self.state.text() != text or self.state.property("level") != level:
            self.state.setText(text)
            theme.set_level(self.state, level)
        self.detail.setText(detail)


class CarryWindow(QMainWindow):
    def __init__(self, place: Optional[str] = None, client=None, store=None, images_dir=None):
        super().__init__()
        self.setWindowTitle(tr("場所の画像を集める — PiCar-X"))
        self.setWindowIcon(theme.icon_pixmap(ICON, theme.ACCENT, 64))
        self.resize(1080, 780)
        self.client = client or PicarxClient()
        self.store = store or PlaceStore()
        self.images_dir = images_dir or default_images_dir()
        self.voice = CarVoice(self.client)
        self.session: Optional[LapSession] = None
        self.cards: List[LapCard] = []
        self._saved: Optional[str] = None
        self._seq = 0
        self._last_frame = float("-inf")
        self._build()
        self._reload_places(place)
        self._show_cards()
        self.stream = self.client.open_camera_stream()
        self.stream.start()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(POLL_MS)

    # ------------------------------------------------------------------ 画面

    def _build(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        bar, right = theme.header(
            tr("場所の画像を集める"),
            tr("車を床の高さで持ち、合図に合わせて1か所ずつ1周する"),
            icon_svg=ICON,
        )
        self.lbl_camera = theme.pill(tr("カメラを待っています"), "warn")
        right.addWidget(self.lbl_camera)
        outer.addWidget(bar)

        body = QHBoxLayout()
        body.setContentsMargins(18, 16, 18, 8)
        body.setSpacing(16)
        outer.addLayout(body, 1)

        left = QVBoxLayout()
        left.setSpacing(10)
        self.camera = QLabel(tr("カメラの画像を待っています"))
        self.camera.setObjectName("cameraView")
        self.camera.setAlignment(Qt.AlignCenter)
        self.camera.setMinimumSize(480, 320)
        left.addWidget(self.camera, 1)
        self.lbl_phase = QLabel()
        self.lbl_phase.setAlignment(Qt.AlignCenter)
        self.lbl_phase.setStyleSheet("font-size: 26pt; font-weight: 800;")
        left.addWidget(self.lbl_phase)
        self.lbl_phase_sub = QLabel()
        self.lbl_phase_sub.setAlignment(Qt.AlignCenter)
        self.lbl_phase_sub.setObjectName("muted")
        left.addWidget(self.lbl_phase_sub)
        self.bar_time = self._bar(left, tr("時間"), round(LAP_SEC * 10))
        self.bar_turn = self._bar(left, tr("回った量（推定）"), 360)
        body.addLayout(left, 3)

        side = QVBoxLayout()
        side.setSpacing(12)
        group = QGroupBox(tr("集める部屋"))
        form = QVBoxLayout(group)
        form.setSpacing(8)
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.NoInsert)
        self.combo.lineEdit().setPlaceholderText(tr("選ぶか、新しい部屋の名前を書く"))
        self.combo.currentTextChanged.connect(self._show_history)
        form.addWidget(self.combo)
        self.lbl_history = QLabel()
        self.lbl_history.setObjectName("hint")
        self.lbl_history.setWordWrap(True)
        form.addWidget(self.lbl_history)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("写す場所の数")))
        row.addStretch(1)
        self.spin = QSpinBox()
        self.spin.setObjectName("stepper")
        self.spin.setAlignment(Qt.AlignCenter)
        self.spin.setRange(1, MAX_LAPS)
        self.spin.setValue(DEFAULT_LAPS)
        self.spin.setMinimumWidth(60)
        self.spin.valueChanged.connect(self._show_cards)
        self.btn_less, self.btn_more = QPushButton("−"), QPushButton("＋")
        self.btn_less.clicked.connect(self.spin.stepDown)
        self.btn_more.clicked.connect(self.spin.stepUp)
        for widget in (self.btn_less, self.spin, self.btn_more):
            row.addWidget(widget)
        form.addLayout(row)
        self.check_voice = QCheckBox(tr("車の声でも合図する"))
        self.check_voice.setChecked(True)
        form.addWidget(self.check_voice)
        side.addWidget(group)

        self.btn = QPushButton(tr("始める"))
        self.btn.setObjectName("primary")
        self.btn.setMinimumHeight(48)
        self.btn.clicked.connect(self._toggle)
        side.addWidget(self.btn)

        guide = QGroupBox(tr("進め方"))
        guide_layout = QVBoxLayout(guide)
        text = QLabel(
            tr(
                f"1. 始めると {MOVE_SEC:.0f} 秒の準備の時間があります。車の後ろを持ち、床すれすれで"
                "カメラを体と反対側へ向けます（足が写りにくくなります）。\n"
                f"2. 「回してください」で、その場で {LAP_SEC:.0f} 秒かけて1周します。「半分」で"
                "反対側を向いているくらいが目安です。\n"
                "3. 「止めてください」の後に結果を言います。できていたら1〜2m動いて待ちます。"
                "やり直しの時は同じ場所で待ちます。\n\n"
                "車輪は動きません。部屋の明かりはつけてください。"
            )
        )
        text.setWordWrap(True)
        guide_layout.addWidget(text)
        side.addWidget(guide)
        side.addStretch(1)
        body.addLayout(side, 2)

        self.card_row = QHBoxLayout()
        self.card_row.setContentsMargins(18, 4, 18, 16)
        self.card_row.setSpacing(10)
        outer.addLayout(self.card_row)
        self.setCentralWidget(root)

    def _bar(self, layout: QVBoxLayout, label: str, maximum: int) -> QProgressBar:
        row = QHBoxLayout()
        caption = QLabel(label)
        caption.setFixedWidth(120)
        bar = QProgressBar()
        bar.setRange(0, maximum)
        bar.setTextVisible(False)
        row.addWidget(caption)
        row.addWidget(bar, 1)
        layout.addLayout(row)
        return bar

    def _show_cards(self) -> None:
        while self.card_row.count():
            self.card_row.takeAt(0).widget().deleteLater()
        self.cards = [LapCard(n + 1) for n in range(self.spin.value())]
        for card in self.cards:
            self.card_row.addWidget(card, 1)

    def _reload_places(self, select: Optional[str] = None) -> None:
        self.combo.clear()
        try:
            self.combo.addItems([p.name for p in self.store.load().places.values()])
        except (PlaceError, OSError, ValueError) as error:
            self.lbl_history.setText(tr(f"場所の一覧を読めません: {error}"))
        self.combo.setCurrentIndex(-1)
        self.combo.setEditText(select or "")

    def _show_history(self, name: str) -> None:
        try:
            place = self.store.load().find(name) if name.strip() else None
            visits = load_visits(self.images_dir) if place else []
        except (PlaceError, OSError, ValueError, RuntimeError) as error:
            self.lbl_history.setText(tr(str(error)))
            return
        if place is None:
            self.lbl_history.setText(
                tr("新しい部屋です。始める時に登録します") if name.strip() else ""
            )
            return
        days = [v.started_at[5:10].replace("-", "/") for v in visits if v.place == place.id]
        if not days:
            self.lbl_history.setText(tr("まだ集めていません"))
            return
        more = "" if len(set(days)) > 1 else tr("。別の日にもう1回集めると正答率を測れます")
        self.lbl_history.setText(tr(f"これまで {len(days)}回（{tr('、').join(days)}）{more}"))

    # ------------------------------------------------------------------ 進行

    def _toggle(self) -> None:
        if self.session is not None:
            self._finish(tr("途中で終えました"))
            return
        place_id = self._place_id()
        if place_id is None:
            return
        self._saved = None
        self._show_cards()
        writer = VisitWriter(self.images_dir, place_id, "carry")
        self.session = LapSession(writer, self.spin.value(), self._cue)
        self._set_editable(False)
        self.btn.setText(tr("ここで終える（できた分は残す）"))

    def _place_id(self) -> Optional[str]:
        """選んだ部屋の ID。新しい名前は確かめてから登録する"""
        name = self.combo.currentText().strip()
        try:
            if not name:
                raise PlaceError(tr("部屋を選ぶか、新しい名前を書いてください"))
            place = self.store.load().find(name)
            if place is None:
                answer = QMessageBox.question(
                    self, tr("新しい部屋"), tr(f"「{name}」を新しい部屋として登録しますか？")
                )
                if answer != QMessageBox.Yes:
                    return None
                with self.store.edit() as graph:
                    place = graph.add_place(name)
                self._reload_places(place.name)
            return place.id
        except (PlaceError, OSError, ValueError) as error:
            QMessageBox.warning(self, tr("始められません"), tr(str(error)))
            return None

    def _cue(self, kind: str, text: str) -> None:
        if kind in SOUNDS:
            threading.Thread(target=beep, args=(SOUNDS[kind],), daemon=True).start()
        if self.check_voice.isChecked():
            self.voice.say(text)

    def _finish(self, reason: str) -> None:
        session, self.session = self.session, None
        visit = session.writer.finish()
        done = (
            tr(f"{session.spot}か所、{len(visit.shots)}枚を保存しました")
            if visit
            else tr("保存なし")
        )
        self._saved = tr(f"{reason}（{done}）")
        self._set_editable(True)
        self.btn.setText(tr("始める"))
        self._show_history(self.combo.currentText())

    def _set_editable(self, on: bool) -> None:
        for widget in (self.combo, self.spin, self.btn_less, self.btn_more):
            widget.setEnabled(on)

    # ------------------------------------------------------------------ 表示の更新

    def _poll(self) -> None:
        frame = self.stream.wait_for_frame(self._seq, timeout=0)
        if frame is not None:
            self._seq, self._last_frame = frame.seq, time.monotonic()
            self._show_frame(frame.jpeg)
            if self.session is not None:
                self.session.on_frame(frame.jpeg)
        if self.session is not None:
            self.session.tick()
            self._show_results(self.session)
            if self.session.state == LapSession.DONE:
                self._finish(tr("全部できました"))
        self._show_phase()
        self._show_connection()

    def _show_frame(self, jpeg: bytes) -> None:
        image = QImage.fromData(jpeg, "JPG")
        if not image.isNull():
            self.camera.setPixmap(
                QPixmap.fromImage(image).scaled(
                    self.camera.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )

    def _show_connection(self) -> None:
        live = time.monotonic() - self._last_frame <= STALE_SEC
        if not live:
            text, level = tr("カメラにつながっていません"), "bad"
        elif self.voice.failed and self.check_voice.isChecked():
            text, level = tr("車の声が出ません（PC の音だけ）"), "warn"
        else:
            text, level = tr("カメラ OK"), "good"
        if self.lbl_camera.text() != text:
            self.lbl_camera.setText(text)
            theme.set_level(self.lbl_camera, level)
            if not live:
                self.camera.setText(
                    tr("画像が届きません。車の電源と、Pi のサーバーの起動を確かめてください")
                )

    def _show_results(self, session: LapSession) -> None:
        for number, card in enumerate(self.cards):
            tries = [r for r in session.results if r.spot == number]
            if session.state == LapSession.LAP and number == session.spot:
                card.show_state(tr("写しています"), "accent", tr(f"{len(session.meter.jpegs)}枚"))
            elif tries and tries[-1].ok:
                level = "good" if tries[-1].title.startswith("OK") else "warn"
                card.show_state(tr(tries[-1].title), level, tr(tries[-1].detail))
            elif tries:
                detail = tr(f"{tries[-1].title}（{tries[-1].detail}）")
                card.show_state(tr("もう一度"), "bad", detail)
            elif session.state == LapSession.MOVE and number == session.spot:
                card.show_state(tr("次はここ"), "accent")

    def _show_phase(self) -> None:
        session = self.session
        elapsed = turned = 0.0
        color = theme.TEXT
        if session is None:
            title = self._saved or tr("部屋を選んで「始める」を押してください")
            sub = "" if self._saved is None else tr("続けて別の部屋も集められます")
            color = theme.GOOD_INK if self._saved else theme.MUTED
        elif session.state == LapSession.LAP:
            left = session.remaining()
            elapsed = LAP_SEC - left
            turned = session.meter.turned_deg() or 0.0
            title = tr(f"ゆっくり回してください　あと {left:.0f} 秒")
            # 時間と比べて早いか遅いかを、回している間に直せるように
            sub = tr(f"約 {turned:.0f}° 回りました（今の目安は {elapsed / LAP_SEC * 360:.0f}°）")
            color = theme.DANGER
        elif session.waiting_camera:
            title, sub = tr("カメラを待っています"), tr("つながると自動で続けます")
            color = theme.WARN
        else:
            redo = bool(session.results) and not session.results[-1].ok
            where = (
                tr("同じ場所でもう一度")
                if redo
                else tr(f"{session.spot + 1}か所目へ動いてください")
            )
            title = tr(f"{where}　あと {session.remaining():.0f} 秒")
            sub = (
                tr(session.results[-1].title)
                if session.results
                else tr("車を床の高さで持ってください")
            )
            color = theme.ACCENT
        if self.lbl_phase.property("ink") != color:
            self.lbl_phase.setProperty("ink", color)
            self.lbl_phase.setStyleSheet(f"font-size: 22pt; font-weight: 800; color: {color};")
        self.lbl_phase.setText(title)
        self.lbl_phase_sub.setText(sub)
        self.bar_time.setValue(round(elapsed * 10))
        self.bar_turn.setValue(min(360, round(turned)))

    def closeEvent(self, event) -> None:
        self.timer.stop()
        if self.session is not None:
            self._finish(tr("途中で終えました"))
        self.stream.stop()
        self.voice.close()
        super().closeEvent(event)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Collect place pictures lap by lap (M4)")
    parser.add_argument("--place", help="Name of the room to select at start")
    args = parser.parse_args(argv)
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(theme.APP_STYLE)
    window = CarryWindow(args.place)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
