"""Unified desktop launcher for PiCar-X workflows."""

import os
import shlex
import sys
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src import i18n
from src import qt_theme as theme
from src.gui.tool_process import crash_text, tool_environment
from src.i18n import tr
from src.workflows import (
    PATH_ARGS,
    PHASES,
    WORKFLOWS,
    WORKFLOWS_BY_ID,
    Phase,
    Workflow,
    join_path_args,
    split_path_args,
    workflows_in,
)

PYTHON_DIR = Path(__file__).resolve().parents[2]
WEB_PORT = 8765
# 途中で止まったツールの出力を残す所と、残す長さ（文字）
LOG_DIR = PYTHON_DIR / "data" / "logs"
KEPT_OUTPUT = 20000
# いつも使う画面。一覧を探さずに、上の大きいボタンからすぐ開ける
DAILY = (
    ("app", "話す・動かす"),
    ("collector", "運転してデータを集める"),
    ("data_viewer", "集めたデータを見る"),
)

__all__ = ["WORKFLOWS", "Workflow", "LauncherWindow"]


class PhaseBadge(QLabel):
    """フェーズのアイコン。色だけに頼らず、絵と名前でも見分けられるようにする"""

    def __init__(self, phase: Phase, size: int = 26):
        super().__init__()
        self.setFixedSize(size, size)
        self.setPixmap(theme.icon_pixmap(phase.icon, phase.color, size))
        self.setToolTip(f"{tr(phase.title)}: {tr(phase.summary)}")


class PhaseFlow(QFrame):
    """車体準備 → データ収集 → … → 実走行 → データ収集へ戻る、の流れ"""

    def __init__(self):
        super().__init__()
        self.setObjectName("phaseFlow")
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(6)
        loop = [phase for phase in PHASES if phase.number is not None]
        for i, phase in enumerate(loop):
            if i:
                arrow = QLabel("→")
                arrow.setObjectName("muted")
                row.addWidget(arrow)
            row.addWidget(PhaseBadge(phase, 22))
            name = QLabel(tr(phase.title))
            name.setObjectName("phaseName")
            name.setToolTip(tr(phase.summary))
            row.addWidget(name)
        back = QLabel(tr("→ データ収集へ戻る"))
        back.setObjectName("muted")
        row.addWidget(back)
        row.addStretch(1)


class PhaseHeader(QWidget):
    def __init__(self, phase: Phase):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 12, 0, 0)
        row.setSpacing(8)
        row.addWidget(PhaseBadge(phase))
        title = QLabel(tr(phase.title))
        title.setObjectName("sectionTitle")
        row.addWidget(title)
        summary = QLabel(tr(phase.summary))
        summary.setObjectName("muted")
        row.addWidget(summary, 1)


class WorkflowCard(QFrame):
    def __init__(self, workflow: Workflow, launch, color: str = theme.BORDER):
        super().__init__()
        self.setObjectName("workflowCard")
        self.workflow = workflow
        # 左の色の帯で、どのフェーズのツールかが分かるようにする
        self.setStyleSheet(f"#workflowCard {{ border-left: 4px solid {color}; }}")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        self.setMinimumHeight(92)
        title = QLabel(tr(workflow.title))
        title.setObjectName("cardTitle")
        description = QLabel(tr(workflow.description))
        description.setWordWrap(True)
        description.setObjectName("muted")
        button = QPushButton(tr("起動") if not workflow.moves_car else tr("確認して起動…"))
        button.setObjectName("carButton" if workflow.moves_car else "launchButton")
        button.clicked.connect(lambda: launch(workflow))
        text_layout = QVBoxLayout()
        text_layout.setSpacing(5)
        text_layout.addWidget(title)
        text_layout.addWidget(description)
        layout.addLayout(text_layout, 1)
        button.setFixedSize(116, 36)
        layout.addWidget(button)


def matches(workflow: Workflow, words: str) -> bool:
    """名前、説明、モジュール名に、空白で区切った語が全部あるか"""
    shown = (workflow.title, workflow.description)
    text = " ".join((*shown, *map(tr, shown), workflow.module)).lower()
    return all(word in text for word in words.lower().split())


class ArgumentsDialog(QDialog):
    """起動の設定。フォルダやファイルの引数は、既定値の入った欄と「選ぶ…」にする"""

    def __init__(self, workflow: Workflow, parent=None):
        super().__init__(parent)
        self.workflow = workflow
        self.setWindowTitle(tr(f"{workflow.title} の起動設定"))
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        intro = QLabel(tr(workflow.description))
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.preset = QComboBox()
        self.preset.addItem(tr("選択してください"), None)
        for label, value in workflow.examples:
            self.preset.addItem(tr(label), tr(value))
        if workflow.examples:
            layout.addWidget(QLabel(tr("操作の例")))
            layout.addWidget(self.preset)
        self.form_box = QWidget()
        self.form = QFormLayout(self.form_box)
        self.form.setContentsMargins(0, 6, 0, 0)
        layout.addWidget(self.form_box)
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.preview.setObjectName("muted")
        self.preview.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.preview)
        self.fields: list = []
        self.rest = QLineEdit()
        self.rest.setPlaceholderText(tr("なし"))
        self.rest.textChanged.connect(self._update_preview)
        self._fill(tr(workflow.arguments))
        self.preset.currentIndexChanged.connect(self._apply_preset)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("起動"))
        buttons.button(QDialogButtonBox.Cancel).setText(tr("キャンセル"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _fill(self, text: str):
        try:
            tokens = shlex.split(text)
        except ValueError:
            tokens = text.split()
        rest, fields = split_path_args(tokens)
        while self.form.rowCount():
            self.form.removeRow(0)  # rest の欄も消えるので作り直す
        self.rest = QLineEdit(shlex.join(rest))
        self.rest.setPlaceholderText(tr("なし"))
        self.rest.textChanged.connect(self._update_preview)
        self.fields = []
        for flag, value in fields:
            spec = PATH_ARGS[flag]
            edit = QLineEdit(value)
            edit.textChanged.connect(self._update_preview)
            pick = QPushButton(tr("選ぶ…"))
            pick.clicked.connect(lambda _=False, e=edit, s=spec: self._pick(e, s))
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(pick)
            self.form.addRow(f"{spec.label}（{flag}）", row)
            self.fields.append((flag, edit))
        self.form.addRow(tr("ほかの引数") if fields else tr("実行引数"), self.rest)
        self._update_preview()

    def _pick(self, edit: QLineEdit, spec):
        current = Path(edit.text().strip() or ".")
        start = PYTHON_DIR / current
        if spec.kind == "dir":
            chosen = QFileDialog.getExistingDirectory(self, tr(f"{spec.label}を選ぶ"), str(start))
        elif spec.kind == "file":
            patterns = " ".join(f"*{ext}" for ext in spec.exts)
            chosen, _ = QFileDialog.getOpenFileName(
                self, tr(f"{spec.label}を選ぶ"), str(start.parent), f"{tr(spec.label)} ({patterns})"
            )
        else:
            # これから作るもの。名前ごと決める（フォルダもファイルも、ツールが作る）
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                tr(f"{spec.label}を決める"),
                str(start),
                options=QFileDialog.DontConfirmOverwrite,
            )
        if chosen:
            path = Path(chosen).resolve()
            try:
                edit.setText(path.relative_to(PYTHON_DIR.resolve()).as_posix())
            except ValueError:
                edit.setText(path.as_posix())

    def _apply_preset(self, index: int):
        value = self.preset.itemData(index)
        if value is not None:
            self._fill(value)

    def argument_list(self) -> list:
        """起動する引数。ほかの引数の書き方が正しくなければ ValueError"""
        return join_path_args(
            shlex.split(self.rest.text()), [(flag, edit.text()) for flag, edit in self.fields]
        )

    def _update_preview(self, *_):
        try:
            args = shlex.join(self.argument_list())
        except ValueError:
            args = tr("（引数の書き方を確認してください）")
        self.preview.setText(
            tr(f"実行するコマンド: uv run python -m {self.workflow.module} {args}")
        )


class LauncherWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1080, 860)
        self.setMinimumSize(760, 620)
        self.processes: list[QProcess] = []
        self.web_process: QProcess | None = None
        self._build_ui()

    def _build_ui(self):
        self.setWindowTitle(tr("PiCar-X ランチャー"))
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        header = QLabel(tr("PiCar-X ランチャー"))
        header.setObjectName("launcherTitle")
        header_row = QHBoxLayout()
        header_row.addWidget(header)
        header_row.addStretch(1)
        # 今の言葉が読めない人のためにあるので、切り替えた後の言葉で書く
        other = i18n.ENGLISH if i18n.language() == i18n.JAPANESE else i18n.JAPANESE
        switch = QPushButton(i18n.LANGUAGES[other])
        switch.setObjectName("language")
        switch.clicked.connect(lambda: self._switch_language(other))
        header_row.addWidget(switch)
        layout.addLayout(header_row)

        # いつも使う4つ
        daily = QHBoxLayout()
        daily.setSpacing(12)
        for workflow_id, purpose in DAILY:
            workflow = WORKFLOWS_BY_ID[workflow_id]
            daily.addWidget(
                self._daily_button(
                    tr(purpose), tr(workflow.title), lambda _=False, w=workflow: self._launch(w)
                )
            )
        web_button = self._daily_button(
            tr("記録・モデルを管理する"), "Control Center", self._open_web
        )
        web_button.setToolTip(
            tr("モデル・データ・デプロイ・ジョブを管理する画面（ブラウザで開く）")
        )
        daily.addWidget(web_button)
        layout.addLayout(daily)

        # 開発の流れ（MLOps のフェーズ）を1行で見せる。下の区分も同じ順番と色
        layout.addWidget(PhaseFlow())
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("ツールを探す（例: 学習、電池、地図）"))
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        layout.addWidget(self.search)
        self.no_match = QLabel(tr("見つかりません。別の言葉で探すか、欄を空にすると全部出ます"))
        self.no_match.setObjectName("muted")
        self.no_match.hide()
        layout.addWidget(self.no_match)

        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(10)
        # フェーズの見出しと、そのフェーズのツールのカード。幅に合わせて列の数を変えて並べ直す
        self.sections = [
            (PhaseHeader(phase), [WorkflowCard(w, self._launch, phase.color) for w in entries])
            for phase in PHASES
            if (entries := workflows_in(phase.id))
        ]
        self.words = ""
        self.shown = None
        self._arrange(self._columns(self.width()))
        content = QWidget()
        content.setLayout(self.grid)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        # 長時間起動しても、ログ全量の保持・再描画で画面が重くならないようにする。
        self.log.document().setMaximumBlockCount(2000)
        self.log.setPlaceholderText(tr("起動したツールの出力がここに表示されます"))
        self.log.setMaximumHeight(105)
        layout.addWidget(QLabel(tr("実行ログ")))
        layout.addWidget(self.log)
        self.setCentralWidget(root)
        self.setStyleSheet(
            theme.APP_STYLE
            + f"""
            #launcherTitle {{ font-size: 24px; font-weight: 700; }}
            QPushButton#daily {{ text-align: left; padding: 10px 16px; min-height: 44px;
                border-radius: 10px; font-size: 14px; font-weight: 700; }}
            #muted {{ color: {theme.MUTED}; }}
            #sectionTitle {{ font-size: 16px; font-weight: 650; color: {theme.TEXT}; }}
            #phaseFlow {{ background: {theme.SURFACE}; border: 1px solid {theme.BORDER};
                border-radius: 10px; }}
            #phaseName {{ font-weight: 600; color: {theme.TEXT}; }}
            #workflowCard {{ background: {theme.SURFACE}; border: 1px solid {theme.BORDER};
                border-radius: 10px; }}
            #workflowCard:hover {{ border-color: {theme.BORDER_STRONG}; }}
            #cardTitle {{ font-size: 14px; font-weight: 650; }}
            #workflowCard QLabel {{ background: transparent; }}
            #movesBadge {{ color: {theme.DANGER}; font-size: 12px; font-weight: 600; }}
            QScrollArea, QScrollArea QWidget {{ background: transparent; }}
            QPushButton#launchButton {{ background-color: {theme.ACCENT}; color: #ffffff;
                border: 0; border-radius: 7px; font-weight: 600; padding: 0 8px;
                min-width: 100px; max-width: 100px; min-height: 36px; max-height: 36px; }}
            QPushButton#launchButton:hover {{ background-color: {theme.ACCENT_HOVER}; }}
            QPushButton#carButton {{ background-color: {theme.DANGER}; color: #ffffff;
                border: 0; border-radius: 7px; font-weight: 600; padding: 0 8px;
                min-width: 100px; max-width: 100px; min-height: 36px; max-height: 36px; }}
            QPushButton#carButton:hover {{ background-color: {theme.DANGER_HOVER}; }}
            QTextEdit {{ font-family: "Consolas", "{theme.FONT_FAMILY}"; font-size: 9pt; }}
            """
        )

    def _switch_language(self, language: str):
        """画面を作り直す。動いているツールの画面は、次に開いた時に変わる"""
        i18n.set_language(language)
        log = self.log.toPlainText()
        self._build_ui()
        self.log.setPlainText(log)

    @staticmethod
    def _daily_button(purpose: str, title: str, action) -> QPushButton:
        """することを先に、画面の名前を後に書いた大きいボタン"""
        button = QPushButton(f"{purpose}\n{title}")
        button.setObjectName("daily")
        button.clicked.connect(action)
        return button

    def _filter(self, words: str):
        self.words = words.strip()
        self._arrange(self.shown[0])

    def _arrange(self, columns: int):
        if (columns, self.words) == self.shown:
            return
        self.shown = (columns, self.words)
        while self.grid.count():  # 置き場所だけを外す（カードはそのまま使う）
            self.grid.takeAt(0)
        for col in range(3):
            self.grid.setColumnStretch(col, 1 if col < columns else 0)
        row = 0
        for header, cards in self.sections:
            found = [card for card in cards if matches(card.workflow, self.words)]
            header.setVisible(bool(found))
            for card in cards:
                card.setVisible(card in found)
            if not found:
                continue
            self.grid.addWidget(header, row, 0, 1, columns)
            row += 1
            for i, card in enumerate(found):
                self.grid.addWidget(card, row + i // columns, i % columns)
            row += (len(found) + columns - 1) // columns
        # 残りの高さは最後の行が受け持つ（少ない時にカードが縦に伸びないように）
        for index in range(self.grid.rowCount() + 1):
            self.grid.setRowStretch(index, 1 if index == row else 0)
        self.no_match.setVisible(row == 0)

    @staticmethod
    def _columns(width: int) -> int:
        """狭い時は2列にして、カードが右へはみ出さないようにする。英語は名前が長い"""
        return 3 if width >= (1000 if i18n.language() == i18n.JAPANESE else 1280) else 2

    def resizeEvent(self, event):
        self._arrange(self._columns(event.size().width()))
        super().resizeEvent(event)

    def _launch(self, workflow: Workflow):
        if workflow.confirm and not workflow.moves_car:
            answer = QMessageBox.question(
                self,
                tr("確認"),
                tr(workflow.confirm),
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer != QMessageBox.Yes:
                return
        if workflow.moves_car:
            answer = QMessageBox.warning(
                self,
                tr("車体が動きます"),
                tr(
                    f"{workflow.title} を起動すると車体が動く可能性があります。"
                    "周囲の安全を確認しましたか？"
                ),
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer != QMessageBox.Yes:
                return

        # 引数のない画面は、設定を聞かずにすぐ開く
        if workflow.kind == "window" and not workflow.arguments and not workflow.examples:
            self._start(tr(workflow.title), workflow.module, [])
            return

        dialog = ArgumentsDialog(workflow, self)
        if dialog.exec() != QDialog.Accepted:
            return
        try:
            parsed_arguments = dialog.argument_list()
        except ValueError as error:
            QMessageBox.warning(self, tr("引数を確認してください"), str(error))
            return

        self._start(tr(workflow.title), workflow.module, parsed_arguments)

    def _open_web(self):
        if self.web_process is not None and self.web_process.state() != QProcess.NotRunning:
            # もう動いている。ブラウザだけ開き直す
            import webbrowser

            webbrowser.open(f"http://127.0.0.1:{WEB_PORT}/")
            return
        self.web_process = self._start("Control Center", "src.gui.web", ["--port", str(WEB_PORT)])

    def _start(self, title: str, module: str, arguments: list) -> QProcess:
        process = QProcess(self)
        process.setWorkingDirectory(str(PYTHON_DIR))
        # process.processEnvironment() は空で始まる。それに足すと、PC の環境変数と設定が渡らない
        environment = QProcessEnvironment()
        for name, value in tool_environment(PYTHON_DIR).items():
            environment.insert(name, value)
        process.setProcessEnvironment(environment)
        process.setProperty("output", "")
        process.setProgram(sys.executable)
        process.setArguments(["-m", module, *arguments])
        process.readyReadStandardOutput.connect(
            lambda p=process, name=title: self._append_output(name, p.readAllStandardOutput(), p)
        )
        process.readyReadStandardError.connect(
            lambda p=process, name=title: self._append_output(name, p.readAllStandardError(), p)
        )
        process.finished.connect(
            lambda code, status, p=process, name=title: self._finished(name, code, status, p)
        )
        process.errorOccurred.connect(
            lambda _error, p=process, name=title: self.log.append(
                tr(f"起動エラー ({name}): {p.errorString()}")
            )
        )
        self.processes.append(process)
        self.log.append(tr(f"▶ {title}: 始めました（{module}）"))
        process.start()
        return process

    def _append_output(self, name: str, data, process: QProcess):
        # 1行が2回に分かれて届くこともあるので、残す分には改行を足さない
        output = bytes(data).decode("utf-8", errors="replace").replace("\r\n", "\n")
        kept = f"{process.property('output') or ''}{output}"
        process.setProperty("output", kept[-KEPT_OUTPUT:])
        if output.strip():
            self.log.append(f"[{name}] {output.strip()}")

    def _finished(self, name: str, code: int, status, process: QProcess):
        if status == QProcess.NormalExit and code == 0:
            self.log.append(tr(f"✓ {name}: 終わりました"))
        else:
            reason = crash_text(code) or tr(f"終了コード {code}")
            self.log.append(
                tr(f"✗ {name}: 途中で止まりました（{reason}）。{self._keep(name, process)}")
            )
        self._reap(process)

    def _keep(self, name: str, process: QProcess) -> str:
        """途中で止まったツールの出力を残す。ランチャーを閉じると、画面のログは消えるため"""
        module = (process.arguments() or ["", name])[1]
        path = LOG_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{module.rsplit('.', 1)[-1]}.log"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(process.property("output") or tr("（出力なし）\n"), encoding="utf-8")
        except OSError:
            return tr("上の出力を見てください")
        return tr(f"出力を python/data/logs/{path.name} に残しました")

    def _reap(self, process: QProcess):
        if process in self.processes:
            self.processes.remove(process)
        process.deleteLater()

    def closeEvent(self, event):
        active = [process for process in self.processes if process.state() != QProcess.NotRunning]
        if active:
            answer = QMessageBox.question(
                self,
                tr("実行中のツール"),
                tr("起動中のツールも終了しますか？"),
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            for process in active:
                process.terminate()
        event.accept()


def main():
    os.chdir(PYTHON_DIR)
    from src import local_settings

    # 起動するツールへ、設定（python/.env と資格情報の保管庫）を環境変数で渡す
    local_settings.load()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    window = LauncherWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
