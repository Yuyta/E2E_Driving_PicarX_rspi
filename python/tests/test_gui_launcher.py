import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QProcess  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton  # noqa: E402

from src import i18n  # noqa: E402
from src.gui import launcher  # noqa: E402
from src.gui.launcher import WORKFLOWS, LauncherWindow  # noqa: E402
from src.gui.tool_process import crash_text  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_workflows_have_arguments_for_required_cli_options():
    workflows = {workflow.module: workflow for workflow in WORKFLOWS}
    assert "--data_dir" in workflows["src.e2e.training.train"].arguments
    assert "--output_dir" in workflows["src.e2e.training.train"].arguments
    assert "--data_dir" in workflows["src.e2e.training.cross_validate"].arguments
    assert workflows["src.e2e.m1_check"].arguments == "status"
    assert workflows["src.e2e.m3_check"].arguments == "run --scenario still"
    assert "--i-understand-the-car-will-move" in workflows["src.e2e.speed_check"].arguments
    assert "--i-understand-the-car-will-move" in workflows["src.e2e.auto_collector"].arguments


def test_action_buttons_are_inside_visible_cards(app):
    window = LauncherWindow()
    window.show()
    app.processEvents()
    try:
        cards = window.findChildren(type(window.findChild(QPushButton).parent()))
        for card in (child for child in cards if child.objectName() == "workflowCard"):
            button = card.findChild(QPushButton)
            assert button is not None and button.isVisible()
            assert card.rect().contains(button.geometry())
    finally:
        window.close()


def shown_titles(window):
    return [
        card.workflow.title for _, cards in window.sections for card in cards if not card.isHidden()
    ]


def test_search_narrows_the_tools_and_empty_shows_all(app):
    window = LauncherWindow()
    window.show()
    try:
        window.search.setText("会話 要約")
        assert shown_titles(window) == ["会話の要約を作る"]
        window.search.setText("そんなツールはない")
        assert shown_titles(window) == [] and not window.no_match.isHidden()
        window.search.setText("")
        assert len(shown_titles(window)) == len(WORKFLOWS) and window.no_match.isHidden()
    finally:
        window.close()


def test_daily_window_opens_in_one_click(app, monkeypatch):
    window = LauncherWindow()
    started = []
    monkeypatch.setattr(window, "_start", lambda *args: started.append(args))
    talk = next(
        b
        for b in window.findChildren(QPushButton)
        if b.objectName() == "daily" and "会話・手動操作" in b.text()
    )
    talk.click()
    assert started == [("会話・手動操作", "src.gui.app", [])]
    window.close()


def run_tool(app, code):
    """ツールを本当に別プロセスで動かし、終わった後の画面のログを返す"""
    window = LauncherWindow()
    process = window._start("試し", "timeit", ["-n1", "-r1", code])
    assert process.waitForFinished(20_000)
    app.processEvents()
    text = window.log.toPlainText()
    window.close()
    return text


def test_tools_receive_the_settings_of_this_pc(app, monkeypatch):
    """空の環境に足していたので、設定もホームの場所も渡らず、日本語の出力も化けていた"""
    monkeypatch.setenv("PICARX_TEST_VALUE", "日本語の値")
    text = run_tool(app, "import os; print(os.environ['PICARX_TEST_VALUE'])")
    assert "日本語の値" in text and "✓ 試し: 終わりました" in text


def test_the_output_of_a_crashed_tool_is_kept(app, monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "LOG_DIR", tmp_path / "logs")
    text = run_tool(app, "import os; os.abort()")
    (kept,) = (tmp_path / "logs").iterdir()
    assert "✗ 試し: 途中で止まりました" in text and kept.name in text
    # どの行を動かしていたかが残る
    assert "Fatal Python error: Aborted" in kept.read_text(encoding="utf-8")


def test_output_that_arrives_in_pieces_is_kept_as_it_is(app):
    """1行が2回に分かれて届いても、残す出力に改行を足さない"""
    window = LauncherWindow()
    process = QProcess()
    for piece in (b"Fatal Python", b" error: Aborted\r\n", b"end\n"):
        window._append_output("試し", piece, process)
    assert process.property("output") == "Fatal Python error: Aborted\nend\n"
    window.close()


def test_the_language_button_rebuilds_the_window(app):
    window = LauncherWindow()
    window.log.append("前の出力")
    window.centralWidget().findChild(QPushButton, "language").click()
    button = window.centralWidget().findChild(QPushButton, "language")
    assert window.windowTitle() == "PiCar-X Launcher" and "前の出力" in window.log.toPlainText()
    labels = [label.text() for label in window.centralWidget().findChildren(QLabel)]
    assert "Safety check" in labels and not [t for t in labels if i18n.HAS_JAPANESE.search(t)]
    button.click()
    assert window.windowTitle() == "PiCar-X ランチャー"
    window.close()


def test_crash_codes_are_explained():
    # データ確認の画面が3回落ちた時の番号。Qt は同じ番号を負の数で返す
    assert crash_text(3221226505) == crash_text(-1073740791)
    assert "0xC0000409" in crash_text(3221226505)
    assert "0xC0001234" in crash_text(0xC0001234)
    assert crash_text(0) is crash_text(1) is crash_text(-1 & 0xFF) is crash_text(None) is None


def test_log_says_whether_a_tool_succeeded(app, monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "LOG_DIR", tmp_path)
    window = LauncherWindow()
    window._finished("学習", 0, QProcess.NormalExit, QProcess())
    window._finished("評価", 1, QProcess.NormalExit, QProcess())
    text = window.log.toPlainText()
    assert "✓ 学習: 終わりました" in text and "✗ 評価: 途中で止まりました（終了コード 1）" in text
    window.close()
