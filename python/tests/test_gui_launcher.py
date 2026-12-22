import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QProcess  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from src.gui.launcher import WORKFLOWS, LauncherWindow  # noqa: E402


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


def test_log_says_whether_a_tool_succeeded(app):
    window = LauncherWindow()
    window._finished("学習", 0, QProcess.NormalExit, QProcess())
    window._finished("評価", 1, QProcess.NormalExit, QProcess())
    text = window.log.toPlainText()
    assert "✓ 学習: 終わりました" in text and "✗ 評価: 途中で止まりました（終了コード 1）" in text
    window.close()
