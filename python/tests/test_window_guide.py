"""ロボットとの会話から、統合チャット（Control Center のチャット）への案内"""

from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage

from src.agents.graph import answer_on_pc, router_prompt
from src.agents.learning_talk import LearningTalk
from src.agents.local_agent import plan_motion
from src.agents.utterance_rules import fast_motion
from src.agents.window_guide import GUIDE, about_project, found_in_other_window, guide
from src.neuracpu.client import Source
from src.neuracpu.eval_surfaces import GUIDES


def test_the_evaluation_expects_the_same_sentence():
    assert GUIDES["robot"].search(GUIDE)


@pytest.mark.parametrize(
    "text",
    [
        "Control Center で API キーを設定する方法は？",
        "v006 を採用した方がいい？",
        "ゲート試験の合格の条件は？",
        "学習データは足りてる？",
        "Pi の API にはどんな窓口がある？",
        "最後に失敗したジョブはどれ？",
        "新しいモデルを Pi に送って",
        "段差のしきい値はいくつ？",
    ],
)
def test_out_of_scope_questions_are_guided(text):
    assert guide(text) == GUIDE


@pytest.mark.parametrize(
    "text",
    [
        "止まって！",
        "緊急停止のボタンはどこ？",
        "少し前に進んで",
        "右に曲がりながら前進して",
        "前に何がある？",
        "AI のモデルはどこで選ぶの？",
        "会話の画面の手動操作で▲を押すと何秒前進する？",
        "ジョブズって誰？",
        "iPhone の最新モデルは？",
        "ワインのラベルの読み方は？",
        "子どもの学習に向いてる本は？",
        "さっき Control Center の話をしたっけ？",
        "Control Center を開いたよ",
        "M6 では何をする予定？",
    ],
)
def test_questions_for_the_robot_are_not_guided(text):
    assert guide(text) is None


def test_about_project_does_not_take_the_name_of_the_car_for_the_pi():
    assert about_project("Pi につながらない")
    assert not about_project("PiCar-X の車体の重さは何グラム？")


def test_search_hit_is_judged_by_the_section_of_the_manual():
    def found(text):
        question = "いくつ？"
        return found_in_other_window(question, [Source("manual.html", text, "manual.html", "")])

    assert found("学習の後にデータが変わったか、ONNX がありません。")
    assert not found("解除するまで、Pi は走行を受け付けません（車は動きません）。")
    assert not found("マニュアルにない文章です。どちらの節とも言えません。")
    other = Source("notes.md", "学習の後にデータが変わったか、ONNX がありません。", "notes.md", "")
    assert not found_in_other_window("いくつ？", [other])


def test_gemini_is_not_called_for_the_guide():
    places = Mock()
    places.handle.return_value = None
    learning = LearningTalk(read=lambda: pytest.fail("記録は読まない"))
    update = answer_on_pc(places, learning, [HumanMessage(content="ゲート試験の内訳は？")])
    assert GUIDE in str(update)


def test_gemini_is_told_the_same_sentence():
    assert GUIDE in router_prompt()


@pytest.mark.parametrize(
    "text", ["前のモデルに戻しておいて", "車が走った地図を見せて", "仕事のバックアップを手伝って"]
)
def test_requests_about_data_do_not_move_the_car(text):
    """「戻して」「走った」「バック」で車が動いていた（2026-12-16 の評価）"""
    assert fast_motion(text) is None
    assert plan_motion("backward", text) is None
    assert plan_motion("forward", text) is None


@pytest.mark.parametrize(
    ("text", "drive"),
    [
        ("前に進んで画面から離れて", "forward"),
        ("後ろに戻って", "backward"),
        ("ちょっと戻って", "backward"),
        ("写真を撮りたいから後ろに下がって", "backward"),
    ],
)
def test_clear_drive_requests_still_move_the_car(text, drive):
    assert plan_motion(drive, text).drive == drive


def test_the_heading_decides_whose_section_it_is():
    def found(heading_id):
        source = Source("manual.html", "本文", "manual.html", "", heading_id=heading_id)
        return found_in_other_window("どこ？", [source])

    assert found("cc-data") and not found("gui-app") and not found("start-safety")
