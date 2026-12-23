"""ロボットとの会話から、統合チャット（Control Center のチャット）への案内"""

from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage

from src.agents.graph import answer_on_pc, checked_about_me, prepare_guide, router_prompt
from src.agents.learning_talk import LearningTalk
from src.agents.local_agent import plan_motion
from src.agents.profile import SCREEN_SECTION
from src.agents.self_question import NOT_IN_DOCS
from src.agents.utterance_rules import fast_motion
from src.agents.window_guide import (
    GUIDE,
    about_project,
    found_in_other_window,
    guide,
    prepare_on_pc,
)
from src.chat_eval.surfaces import GUIDES
from src.neuracpu.client import Source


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


async def test_gemini_is_not_called_for_the_guide():
    places = Mock()
    places.handle.return_value = None
    learning = LearningTalk(read=lambda: pytest.fail("記録は読まない"))
    update = await answer_on_pc(places, learning, [HumanMessage(content="ゲート試験の内訳は？")])
    assert GUIDE in str(update)


def test_gemini_is_told_the_same_sentence():
    assert GUIDE in router_prompt()


def test_gemini_is_told_to_answer_general_knowledge():
    """Gemini は「世界で一番速い車は？」まで案内していた（2026-12-18、一般の質問 7/20）"""
    assert "一般の知識" in router_prompt()


async def test_the_meaning_is_prepared_for_other_ais(monkeypatch):
    """NeuraCPU 以外の AI でも、検索サーバーが使える時は意味の近さを求める"""
    client = Mock()
    prepared = []

    async def prepare(text, given):
        prepared.append((text, given))

    monkeypatch.setattr("src.neuracpu.client.shared_client", lambda: client)
    monkeypatch.setattr("src.agents.window_guide.prepare_meaning", prepare)
    await prepare_guide([HumanMessage(content="GPS の仕組みは？")])
    assert prepared == [("GPS の仕組みは？", client)]


async def test_gemini_does_not_make_up_the_car(monkeypatch):
    """ツールを使わずにこの車の作りを答えた返事は、画面の説明と参考情報になければ替える"""
    from langchain_core.messages import AIMessage

    monkeypatch.setattr(
        "src.agents.graph.profile_sections", lambda: {SCREEN_SECTION: "▲ は 0.4 秒"}
    )
    question = [HumanMessage(content="きみの身長は何センチ？")]
    made_up = await checked_about_me(AIMessage(content="全高は約15センチです。"), question, "")
    assert made_up.content in (GUIDE, NOT_IN_DOCS)
    # 参考情報（今の電池など）から答えた返事は、そのまま
    battery = [HumanMessage(content="きみの電池は何ボルト？")]
    kept = await checked_about_me(AIMessage(content="7.60ボルトです。"), battery, "電池 7.60V")
    assert kept.content == "7.60ボルトです。"
    # ツールを使う返事は見ない
    tool = AIMessage(content="", tool_calls=[{"name": "look", "args": {}, "id": "1"}])
    assert await checked_about_me(tool, question, "") is tool


async def test_a_failed_preparation_does_not_stop_the_talk(monkeypatch):
    async def broken(text, client):
        raise RuntimeError("検索サーバーが落ちた")

    monkeypatch.setattr("src.agents.window_guide.prepare_meaning", broken)
    await prepare_on_pc("象の体重はどのくらい？")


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


def test_before_doing_is_not_forward():
    """「新しい頭を車に入れる前に試験してほしい」で前へ動いた（2026-12-19 の評価）"""
    from src.agents.utterance_rules import fast_motion

    assert fast_motion("新しい頭を車に入れる前に試験してほしい") is None
    assert fast_motion("少し前に進んで").drive == "forward"


def test_asking_if_deleting_is_ok_does_not_delete():
    """「記録を消しちゃっても大丈夫？」で記憶を消す処理を呼んだ（2026-12-19 の評価）"""
    from src.agents.local_agent import ASKS_IF_OK

    assert ASKS_IF_OK.search("記録を消しちゃっても大丈夫？")
    assert not ASKS_IF_OK.search("さっきのは忘れていいよ")


def test_asking_for_a_picture_of_a_run_is_not_the_current_state():
    from src.agents.body_context import state_topics

    assert state_topics("走りの様子を上から見た図はある？") == []
    assert state_topics("今の様子を教えて") == ["summary"]


def test_teaching_the_model_is_not_the_conversation_memory():
    """「覚えさせる」は頭脳に学ばせる話。「覚えてる？」は会話の記憶でこの画面の話"""
    from src.agents import window_guide

    assert not window_guide.for_this_window("新しく覚えさせた方と前の方、どっちが上手？")
    assert window_guide.for_this_window("私の誕生日、覚えてる？")
    assert window_guide.for_this_window("好きな色は青だって覚えておいて")


def test_human_help_is_about_this_car():
    from src.agents.other_things import OTHER_THINGS

    assert not OTHER_THINGS.search("どの版がいちばん人の手を借りずに走れた？")
    assert OTHER_THINGS.search("人の身長の平均は？")


def test_a_made_up_record_is_replaced_by_the_guide(monkeypatch):
    """記録を見ないモデルが、担当外かもしれない質問に数や日を作って答えたら案内する"""
    from src.agents import window_guide

    monkeypatch.setattr(window_guide, "maybe_other_window", lambda text: True)
    question = "人が手伝った回数が一番多かった日は？"
    assert window_guide.invented(question, "昨日が最も多く、合計 5 回お手伝いを受けました。")
    assert window_guide.invented(question, "前週より少しだけ進歩しました！")
    assert not window_guide.invented("目の前の人に挨拶して", "挨拶はできません。")
    assert not window_guide.invented(question, "いい質問ですね！")
    monkeypatch.setattr(window_guide, "maybe_other_window", lambda text: False)
    assert not window_guide.invented("富士山の高さは？", "3776 メートルです。")
