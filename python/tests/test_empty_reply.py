"""Gemini がツールを使った後に空の返事をした時（2026-12-23 の評価で見つけた）"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.graph import TOO_MANY_DRIVES, TOOL_FAILED, filled
from src.gui.app import PicarxMainWindow

EMPTY = AIMessage(content="")


def tool(name, content):
    return ToolMessage(content=content, name=name, tool_call_id=name)


def turn(*results):
    """前の質問と返事の後に、今の頼みとツールの結果が続く会話"""
    return [
        HumanMessage(content="富士山の高さは？"),
        AIMessage(content="3776メートルです。"),
        HumanMessage(content="前に進みながら右に曲がって"),
        AIMessage(content="", tool_calls=[{"name": "steer_wheels", "args": {}, "id": "1"}]),
        *results,
    ]


@pytest.mark.parametrize(
    "results, said",
    [
        (
            [
                tool("steer_wheels", "ステアリング設定完了: 右"),
                tool("drive_forward", "前進成功 (普通)"),
                tool("steer_wheels", "ステアリング設定完了: まっすぐ"),
            ],
            "舵を切りました。前に進みました。",
        ),
        ([tool("read_distance", "前方の距離: 40 cm")], "前方の距離: 40 cm"),
        (
            [tool("drive_forward", "前進成功 (普通)"), tool("drive_forward", TOO_MANY_DRIVES)],
            f"前に進みました。{TOO_MANY_DRIVES}",
        ),
        (
            [
                tool("steer_wheels", "ステアリング設定完了: 右"),
                tool("drive_forward", "前進エラー: ConnectTimeout"),
            ],
            TOOL_FAILED,
        ),
    ],
)
def test_an_empty_reply_after_a_tool_tells_what_was_done(results, said):
    assert filled(EMPTY, turn(*results)).content == said


def test_other_replies_are_left_as_they_are():
    reply = AIMessage(content="右に進みました。")
    assert filled(reply, turn(tool("drive_forward", "前進成功"))) is reply
    calling = AIMessage(content="", tool_calls=[{"name": "stop_moving", "args": {}, "id": "2"}])
    assert filled(calling, turn(tool("drive_forward", "前進成功"))) is calling
    # ツールを使っていない空の返事は、できたことにしない
    assert filled(EMPTY, [HumanMessage(content="こんにちは")]) is EMPTY


def test_the_screen_does_not_repeat_the_reply_to_an_earlier_question():
    history = turn(tool("drive_forward", "前進成功")) + [EMPTY]
    shown, spoken = PicarxMainWindow._reply_from_messages(history)
    assert "3776" not in shown and "取得できません" in shown
    assert shown == spoken
    history[-1] = AIMessage(content="進みました。")
    assert PicarxMainWindow._reply_from_messages(history)[0] == "進みました。"
