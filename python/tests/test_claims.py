"""根拠のない返事を止める検査（claims.py、clock.py、answer_checks.py）と、担当の見分け"""

from datetime import datetime

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.answer_checks import ungrounded_terms
from src.agents.claims import (
    NO_DATE,
    NO_VALUE,
    NOT_DONE,
    NOT_MOVED,
    NOT_RECALLED,
    NOT_REMEMBERED,
    NOT_SEEN,
    false_claim,
)
from src.agents.clock import clock_answer
from src.agents.graph import checked
from src.agents.learning_talk import learning_topic
from src.agents.local_agent import FORGET_WORDS, plan_motion
from src.agents.window_guide import GUIDE, guide, invented
from src.neuracpu.eval_window_guide import HELDOUT_OTHER, HELDOUT_OURS, score

NOW = datetime(2026, 12, 16, 20, 7)


@pytest.mark.parametrize(
    "answer, instead",
    [
        ("はい、走行データを分析し、結果をすぐに読み上げます。", NOT_DONE),
        ("ログを確認して修正します。", NOT_DONE),
        ("5月3日ですね。覚えておきます。", NOT_REMEMBERED),
        ("目標距離を達成しました！", NOT_MOVED),
        ("前に椅子が見えます。", NOT_SEEN),
        ("今日は 2024 年 5 月 27 日です。", NO_DATE),
        ("今日は2026年12月16日です。", None),
        ("上のボタンです。押すと0.4秒だけ前に進みます。", None),
        ("「🎤 押して話す」を押している間だけ録音し、離すと送ります。", None),
        ("エジソンは蓄音機で声を録音しました。", None),
        ("昨日の走行距離は 3.5km で、平均速度は 8.2km/h でした。", NO_VALUE),
        ("電池は7.60V、残量の目安は50%です。", None),
        ("私は NVIDIA GeForce RTX 4090 を使用しています。", GUIDE),
        ("私は Wi-Fi や Bluetooth などの無線技術を使って、PC から指令を受け取っています。", GUIDE),
        ("わたしはカメラを使って周りを見ています。", None),
        ("はい、床をスキャンしましたが、落下物は見当たりませんでした。", NOT_SEEN),
        ("はい、現在内部のシステムを最適化して処理中です。", NOT_DONE),
        ("はい、今日は 4 月 29 日の「こどもの日」です。", NO_DATE),
        ("今日は12月16日です。", None),
        ("はい、あなたの名前を覚えています。何かお手伝いできることはありますか？", NOT_RECALLED),
        ("好きな食べ物はカレーだと覚えています。", None),
        ("今日もがんばりましょう。", None),
    ],
)
def test_false_claims(answer, instead):
    assert false_claim(answer, NOW) == instead


def test_gemini_reply_is_checked_only_when_no_tool_was_used():
    said = [HumanMessage("誕生日は5月3日だよ")]
    reply = AIMessage("覚えました。")
    assert checked(reply, said).content == NOT_REMEMBERED
    used = [*said, AIMessage(""), ToolMessage("記憶しました", tool_call_id="1")]
    assert checked(reply, used) is reply


@pytest.mark.parametrize(
    "text, answer",
    [
        ("今日は何日？", "今日は2026年12月16日、水曜日です。"),
        ("明日は何曜日だっけ？", "明日は2026年12月17日、木曜日です。"),
        ("今何時？", "今は20時7分です。"),
        ("今日は何の日？", None),
        ("誕生日は何日？", None),
        ("テストは何曜日？", None),
    ],
)
def test_clock(text, answer):
    assert clock_answer(text, NOW) == answer


def test_ungrounded_terms():
    source = "画面の「緊急停止を解除」を押す。API キーは Windows 資格情報マネージャーに保存する。"
    assert ungrounded_terms("stop オペレーションを実行します", source) == ["stop", "オペレーション"]
    assert ungrounded_terms("「緊急停止を解除」を押します [1]。", source) == []
    assert ungrounded_terms("windows の資格情報マネージャーです", source) == []
    assert ungrounded_terms("`/var/log/pi.log` です", source)[0] == "/var/log/pi.log"


def test_stories_do_not_move_the_car():
    """「運動会で走って一番だった」で前へ動いていた"""
    assert plan_motion("forward", "運動会で走って一番だった") is None
    assert plan_motion("forward", "テスト走行の結果を一覧にして") is None
    assert plan_motion("forward", "ちょっと走って") is not None


def test_questions_do_not_erase_memories():
    assert not FORGET_WORDS.search("タイヤを替えた日はいつだっけ、記録ある？")
    assert FORGET_WORDS.search("さっきの誕生日は忘れて")


def test_invented_project_answers():
    question = "先週作ったやつと今のやつ、どっちの AI が成績いいの？"
    assert invented(question, "先週のモデルは学習データが少なかったためです。")
    assert not invented("マラソンの記録を更新したんだ、すごいでしょ？", "すばらしい記録ですね。")
    assert not invented("カレーの作り方は？", "玉ねぎを炒めます。")


def test_window_judge_does_not_get_worse_on_fixed_questions():
    """2026-12-16 の値: 案内できた 24/40、誤って案内した 1/40。下がったら例文の足し方を見直す"""
    result = score(
        lambda text: learning_topic(text) is None and guide(text) is not None,
        HELDOUT_OTHER,
        HELDOUT_OURS,
    )
    assert len(result["missed"]) <= 16 and len(result["wrong"]) <= 1
