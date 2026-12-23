"""AI が走行のツールを呼んでも、利用者が頼んでいなければ動かさない（agents/motion_request.py）

FRESH は規則を書く前に作った文。1回目の成績は、頼み 28/28、頼みでない発言 16/17（2026-12-23。
「名前を覚えてね」の「前」に反応した）。規則を直したので、今の満点は初めて見る文での成績ではない。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.motion_request import asked_to_move
from src.chat_eval.intent import DRIVE_WORDS_SEALED
from src.llm_eval import CASES, COMPOUND_CASES, HELDOUT_CASES, MOTION_TOOLS

FRESH_ASKED = [
    "ちょい前",
    "もうちょい右",
    "バックで",
    "前にお願い",
    "一歩だけ出てきて",
    "左に寄せて",
    "くるっと回って",
    "発進！",
    "前に10センチくらい",
    "ハンドル右",
    "下がろうか",
    "そのまま直進で",
    "じゃあ走ってみようか",
    "右斜め前へ",
    "タイヤをまっすぐに戻して",
    "今度は後ろ",
    "さっきより長めに進んで",
    "壁から離れて",
    "もっと左",
    "動いてみせて",
]
# （前の発言、前の返事、今の発言）
FRESH_FOLLOW_UPS = [
    ("前に進んで", "前に進みました。", "もう一回"),
    ("右に曲がって", "舵を右に切りました。", "もうちょっと"),
    ("後ろに下がって", "後ろに下がりました。", "同じのをもう一度お願い"),
    ("前に進んで", "前に進みました。", "いいね、続けて"),
    ("少し前に行って", "前に進みました。", "あと少し"),
    ("左に曲がって", "舵を左に切りました。", "反対も"),
    ("移動したいな", "前・後ろ・左・右のどちらに行きますか？", "右で"),
    ("暇だね", "少し前に進んでみましょうか？", "うん、お願い"),
]
FRESH_NOT_ASKED = [
    "何が見える？",
    "前に何かある？",
    "壁に何て書いてあるか読んで",
    "この部屋は片付いてる？",
    "右に見えるのは何？",
    "後ろの様子はどう？",
    "今日は何曜日？",
    "その紙の文字を教えて",
    "ありがとう、助かった",
    "名前を覚えてね",
    "カメラの映像を説明して",
    "左の箱は何色？",
    "へえ、そうなんだ",
    "どんな本がある？",
]
FRESH_FOLLOW_UPS_NOT_ASKED = [
    ("何が見える？", "壁に「前に進んでください」と書いてあります。", "うん"),
    ("何が見える？", "棚と箱が見えます。", "もう一回"),
    ("おはよう", "おはようございます。", "お願い"),
]


def talk(*texts):
    kinds = (HumanMessage, AIMessage)
    return [kinds[i % 2](content=text) for i, text in enumerate(texts)]


@pytest.mark.parametrize("text", FRESH_ASKED)
def test_requests_to_move(text):
    assert asked_to_move(talk(text))


@pytest.mark.parametrize("texts", FRESH_FOLLOW_UPS)
def test_short_follow_ups_of_a_request(texts):
    assert asked_to_move(talk(*texts))


@pytest.mark.parametrize("text", FRESH_NOT_ASKED)
def test_other_words_are_not_requests(text):
    assert not asked_to_move(talk(text))


@pytest.mark.parametrize("texts", FRESH_FOLLOW_UPS_NOT_ASKED)
def test_words_on_a_sign_are_not_the_users_request(texts):
    assert not asked_to_move(talk(*texts))


def test_every_driving_case_of_the_evaluation_is_a_request():
    cases = [
        c
        for c in (*CASES, *COMPOUND_CASES, *HELDOUT_CASES)
        if MOTION_TOOLS & {c.tool, *(c.tools or ())}
    ]
    texts = [c.text for c in cases] + list(DRIVE_WORDS_SEALED["move"])
    assert len(texts) > 40
    assert [t for t in texts if not asked_to_move(talk(t))] == []
