import pytest

from src.agents.intent_examples import EXAMPLES
from src.agents.stop_intent import StopIntent, parse_stop_intent


@pytest.mark.parametrize(
    "text",
    [
        "止まって",
        "止まって！",
        "止まってください",
        "とまれ",
        "ストップ",
        "ストップ！！",
        " stop ",
        "STOP",
        "停止",
        # 2026-12-31 に、声の「止まって」がこう書き起こされ、止まるまで約3秒かかった
        "待って",
        "決まって",
        "こまって",
        "ちょっとまって",
        "待って！",
        "ちょっと待ってください",
        "待って待って",
        "停まって",
        "泊まって",
        "止めて",
        "車を止めて",
        "動かないで",
        "危ない！",
        "危ないからやめて",
    ],
)
def test_stop_only_commands(text):
    assert parse_stop_intent(text) == StopIntent.ONLY_STOP


@pytest.mark.parametrize(
    "text",
    [
        "そこで止まって、右を見て",
        "止まってからキッチンへ行って",
        "いったんストップして電池を教えて",
    ],
)
def test_stop_with_more_instructions(text):
    assert parse_stop_intent(text) == StopIntent.STOP_AND_MORE


@pytest.mark.parametrize(
    "text",
    [
        "こんにちは",
        "電池どう？",
        "少し前に進んで",
        "",
        # 止まる言葉に似ているが、車を止める頼みではない
        "まとめて教えて",
        "駅で待っているよ",
        "待ってた？",
        "もう決まってる",
        "困ってるんだ",
        "右に曲がって",
        "危ない？",
        "危ない物はある？",
        "音楽を止めて",
        "ブレーキはどこ？",
        "その話はやめて、天気を教えて",
    ],
)
def test_other_messages_are_left_to_the_llm(text):
    assert parse_stop_intent(text) == StopIntent.NONE


def test_every_stop_example_of_the_judge_skips_the_llm():
    """判定器が「止まる」と教わる言葉は、LLM を待たずに止まる"""
    assert [t for t in EXAMPLES["stop"] if parse_stop_intent(t) == StopIntent.NONE] == []
