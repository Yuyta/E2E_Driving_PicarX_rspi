"""「止まって」を LLM を通さずに検知する。

停止は LLM の応答時間と判断に任せない。言葉が一覧にない時は LLM の stop_moving が補う。
誤検知しても車が止まるだけなので、広めに検知する。

声の「止まって」は、頭が切れて「待って」「決まって」と書き起こされることがある。一覧になかったので
LLM に回り、約3秒かかるか、止まらずに雑談で答えた（2026-12-31、実際の声）。「待って」「止めて」の
ような、文の一部では別の意味にもなる言葉は、発言の全体がそれだけの時に止まる頼みとみなす
（「まとめて」「待っている」では止まらない）。
"""

import re
from enum import Enum

STOP_WORDS = ("止まって", "止まれ", "止まる", "とまって", "とまれ", "ストップ", "停止", "stop")
# 「止まってください！」も停止だけの指示として扱う
POLITE_SUFFIX = re.compile(r"(ください|下さい|くれ|よ|ね)$")
PUNCTUATION = re.compile(r"[\s、。,.!！?？~〜ー…]+")
# 発言の全体がこれだけなら止まる（PUNCTUATION が「ー」を取るので、「ブレーキ」は「ブレキ」）。
# 「停まって」「決まって」「困って」のような「〜まって」だけの発言は、「止まって」の聞き違いとみなす
WHOLE_STOP = re.compile(
    r"(?:あ|ちょっと|もう|そこで|そのまま|危ない(?:から)?|あぶない(?:から)?|ぶつかる(?:から)?|"
    r"今すぐ|いますぐ|すぐに?|早く|はやく|車体?を?|ロボットを?|走るのを?)*"
    r"(?:待って|[ぁ-ん一-龥]?まって|[止停と]めて|動かないで|うごかないで|じっとして|"
    r"やめて|危ない|あぶない|ブレキ)+"
    r"(?:ください|下さい|くれ|よ|ね)*"
)
ASKING = re.compile(r"[?？]\s*$")  # 「危ない？」は質問


class StopIntent(str, Enum):
    NONE = "none"
    ONLY_STOP = "only_stop"
    STOP_AND_MORE = "stop_and_more"


def parse_stop_intent(text: str) -> StopIntent:
    normalized = PUNCTUATION.sub("", text).lower()
    if WHOLE_STOP.fullmatch(normalized) and not ASKING.search(text):
        return StopIntent.ONLY_STOP
    if not any(word in normalized for word in STOP_WORDS):
        return StopIntent.NONE
    if PUNCTUATION.sub("", POLITE_SUFFIX.sub("", normalized)) in STOP_WORDS:
        return StopIntent.ONLY_STOP
    return StopIntent.STOP_AND_MORE
