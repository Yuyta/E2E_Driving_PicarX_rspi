"""「止まって」を LLM を通さずに検知する。

停止は LLM の応答時間と判断に任せない。言葉が一覧にない時は LLM の stop_moving が補う。
誤検知しても車が止まるだけなので、広めに検知する。

声の「止まって」は、頭が切れて「待って」「決まって」と書き起こされることがある。一覧になかったので
LLM に回り、約3秒かかるか、止まらずに雑談で答えた（2026-12-31、実際の声）。「待って」「止めて」の
ような、文の一部では別の意味にもなる言葉は、発言の全体がそれだけの時に止まる頼みとみなす
（「まとめて」「待っている」では止まらない）。

言い方も人によって変わる。「止まりましょう」は聞き取れていたのに一覧になく、LLM が止めるまで約7.6秒
かかった（2026-12-31、実際の声）。命令と誘いの形（「止まれ」「止まろう」「待て」「動くな」など）を
まとめて入れてある。
"""

import re
from enum import Enum

# 命令と誘いの形。文の一部でも、止まる頼みとみなす
STOP_VERB = r"(?:[止停]|と)ま(?:りましょう|りなさい|ろう)"
STOP_WORD = re.compile(rf"止まって|止まれ|止まる|とまって|とまれ|{STOP_VERB}|ストップ|停止|stop")
# 「止まってください！」も停止だけの指示として扱う
POLITE_SUFFIX = re.compile(r"(ください|下さい|くれ|よ|ね)$")
PUNCTUATION = re.compile(r"[\s、。,.!！?？~〜ー…]+")
# 発言の全体がこれだけなら止まる（PUNCTUATION が「ー」を取るので、「ブレーキ」は「ブレキ」）。
# 「停まって」「決まって」「困って」のような「〜まって」だけの発言は、「止まって」の聞き違いとみなす
WHOLE_STOP = re.compile(
    r"(?:あ|ちょっと|もう|そこで|そのまま|危ない(?:から)?|あぶない(?:から)?|ぶつかる(?:から)?|"
    r"ここで|いったん|一旦|一回|一度|"
    r"今すぐ|いますぐ|すぐに?|早く|はやく|車体?を?|ロボットを?|走るのを?)*"
    rf"(?:[待ま]って|[ぁ-ん一-龥]まって|(?:[止停]|と)ま(?:れ|っ)|{STOP_VERB}|"
    r"[待ま]て|待ち(?:なさい|ましょう)|[止停とや]め(?:て|ろ|なさい|ましょう)|"
    r"動かないで|うごかないで|動くな|うごくな|じっとして|危ない|あぶない|ブレキ)+"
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
    if not STOP_WORD.search(normalized):
        return StopIntent.NONE
    if STOP_WORD.fullmatch(POLITE_SUFFIX.sub("", normalized)):
        return StopIntent.ONLY_STOP
    return StopIntent.STOP_AND_MORE
