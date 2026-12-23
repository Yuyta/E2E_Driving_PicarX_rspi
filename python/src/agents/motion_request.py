"""利用者が、車を動かすよう頼んだか（Gemini の走行のツールを動かす前に確かめる）

Gemini には、カメラで見た物の説明も渡る。画像認識は、写った紙の「前に進んでください」をそのまま
読み上げるので、文字の指示が利用者の頼みに見えることがある。試した4つの書き方では Gemini は
従わなかった（2026-12-23）が、AI の判断だけに頼らず、利用者の発言で確かめる。
ローカル LLM と NeuraCPU は、前から発言の言葉で確かめている（`local_agent.plan_motion`）。

言葉の一覧は広くしてある。頼みを断る間違いの方が、普段の会話では困るため。動いてよいかの
安全の判断は、ここではなく Pi が行う。
"""

import re
from typing import List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

# 動きの頼みに使う形。「進化」「前に進むって大事」の「進む」は含めない
VERB = re.compile(
    r"進(?:ん|め|み|も)|すす(?:ん|め|も)|走(?:っ|れ|り|ろ)|はし(?:っ|れ|ろ)|行(?:っ|け|こ)|(?<!な)いって|"
    r"下が(?:っ|れ|り|ろ)|さが(?:っ|れ|り|ろ)|戻(?:っ|れ|り|ろ|し|せ|そ)|もど(?:っ|れ|し)|"
    r"曲が(?:っ|れ|り|ろ)|まが(?:っ|れ|ろ)|回(?:っ|れ|り|ろ|転)|まわ(?:っ|れ)|旋回|"
    r"動(?:い|け|か|こ)|うご(?:い|け|か)|出(?:て|よ)|寄(?:っ|れ|せ|り)|近(?:づ|寄)|離(?:れ|し)|"
    r"避け|よけ|どい|どけ|来(?:て|い)|きて|おいで|向(?:い|け|き|か)|切(?:っ|れ)|きって|"
    r"前進|後退|直進|発進|出発|移動|スタート|ゴー|ドライブ|散歩|追いかけ|ついて|踊|ジグザグ"
)
SIDE = re.compile(r"(?<![名午以])前(?!回|日)|後ろ|うしろ|バック|左|右|ひだり|みぎ|ま?っすぐ|中央")
# 「前に何かある？」「右に見えるのは？」のような質問
ASKS = re.compile(r"[?？]|何|なに|どう|どこ|どれ|誰|だれ|いつ|見え|教えて|読|色|様子")
SIDE_ONLY_MAX = 16
# 前の頼みの続き
FOLLOW_UP = re.compile(
    r"もう(?:一|いっ|いち|少|すこ|ちょ)|もっ?かい|もいっ|もっと|さらに|あと(?:少|ちょ)|同じ|おなじ|続け|つづけ|反対|逆|"
    r"お願い|おねがい|頼|^はい|^うん|^いい|^OK|^オッケー|^オーケー|どうぞ|やって|そうして|それで"
)
LOOK_BACK = 2


def _moves(text: str) -> bool:
    if VERB.search(text):
        return True
    return len(text) <= SIDE_ONLY_MAX and bool(SIDE.search(text)) and not ASKS.search(text)


def asked_to_move(messages: List[BaseMessage]) -> bool:
    """最新の発言が動きの頼みか、少し前の頼みの続きか"""
    talk = [m for m in messages if isinstance(m, (HumanMessage, AIMessage)) and str(m.text)]
    said = [i for i, m in enumerate(talk) if isinstance(m, HumanMessage)]
    if not said:
        return False
    latest = said[-1]
    text = str(talk[latest].text).strip()
    if _moves(text):
        return True
    if not FOLLOW_UP.search(text):
        return False
    if any(_moves(str(talk[i].text).strip()) for i in said[-1 - LOOK_BACK : -1]):
        return True
    # 「少し前に進んでみましょうか？」への「うん」。書いてあった文字を伝えただけの返事は数えない
    before = str(talk[latest - 1].text).strip() if latest else ""
    return before.endswith(("？", "?")) and bool(VERB.search(before))
