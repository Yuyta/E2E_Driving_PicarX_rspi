"""統合チャットの「車を止めて」。LLM を通さず、画面上部の緊急停止と同じ処理で止める。

会話の AI の読み込み（数秒かかる）を待たないよう、Control Center のサーバーが最初にここを見る。
「緊急停止を解除するには？」「ジョブを止めて」のように、車を止める頼みではない発言では止めない。
"""

import re
from typing import Any, Dict

from src.i18n import HAS_JAPANESE
from src.operator_chat.language import say, shown

PUNCTUATION = re.compile(r"[\s、。,.!！?？~〜ー…]+")

_STOP = r"(?:[止と]めて|[止と]めろ|[止と]まって|[止と]まれ|停止して|停止しろ|ストップ|stop)"
_BARE_STOP = re.compile(
    r"(?:危ない|あぶない|やばい|今すぐ|いますぐ|すぐに?|早く|はやく|至急|車体?を?|ロボットを?|"
    rf"picar-?xを?|走行を?|全部)*(?:{_STOP}|緊急停止|停止)(?:ください|下さい|くれ|よ|ね|って)*"
)
# 止めることについて聞いている、または話している（止める頼みではない）
_ABOUT_STOP = re.compile(
    r"[?？]\s*$|方法|手順|どうすれば|どうやって|ボタン|どこ|なぜ|場合|たら|とは|意味|理由|回数|"
    rf"{_STOP}(?:も|は|いい|おく|おい|ある|あっ|い[たる]|から)"
)
_NOT_THE_CAR = re.compile(r"ジョブ|学習|更新|表示|サーバー|通知|評価|検証|ツール|チャット|返事")
_CAR = re.compile(r"車|走行|ロボット|picar", re.I)
_RUNAWAY = re.compile(r"(?:車体?|ロボット|picar-?x)[がは]?止まらない(?!時|とき|場合)", re.I)


# 英語。日本語と同じく、聞いている文、ほかの物を止める頼み、解除の頼みでは止めない
_EN_STOP = r"(?:stop|halt|freeze|brake)"
_EN_PLEA = re.compile(
    r"^(?:(?:please|now|hey|ok|okay|no|quick|quickly|just|immediately|emergency|robot|pi ?car ?x?|"
    r"(?:can|could|will|would) you|you (?:must|have to|need to)|i (?:said|want you to)) )*"
    rf"{_EN_STOP}\b"
)
# 「stop」を使わない、止める頼み。文の全体がこの形の時だけ（「What is an e-stop?」では止めない）
_EN_THING = r"(?:it|this|the car|the robot|(?:the |its )?(?:motors?|engine|power|wheels))"
_EN_CRY = re.compile(
    r"(?:(?:please|now|hey|ok|okay|no|quick|quickly|just|whoa|wait|help|robot|danger|watch out|"
    r"(?:can|could|will|would) you) )*"
    r"(?:abort|e stop|estop|emergency|(?:emergency )?brakes?|hit the brakes?|pull over|"
    r"(?:stop|halt|freeze)|(?:don ?t|do not) move|"
    rf"(?:make|get|have) {_EN_THING} (?:to )?stop|"
    rf"(?:kill|cut|cut off|shut off|shut down|turn off|switch off) {_EN_THING}"
    r"(?: to the (?:car|robot|motors?|wheels))?|"
    rf"(?:shut|turn|switch) {_EN_THING} (?:off|down))"
    r"(?: (?:now|please|right now|immediately|at once|quick|quickly|stop|abort))*"
)
_EN_CAR = re.compile(r"\b(?:car|robot|pi ?car|vehicle|driving|moving|motors?|wheels?)\b")
_EN_RUNAWAY = re.compile(
    r"\b(?:car|robot|pi ?car ?x?|it) (?:won ?t|will not|does ?n ?t|does not|is ?n ?t|is not|can ?t|"
    r"cannot|never) stop|\bwon ?t (?:the )?(?:car|robot|it) stop"
)
_EN_NOT_THE_CAR = re.compile(
    r"\b(?:jobs?|training|trainer|update|display|server|notifications?|evaluation|validation|"
    r"tools?|chat|answer(?:ing)?|reply|record(?:ing)?|backup|script|process|video|music|asking|"
    r"showing|talking)\b"
)
_EN_ABOUT = re.compile(
    # 「Can the car stop by itself?」は質問、「Can the car stop now」は頼み
    r"^(?:should|has|have|had)\b|^can (?:the car|the robot|it)\b(?!.*\b(?:now|please)\b)|"
    r"\bhow\b|^(?:what|why|when|where|which|who|does|did|do i|is|are|was|were|explain|tell me|"
    r"show me|if)\b|\bstop(?:s|ped|ping)? (?:button|distance|reason|reasons|record|records|count|"
    r"line|is|was|means?|command)\b|\b(?:release|reset|clear|undo|cancel|don ?t|do not|never|"
    r"without|after|before|until|when|if) (?:the |an? |emergency |to )*stop"
)


def _wants_stop_in_english(text: str) -> bool:
    words = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    if _EN_RUNAWAY.search(words) and not re.match(r"(?:what|if|when)\b", words):
        return True
    if _EN_CRY.fullmatch(words):
        return True
    if _EN_ABOUT.search(words):
        return False
    plea = bool(_EN_PLEA.search(words))
    about_car = bool(_EN_CAR.search(words)) and bool(re.search(rf"\b{_EN_STOP}\b", words))
    if _EN_NOT_THE_CAR.search(words):
        return about_car and bool(re.search(r"\b(?:car|robot|pi ?car)\b", words))
    return about_car or plea


def wants_stop(text: str) -> bool:
    """車を止める頼みか。迷う時は止める側にする（止まっても、解除すれば走れる）"""
    if not HAS_JAPANESE.search(text):
        return _wants_stop_in_english(text)
    short = PUNCTUATION.sub("", text).lower()
    if _BARE_STOP.fullmatch(short) or _RUNAWAY.search(short):
        return True
    if not re.search(_STOP, short) or _ABOUT_STOP.search(text):
        return False
    return bool(_CAR.search(text)) or not _NOT_THE_CAR.search(text)


def stopped_reply(result: Dict[str, Any]) -> Dict[str, Any]:
    """緊急停止の結果（App.emergency_stop）から返事を作る。届かなかった時は、届いたと言わない"""
    if result.get("ok"):
        answer = say("緊急停止を送りました。解除するまで、車は走りません。")
    else:
        answer = say(
            "緊急停止が Pi に届きませんでした（{0}）。"
            "車が動いている時は、車体の電源を切ってください。",
            shown(str(result.get("robot"))),
        )
    if result.get("stopped_jobs"):
        answer += say("走行のジョブも {0} 件止めました。", len(result["stopped_jobs"]))
    return {"kind": "stop", "answer": answer, "sources": [], "stop": result, "local_only": True}
