"""統合チャットの「車を止めて」。LLM を通さず、画面上部の緊急停止と同じ処理で止める。

会話の AI の読み込み（数秒かかる）を待たないよう、Control Center のサーバーが最初にここを見る。
「緊急停止を解除するには？」「ジョブを止めて」のように、車を止める頼みではない発言では止めない。
"""

import re
from typing import Any, Dict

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


def wants_stop(text: str) -> bool:
    """車を止める頼みか。迷う時は止める側にする（止まっても、解除すれば走れる）"""
    short = PUNCTUATION.sub("", text).lower()
    if _BARE_STOP.fullmatch(short) or _RUNAWAY.search(short):
        return True
    if not re.search(_STOP, short) or _ABOUT_STOP.search(text):
        return False
    return bool(_CAR.search(text)) or not _NOT_THE_CAR.search(text)


def stopped_reply(result: Dict[str, Any]) -> Dict[str, Any]:
    """緊急停止の結果（App.emergency_stop）から返事を作る。届かなかった時は、届いたと言わない"""
    if result.get("ok"):
        answer = "緊急停止を送りました。解除するまで、車は走りません。"
    else:
        answer = (
            f"緊急停止が Pi に届きませんでした（{result.get('robot')}）。"
            "車が動いている時は、車体の電源を切ってください。"
        )
    if result.get("stopped_jobs"):
        answer += f"走行のジョブも {len(result['stopped_jobs'])} 件止めました。"
    return {"kind": "stop", "answer": answer, "sources": [], "stop": result, "local_only": True}
