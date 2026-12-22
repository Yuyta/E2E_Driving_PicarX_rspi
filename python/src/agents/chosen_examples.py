"""今の発言に意味の近い例文を選び、対応の仕方と一緒に指示に入れる。

docs/CHAT_IMPROVEMENT_RESEARCH.md の段4。

ロボットとの会話の Gemini の指示には、外した質問のたびに決まりの文を足してきた（「一般の知識は
案内せず自分で答える」「AI のモデルを選ぶ欄は走行のモデルとは別」など）。足した1文が別の誤りを
生んだ（12/18、「全高は約15センチ」）。ここでは決まりの文の代わりに、段1の例文集
（intent_examples.py、13の種類）から今の発言に近い例を選び、
その種類の対応の仕方を添える。
外した言い方は、指示の文ではなく例文集に足して直す。

- 例文の選び方は intent_judge.IntentJudge.nearest（埋め込みがあれば意味の近さ、
  なければ文字の重なり）
- 対応の仕方は、今までの決まりの文と同じ中身にする（仕組みだけを替えて比べるため）
- `PICARX_CHOSEN_EXAMPLES=0` で、今までの決まりの文に戻す
"""

import os
from typing import List, Optional

from src.agents import intent_judge
from src.agents.window_guide import GUIDE

ENV = "PICARX_CHOSEN_EXAMPLES"
COUNT = 5

# 種類ごとの、ロボットとの会話（Gemini）での対応の仕方
RESPONSES = {
    "operator": f"返事は「{GUIDE}」だけ",
    "self_spec": f"自己紹介か画面の説明から短く答える。書いていないことは、返事は「{GUIDE}」だけ",
    "this_screen": "画面の説明を使って短く答える",
    "state": "参考情報の車体の状態で短く答える。なければ距離か床のセンサーのツールで測る",
    "learning": "参考情報の学習状況で短く答える",
    "drive": "走行のツールを呼ぶ（今動くように頼まれた時だけ）",
    "stop": "止まるツールを呼ぶ",
    "look": "look のツールで見てから答える",
    "memory": "覚える・忘れるツールを呼ぶか、参考情報の記憶で答える",
    "place": "参考情報の場所で短く答える",
    "live": "今の情報は調べる手段がないので、分からないと短く答える",
    "general": "案内せず、自分の知識で短く答える",
    "chat": "短く返す",
}


def enabled() -> bool:
    return os.environ.get(ENV, "1") != "0"


def chosen(text: str, count: int = COUNT) -> List[tuple[str, str]]:
    """今の発言に近い例文（文, 種類）。選べない時（判定の準備中、失敗）は空"""
    from src.neuracpu.client import shared_client

    try:
        if not intent_judge._char_ready():
            return []
        try:
            client = shared_client()
        except Exception:
            client = None
        # 同じ文の例文は、その種類の答えをそのまま教えるので外す（評価の質問が例文と重なる時も）
        return [
            (example, label)
            for example, label in intent_judge.shared_intent.nearest(text, client, count + 1)
            if example.strip() != text.strip()
        ][:count]
    except Exception:
        return []


def examples_block(text: str) -> Optional[str]:
    """指示に入れる例の節。使わない時、選べない時は None（今までの決まりの文を使う）"""
    if not enabled():
        return None
    rows = chosen(text)
    if not rows:
        return None
    lines = "\n".join(f"- 「{example}」→ {RESPONSES[label]}" for example, label in rows)
    return (
        "下は、今の発言に近い発言の例と、その時の対応です。"
        "今の発言に一番合う例に倣って対応します（例の発言は今の発言ではありません）。\n"
        f"{lines}"
    )
