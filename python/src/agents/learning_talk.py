"""自分の学習状況（使っている走行モデル、得意と苦手、上達）を、記録の値だけで一人称で答える。

どのモデルの Agent も LLM の前にここを通る（ROADMAP の M5、M11）。

- 数字は事実の層（src/facts/learning.py）から取るので、Control Center の画面と同じになる
- 記録にないこと（比べていない上達など）は、分からないと答える
- MLOps の値は、この窓口から Gemini へ送ると決めていない（ROADMAP の D-10 は統合チャットの決定）。
  返事に LOCAL_ONLY の印を付け、Gemini へ渡す履歴と、会話の記憶から外す
- モデルの比較や採否、足りないデータの質問は、統合チャットの担当なので扱わない
"""

import re
from typing import Any, Callable, Dict, Optional

from src.facts.learning import Learning, SideResult, learning_facts
from src.facts.overview import Overview

MODEL, WEAK, STRONG, IMPROVED, SUMMARY = "model", "weak", "strong", "improved", "summary"
MAX_TEXT = 40

# 合格率の差がこれより小さければ「変わっていない」とする（門番の試験の max_drop と同じ）
SAME_RATE = 0.05
SIDE_TEXT = {"left": "左へよける", "right": "右へよける", "straight": "まっすぐ進む"}
SHORT_SIDE = {"left": "左", "right": "右", "straight": "まっすぐ"}

ASKS = re.compile(
    r"[?？]|何|なに|どれ|どっち|どちら|どの|どう|どんな|教えて|聞かせて|(?:ある|の|か|かな)$"
)
# 会話の AI、他の人や物、やり方、モデルの採否の話。走行の学習状況では答えない
OTHER_TALK = re.compile(
    r"AI|LLM|Gemini|NeuraCPU|機械学習|どういうもの|会話|話し|話す|しゃべ|覚え|忘れ|"
    r"(?:私|わたし|僕|ぼく|俺|おれ|うち|さん|ちゃん|くん)の|けど|けれど|から、|"
    r"方法|やり方|使い方|には|克服|なぜ|なんで|どうして|どうすれば|"
    r"選ぶ|選べ|選ん|採用|配る|配った|べき|比べ|比較|最新|一番|試験|データ|画面|ボタン",
    re.I,
)
DRIVING = r"(?:走|運転|よけ|避け|曲が|動き|動かし|進)"
_YOU = r"(?:(?:あなた|君|きみ|PiCar-X|ピーカー)(?:の|は|が|って)?、?)?"
_LATELY = r"(?:(?:最近|前より|この前より|以前より|少しは?|ちょっとは)(?:は)?、?)*"
_END = r"(?:の|か|かな)?[?？。]*$"

_GOOD_OR_BAD = r"(?:苦手|得意|下手|へた|うまくでき(?:ない|る))"
TOPICS = (
    (
        MODEL,
        re.compile(
            r"(?:走|使用中|使って|使う|積んで|載せて|動いて|動か)[^、。]{0,8}モデル|"
            r"モデル(?:は|って|を|で)?[^、。]{0,6}(?:走|使って|積んで|動いて)"
        ),
    ),
    (
        WEAK,
        re.compile(
            rf"{_GOOD_OR_BAD}[^。]{{0,6}}(?:動き|場面|向き|方向)|{DRIVING}[^。]{{0,8}}{_GOOD_OR_BAD}|"
            rf"^{_YOU}(?:何|なに|どっち|どちら)が{_GOOD_OR_BAD}(?:な)?{_END}|"
            rf"^{_YOU}{_GOOD_OR_BAD}な(?:こと|の)(?:は|って|が)?(?:ある|何|なに)?{_END}"
        ),
    ),
    (
        IMPROVED,
        re.compile(
            rf"{DRIVING}[^。]{{0,8}}(?:上達|成長|(?:上手に?|うまく)(?:なっ|なり))|"
            r"(?:上手に?|うまく)(?:走|よけ|避け|曲が)[^。]{0,4}よう(?:に|になっ)|"
            rf"^{_YOU}{_LATELY}(?:上達|成長)(?:した|してる|している|しました)?{_END}|"
            rf"^{_YOU}{_LATELY}(?:上手に|うまく)な(?:った|りました|ってる|っている){_END}"
        ),
    ),
    (
        SUMMARY,
        re.compile(
            r"学習(?:の)?(?:状況|調子|具合|進み|成果)|学習(?:は|って)(?:どう|どんな|どれくらい|進ん)|"
            r"どれ(?:くらい|ぐらい)(?:うまく|上手に)?走れる"
        ),
    ),
)

NO_RECORD = "走る時に使うモデルの記録がないので、分かりません。"
UNREADABLE = "学習の記録を読めなかったので、分かりません。"
NOT_TESTED = "今のモデルはまだ試験をしていないので、得意な動きと苦手な動きは分かりません。"


def learning_topic(text: str) -> Optional[str]:
    """自分の学習状況を聞く発言なら話題を返す。別の話なら None"""
    text = text.strip()
    if len(text) > MAX_TEXT or not ASKS.search(text) or OTHER_TALK.search(text):
        return None
    topic = next((topic for topic, pattern in TOPICS if pattern.search(text)), None)
    return STRONG if topic == WEAK and re.search(r"得意|うまくできる", text) else topic


def _percent(rate: float) -> str:
    return f"{round(rate * 100)}%"


def _model(facts: Learning) -> str:
    day = facts.deployed_at
    when = f"{day.month}月{day.day}日に入れました。" if day else ""
    return f"走る時に使っているモデルは、記録では {facts.version} です。{when}"


def _names(sides) -> str:
    return "と、".join(f"{SIDE_TEXT[s.side]}の" for s in sides)


def _rates(facts: Learning) -> str:
    rates = "、".join(f"{SHORT_SIDE[s.side]}は{_percent(s.rate)}" for s in facts.sides)
    return f"PC での試験でうまくできた割合は、{rates}でした。"


def _weak(facts: Learning) -> str:
    if not facts.sides:
        return NOT_TESTED
    if not facts.weak:
        return f"試験の基準に届かない動きはありませんでした。{_rates(facts)}"
    return f"{_names(facts.weak)}が苦手です。{_rates(facts)}"


def _strong(facts: Learning) -> str:
    if not facts.sides:
        return NOT_TESTED
    best = max(facts.sides, key=lambda s: s.rate)
    if best.weak:
        return f"まだ得意と言える動きはありません。{_rates(facts)}"
    return f"いちばん得意なのは、{SIDE_TEXT[best.side]}ことです。{_rates(facts)}"


def _change(side: SideResult) -> str:
    return f"{SHORT_SIDE[side.side]}は{_percent(side.before)}から{_percent(side.rate)}"


def _improved(facts: Learning) -> str:
    compared = [s for s in facts.sides if s.before is not None]
    if not facts.compared_with or not compared:
        now = f"今は、{_weak(facts)}" if facts.weak else ""
        return (
            "上達したかどうかは、まだ分かりません。"
            f"前のモデルと同じ試験で比べた記録がないためです。{now}"
        )
    better = any(s.rate - s.before >= SAME_RATE for s in compared)
    worse = any(s.before - s.rate >= SAME_RATE for s in compared)
    if better and worse:
        verdict = "上達した動きと、下手になった動きがあります。"
    elif better:
        verdict = "上達しました。"
    elif worse:
        verdict = "前より下手になりました。"
    else:
        verdict = "前とほとんど変わっていません。"
    changes = "、".join(_change(s) for s in compared)
    return (
        f"{verdict}前のモデル {facts.compared_with} と同じ試験で比べて、"
        f"うまくできた割合は、{changes}です。"
    )


def _summary(facts: Learning) -> str:
    driven = ""
    if facts.runs:
        driven = (
            f"このモデルで自分で走った記録は{facts.runs}回、合わせて約{facts.driven_min:.0f}分で、"
            f"人の助けが{facts.human}回入りました。"
        )
    return _model(facts) + _weak(facts) + driven


ANSWERS: Dict[str, Callable[[Learning], str]] = {
    MODEL: _model,
    WEAK: _weak,
    STRONG: _strong,
    IMPROVED: _improved,
    SUMMARY: _summary,
}

_shared = Overview()


class LearningTalk:
    """`read` は MLOps の全体像を返す関数（既定は Control Center の概要と同じもの）"""

    def __init__(self, read: Callable[[], Dict[str, Any]] = _shared.read):
        self._read = read

    def handle(self, text: str) -> Optional[str]:
        """学習状況の質問なら返事を返す。別の話なら None"""
        topic = learning_topic(text)
        if topic is None:
            return None
        try:
            facts = learning_facts(self._read())
        except (OSError, ValueError, KeyError, TypeError):
            return UNREADABLE  # 壊れた記録で会話を止めない
        return ANSWERS[topic](facts) if facts else NO_RECORD
