"""ロボットとの会話の担当外の質問に、統合チャット（Control Center のチャット）を案内する。

担当の表は docs/CHAT_RESPONSIBILITY_PLAN.md（他の画面の使い方、モデルとデータの管理、今の仕様）。
どのモデルの Agent も、場所の話と学習状況の話の後、LLM の前にここを通る。

- 案内するのは、はっきり担当外と分かる質問と頼みだけ。迷うものは今までどおり LLM が答える
- 緊急停止と、会話・手動操作の画面の質問は案内しない（目の前の画面なので、ここで答える）
- 開発の予定は、どちらの窓口も答えないので案内しない
"""

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Iterable, Optional

from src.agents.body_context import state_topics
from src.agents.other_things import OTHER_THINGS
from src.agents.window_examples import OTHER_WINDOW, THIS_WINDOW
from src.agents.window_meaning import shared_meaning
from src.operator_chat.docs import MANUAL, parse_manual

GUIDE = "それは、Control Center のチャットで聞いてください。"
MAX_TEXT = 60

_ASKS = re.compile(
    r"[?？]|何|なに|どれ|どの|どこ|どう|どんな|いつ|いくつ|なぜ|教えて|見せて|知りたい|方法|やり方|"
    r"使い方|手順|(?:して|って|べて|めて|せて|おいて)(?:ください|ほしい|くれ)?[。！!]*$|お願い|"
    r"(?:の|か|かな|は|には|方)$|(?:たい|ない|けど|てる|てほしい)(?:です|んだけど|んですけど)?[。！!]*$"
)
# 言い切りの文（「Control Center を開いたよ」）。「走行の結果」のような言葉だけの発言は質問とみなす
_STATEMENT = re.compile(r"(?:[よねだ]|です|ます|った|した|いた|てる|ている)[。！!]*$")
# 自分の出来事を話してから聞く発言（「マラソンの記録を更新したんだ、すごいでしょ？」）
_TOLD = re.compile(r"た(?:んだ|よ|の)、")
# この窓口で答える話。安全の話と、目の前の画面、過去の会話。
# 「覚えさせる」は頭脳に学ばせる話で、会話の記憶ではない（「新しく覚えさせた方と前の方、
# どっちが上手？」を案内しなかった。2026-12-19）
_OURS = re.compile(
    r"緊急停止|止まって|止まれ|止めて|この画面|会話の画面|会話・手動|手動操作|手動で|会話に使う|"
    r"▲|▼|さっき|前回|話した|覚え(?!させ|こませ)|忘れ"
)
# 開発の予定（ROADMAP）は、統合チャットも答えない
_PLANS = re.compile(r"ロードマップ|マイルストーン|(?<![A-Za-z0-9])M\d{1,2}(?![A-Za-z0-9])")
# この語があれば必ず担当外と分かる、このプロジェクトだけの言葉。言い方の違いは例文のほうで見る
_OTHER_WINDOW = re.compile(
    r"Control ?Center|コントロール ?センター|ランチャー|統合 ?GUI|トレーサビリティ|操作マニュアル|"
    r"走行データ収集|データ確認・ラベル|比較・評価|API ?キー|(?<![A-Za-z])v\d{3}(?!\d)|"
    r"(?<!ナビ)ゲート(?!ウェイ)|交差検証|"
    r"採否|デプロイ|ロールバック|マニフェスト|学習データ|走行記録|車体の版|過学習|反射ループ|占有格子|"
    r"(?<![A-Za-z])(?:ONNX|TTL)(?![A-Za-z])|(?<![A-Za-z])Pi[^。]{0,4}API|しきい値|閾値",
    re.I,
)


def for_this_window(text: str) -> bool:
    """緊急停止、会話・手動操作の画面、過去の会話など、この窓口で答えると決めた話か"""
    return bool(_OURS.search(text))


# ------------------------------------------------------------------ 例文から担当を見分ける

# 文字の1〜3つ組が、どちらの窓口の例文に多いかを足し合わせる（単純ベイズ）。LLM も検索も使わない
_SIZES = (1, 2, 3)
_SMOOTHING = 0.3
# 値の決め方は docs/CHAT_RESPONSIBILITY_PLAN.md。例文だけの交差検証で選んだ
SURE = 2.5  # 超えたら、LLM を呼ばずに案内する
MAYBE = 0.0  # 超えた質問に、LLM がこの車や開発の話を根拠なしで答えたら、作り話とみなす
LIKELY = 1.0  # 超えたら、LLM が根拠なしで答えようとした時に案内する
# 意味の近さ（window_meaning.py）も使える時の、足す重みと値。例文の交差検証で、どの段も
# 文字だけの時より、誤った案内が増えず、見分けられる割合が上がる値にした
# （SURE 69% → 88%、LIKELY 87% → 92%、MAYBE 94% → 97%）
MEANING_WEIGHT = 6.0
WITH_MEANING = {SURE: 2.7, LIKELY: 1.15, MAYBE: -0.4}


def _grams(text: str) -> set[str]:
    text = re.sub(r"[\s。、！!？?・「」]", "", unicodedata.normalize("NFKC", text).lower())
    text = f"^{text}$"
    return {text[i : i + n] for n in _SIZES for i in range(len(text) - n + 1)}


class WindowJudge:
    """例文との近さ。正なら統合チャット、負ならロボットとの会話の担当に近い"""

    def __init__(self, other: Iterable[str], ours: Iterable[str]):
        sides = [[_grams(text) for text in texts] for texts in (other, ours)]
        counts = [Counter(gram for grams in side for gram in grams) for side in sides]

        def rate(side: int, gram: str) -> float:
            return math.log((counts[side][gram] + _SMOOTHING) / (len(sides[side]) + 1))

        self._weights = {gram: rate(0, gram) - rate(1, gram) for gram in counts[0] | counts[1]}

    def score(self, text: str) -> float:
        grams = _grams(text)
        return sum(self._weights.get(gram, 0.0) for gram in grams) / math.sqrt(len(grams) + 1)


@lru_cache(maxsize=1)
def _judge() -> WindowJudge:
    return WindowJudge(OTHER_WINDOW, THIS_WINDOW)


def _over(text: str, level: float) -> bool:
    """担当外らしさが level（SURE、LIKELY、MAYBE）を超えるか"""
    if OTHER_THINGS.search(text):
        return False
    score = _judge().score(text)
    meaning = shared_meaning.score(text)
    if meaning is None:
        return score > level
    return score + MEANING_WEIGHT * meaning > WITH_MEANING[level]


async def prepare_meaning(text: str, client) -> None:
    """意味の近さを先に求めておく。規則だけで決まる発言（走行の指示など）では何もしない"""
    text = text.strip()
    if _guidable(text) and not _OTHER_WINDOW.search(text) and not _answered_here(text):
        await shared_meaning.prepare(text, client)


async def prepare_on_pc(text: str) -> None:
    """NeuraCPU 以外の AI で、意味の近さを使えるようにする。

    PC の中の検索サーバー（GUI が背景で起こす）が使える時だけ求め、起動も待ちもしない。
    文字の並びだけでは「GPS の仕組みは？」「象の体重は？」を案内していた（2026-12-18）
    """
    from src.neuracpu.client import shared_client

    try:
        await prepare_meaning(text, shared_client())
    except Exception:  # 準備に失敗しても会話は止めない。文字の並びだけで決める
        return


def _answered_here(text: str) -> bool:
    """今の電池や距離、走行の頼み、カメラの質問。LLM を通さずに答える道がある"""
    # utterance_rules は local_agent を、local_agent はこのファイルを使うので、ここで読む
    from src.agents.utterance_rules import fast_motion
    from src.vision.local_vlm import is_look_question

    return bool(state_topics(text) or fast_motion(text) or is_look_question(text))


def _guidable(text: str) -> bool:
    if _TOLD.search(text):
        return False
    if len(text) > MAX_TEXT or (_STATEMENT.search(text) and not _ASKS.search(text)):
        return False
    return not (_OURS.search(text) or _PLANS.search(text))


def guide(text: str) -> Optional[str]:
    """担当外の質問なら、案内の返事を返す。ここで答える話なら None"""
    text = text.strip()
    if not _guidable(text):
        return None
    if _OTHER_WINDOW.search(text):
        return GUIDE
    if _over(text, SURE) and not _answered_here(text):
        return GUIDE
    return None


def likely_other_window(text: str) -> bool:
    """担当外らしい質問。根拠なしで答えると作り話になるので、答える代わりに案内する"""
    text = text.strip()
    return _guidable(text) and _over(text, LIKELY) and not _answered_here(text)


# 資料に見つからない時に、行き先を案内してよい質問の語（この車と開発の話）
_ABOUT_PROJECT = re.compile(
    r"モデル|データ|学習|走行|走った|安全停止|記録|試験|仕様|ツール|コマンド|設定|プログラム|サーバー|(?<![A-Za-z])Pi(?![A-Za-z])"
)


def about_project(text: str) -> bool:
    return bool(_ABOUT_PROJECT.search(text)) and not _OURS.search(text) and not _PLANS.search(text)


def maybe_other_window(text: str) -> bool:
    """担当外かもしれない質問か。ほかの手がかり（この車や開発の話をしている）と合わせて使う"""
    text = text.strip()
    return _guidable(text) and _over(text, MAYBE)


# 記録を見ずに書いた返事が言う、記録らしい中身（数、過ぎた日、上達）。「人が手伝った回数が
# 一番多かった日は？」に「昨日が最も多く、合計 5 回」と答えた（2026-12-19 の評価）
_RECORD_CLAIM = re.compile(r"\d|[０-９]|昨日|一昨日|先週|前週|先月|上達|進歩|成績|回数")


def invented(question: str, answer: str) -> bool:
    """根拠なしの返事が、担当外かもしれない質問に、案内の代わりに答えてしまっているか

    この車や開発の話を作った（「どっちの AI が成績いいの？」に「先週のモデルは学習データが
    少なかったため…」）か、記録を作った（数や日）返事。「できません」だけの返事は案内しない
    （「目の前の人に挨拶して」に「挨拶はできません」と断ったのを案内した。2026-12-19）
    """
    if not maybe_other_window(question):
        return False
    return bool(
        _ABOUT_PROJECT.search(answer)
        or _ABOUT_PROJECT.search(question)
        or _RECORD_CLAIM.search(answer)
    )


# ------------------------------------------------------------------ 検索で見つかった箇所

# 操作マニュアルのうち、この窓口で答える節
_OUR_SECTION_IDS = ("gui-app", "start-safety")
_OUR_SECTIONS = tuple(f"#/manual?s={section}" for section in _OUR_SECTION_IDS)


def _bare(text: str) -> str:
    return re.sub(r"[\s／|｜:：]+", "", text)


def _manual_parts() -> tuple[str, str]:
    """操作マニュアルの本文を（この窓口で答える節, ほかの節）に分ける"""
    try:
        passages = parse_manual("", MANUAL.read_text(encoding="utf-8"))
    except OSError:
        return "", ""
    ours = [p.text for p in passages if p.href in _OUR_SECTIONS]
    others = [p.text for p in passages if p.href not in _OUR_SECTIONS]
    return _bare("".join(ours)), _bare("".join(others))


def found_in_other_window(question: str, sources: Iterable) -> bool:
    """一番合う箇所が、操作マニュアルの、この窓口の担当でない節か"""
    if _OURS.search(question):
        return False
    first = next(iter(sources), None)
    if first is None or MANUAL.name not in (first.source or first.title):
        return False
    if first.heading_id:
        return first.heading_id not in _OUR_SECTION_IDS
    # 見出しが分からない時（古い NeuraCPU など）は、本文の重なりで見分ける
    ours, others = _manual_parts()
    # 索引は文字数で切るので、前後の節が混ざる。多く重なるほうの節とみなす
    pieces = [_bare(piece) for piece in re.split(r"[\n。]", first.text)]
    pieces = [piece for piece in pieces if len(piece) >= 6]
    in_ours = sum(len(piece) for piece in pieces if piece in ours)
    in_others = sum(len(piece) for piece in pieces if piece in others)
    return in_others > in_ours
