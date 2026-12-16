"""検索で見つけた根拠の見せ方と、根拠と照らした答えの検査。

どの会話の窓口でも使えるように、LLM も Agent も呼ばない関数だけを置く。検査に引っかかった時に
何と話すかは使う側が決める。
"""

import re
import unicodedata
from typing import List

from src.neuracpu.client import SearchResult

CITATION = re.compile(r"\s*[\[［]\d+[\]］]")

# 判断の LLM が返事の文に、行動やツールの名前（search_local など）を書いてしまうことがある
# （2026-12-13 の実機で「search_local または search_web を使用してください」と読み上げた）
INTERNAL_NAME = re.compile(r"\b[a-z]+_[a-z_]+\b")


def leaks_internal_names(text: str) -> bool:
    return bool(INTERNAL_NAME.search(text))


# 根拠と照らし合わせる数（小さなモデルが作りやすい誤り）と、引用してよい一文の長さ
NUMBER = re.compile(r"\d+(?:\.\d+)?")
QUOTE_MAX_CHARS = 80
KEY_SKIP = set(" 　、。，．,.!！?？「」『』（）()・ー")
SENTENCE = re.compile(r"[^。\n]+[。]?")


def is_broken_answer(answer: str) -> bool:
    """読み上げる中身がない答え（「出典：[1]」のように出典の番号だけ、記号だけなど）。

    「50」「R」のように数字や英字だけでも、質問への正しい答えのことがあるので壊れていない扱い
    """
    body = CITATION.sub("", answer).strip()
    body = re.sub(r"^(出典|参考|資料)[:：]?", "", body).strip(" 　:：。、[]［］")
    return not re.search(r"[A-Za-z0-9\u3040-\u30ff\u3400-\u9fff]", body)


def ungrounded_numbers(answer: str, evidence: str) -> List[str]:
    """答えにあって根拠にない数を返す。「3」は「30」の一部では根拠にならない。

    答えと根拠を同じ区切り方で数に分けて比べる。「127.0.0.1」は両方とも「127.0」「0.1」になるので、
    根拠にある住所やバージョンを答えても根拠のない数とはみなさない
    """
    found = set(NUMBER.findall(evidence))
    return [number for number in NUMBER.findall(answer) if number not in found]


# 根拠と照らす名前: 英数字の語（コマンド、ファイル、製品名）、「」や `` で囲んだ語、長いカタカナ語
LATIN_TERM = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:[./:-][A-Za-z0-9_]+)*")
QUOTED_TERM = re.compile(r"「([^「」]{2,30})」|`([^`\n]{2,60})`")
KATAKANA_TERM = re.compile(r"[ァ-ヴー]{5,}")
# 言い換えに使う普通の言葉と、この車の名前は、根拠になくてもよい
COMMON_TERMS = {"picar-x", "pc", "ai", "ok", "クリック", "パソコン", "ロボットカー", "メートル"}
COMMON_TERMS |= {"センチメートル", "ミリメートル", "キロメートル", "スマートフォン"}


def _plain(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def ungrounded_terms(answer: str, evidence: str) -> List[str]:
    """答えにあって根拠にない名前を返す（「stop オペレーション」「/var/log/…」など）。

    evidence には質問の文も入れて渡す。質問の言葉をそのまま使った答えは、作り話ではない
    """
    found = _plain(evidence)
    answer = CITATION.sub("", answer)
    terms = [first or second for first, second in QUOTED_TERM.findall(answer)]
    terms += LATIN_TERM.findall(answer) + KATAKANA_TERM.findall(answer)
    missing = []
    for term in dict.fromkeys(terms):
        plain = _plain(term).strip("。、")
        if plain and plain not in found and plain not in COMMON_TERMS:
            missing.append(term)
    return missing


def best_sentence(question: str, evidence: str) -> str:
    """質問の内容の文字（漢字・カタカナ・英数字・記号。ひらがなと句読点は除く）を最も多く含む一文"""
    keys = {ch for ch in question if not ("\u3040" <= ch <= "\u309f") and ch not in KEY_SKIP}
    best, best_score = "", 0
    for sentence in SENTENCE.findall(evidence):
        sentence = sentence.strip()
        if len(sentence) < 4 or sentence.startswith("["):
            continue
        score = sum(1 for ch in keys if ch in sentence)
        if score > best_score:
            best, best_score = sentence, score
    return best


def format_evidence(result: SearchResult) -> str:
    blocks = []
    for index, source in enumerate(result.sources, 1):
        where = " ".join(part for part in (source.title, source.locator) if part)
        blocks.append(f"[{index}] {where}\n{source.text}")
    return "\n\n".join(blocks)


def cite(result: SearchResult) -> str:
    names = []
    for source in result.sources:
        name = source.title
        if source.source and source.source != source.title:
            name = f"{source.source}「{source.title}」"
        if source.locator and not source.url:
            name += f" {source.locator}"
        if name not in names:
            names.append(name)
    return "、".join(names)


def spoken(text: str) -> str:
    """読み上げに出典番号は要らない"""
    return CITATION.sub("", text).strip()
