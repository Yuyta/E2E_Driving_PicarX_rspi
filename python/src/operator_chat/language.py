"""統合チャットの答えの言葉。英語の質問には英語で答える

記録や決まった答えの文は、コードに日本語で書き、`say("走行記録: {0} 回", 15)` の形で作る。英語で
答えている間は、その日本語を鍵に `src/i18n/en/chat.json` から英語を引く。日本語の時は、書いた文の
まま。画面の言葉（src/i18n）とは別で、質問の言葉で決まる。
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable, Iterator

from src import i18n
from src.i18n import ENGLISH, JAPANESE

_answering: ContextVar[str] = ContextVar("answering", default=JAPANESE)


def in_english() -> bool:
    return _answering.get() == ENGLISH


@contextmanager
def answering_in(language: str) -> Iterator[None]:
    """この中で作る文の言葉を決める。スレッドごとに別なので、同時の質問と混ざらない"""
    token = _answering.set(language)
    try:
        yield
    finally:
        _answering.reset(token)


def word(value: Any) -> Any:
    """文に入れる値の英語（英語で答える時だけ呼ぶ）。決まった語（「合格」など）だけを英語にし、利用者が書いた文は変えない"""
    return i18n.catalog("chat").get(value, value) if isinstance(value, str) else value


def say(text: str, *values: Any) -> str:
    """決まった文を、答えの言葉で作る"""
    if in_english():
        text, values = word(text), tuple(word(value) for value in values)
    return i18n.fill(text, values)


def listed(items: Iterable[str]) -> str:
    return ", ".join(map(word, items)) if in_english() else "、".join(items)


def shown(text: str) -> str:
    """Control Center の画面にも出す文（確認すること、不合格の理由、ツールの名前）"""
    return i18n.tr(text, ENGLISH) if in_english() else text
