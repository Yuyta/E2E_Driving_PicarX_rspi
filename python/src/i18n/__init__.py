"""画面の言葉の切り替え（日本語と英語）

画面の文は、コードに日本語で書く。英語は、その日本語を鍵にした辞書（`en/*.json`）から引く。
日本語の時は何もしないので、表示は辞書に左右されない。

- 鍵の `{0}`、`{1}` は、文の中の値の場所。英語では順番を変えてよい
- `{0|item|items}` は、値が 1 なら前の語、それ以外は後の語になる
- 辞書にない文（利用者が書いたメモなど）は、そのまま出す
- `tests/test_i18n.py` が、英語のない画面の文を見つける

選んだ言語は `data/ui_language.txt` に置き、Control Center、ランチャー、各ツールで共有する。
Control Center のチャットの答えは、質問の言葉に合わせる（src/operator_chat/language.py）。
ロボットとの会話の返事と、ツールがログに出す文は訳さない。
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.files import replacing

PYTHON_DIR = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path(__file__).resolve().parent / "en"
CHOICE = PYTHON_DIR / "data" / "ui_language.txt"
JAPANESE, ENGLISH = "ja", "en"
LANGUAGES = {JAPANESE: "日本語", ENGLISH: "English"}

HAS_JAPANESE = re.compile(r"[ぁ-ヿ㐀-鿿]")
SLOT = re.compile(r"\{(\d+)(?:\|([^|{}]*)\|([^|{}]*))?\}")
# 訳した文をつないだ所。前から順に試す
JOINTS = (("\n", "\n"), ("。", ". "), ("; ", "; "), (" / ", " / "), ("・", " · "), ("、", ", "))
# 訳さない欄: ツールの出力、引数、ファイルの名前
KEPT = {"lines", "args", "command", "path", "dirs", "files"}
# 利用者も書く欄。形が似ただけの文を変えないよう、全体が同じ時だけ訳す
WRITTEN = {"note", "notes"}

_language: Optional[str] = None


def language() -> str:
    """今の言語。途中で混ざらないよう、refresh までは初めに読んだ値を使う"""
    return _language or refresh()


def refresh() -> str:
    """別の画面で変えた言語を読み直す"""
    global _language
    try:
        chosen = CHOICE.read_text("utf-8").strip()
    except OSError:
        chosen = JAPANESE
    _language = chosen if chosen in LANGUAGES else JAPANESE
    return _language


def set_language(chosen: str) -> str:
    """言語を選び、次に開く画面のために残す"""
    global _language
    if chosen not in LANGUAGES:
        raise ValueError(f"言語は {' / '.join(LANGUAGES)} のどれかです")
    with replacing(CHOICE) as f:
        f.write(chosen)
    _language = chosen
    return chosen


@lru_cache(maxsize=None)
def catalog(name: str) -> Dict[str, str]:
    return json.loads((CATALOG_DIR / f"{name}.json").read_text("utf-8"))


@lru_cache(maxsize=1)
def _python_catalog() -> Tuple[Dict[str, str], List[Tuple[re.Pattern, re.Pattern, str]]]:
    """そのまま引く文と、値の入る文の型。型は、決まった文字が多い物から試す"""
    texts: Dict[str, str] = {}
    for path in sorted(CATALOG_DIR.glob("*.json")):
        # Control Center の画面の中の文は、ブラウザが引く。チャットの答えの文は say() が引く
        if path.stem not in ("web", "chat"):
            texts.update(catalog(path.stem))
    slotted = [key for key in texts if SLOT.search(key)]
    slotted.sort(key=lambda key: len(SLOT.sub("", key)), reverse=True)
    return texts, [(_pattern(key, "[^。\n]"), _pattern(key, "."), texts[key]) for key in slotted]


def _pattern(key: str, letter: str) -> re.Pattern:
    """値の入る文の型。値に使える文字を letter で決める"""
    out, end = "", 0
    for slot in SLOT.finditer(key):
        out += re.escape(key[end : slot.start()]) + f"({letter}*?)"
        end = slot.end()
    return re.compile(out + re.escape(key[end:]), re.S)


def fill(text: str, values) -> str:
    def value(slot: re.Match) -> str:
        found = str(values[int(slot[1])])
        if slot[2] is None:
            return found
        return slot[2] if found == "1" else slot[3]

    return SLOT.sub(value, text)


@lru_cache(maxsize=4096)
def _english(text: str) -> Optional[str]:
    """英語の文。辞書から作れなければ None"""
    texts, patterns = _python_catalog()
    if text in texts:
        return texts[text]
    if not HAS_JAPANESE.search(text):
        return text.replace("（", " (").replace("）", ")")
    # 2つの文をまとめて1つの値にしないよう、先に1文ずつの型を試し、つないだ所で分ける
    for pattern, _, english in patterns:
        match = pattern.fullmatch(text)
        if match:
            return fill(english, [_english(v) or v for v in match.groups()])
    for joint, replacement in JOINTS:
        if joint in text:
            parts = [_english(part) for part in text.split(joint)]
            if None not in parts:
                return (
                    replacement.join(parts).strip(" ") if joint == "。" else replacement.join(parts)
                )
    for _, pattern, english in patterns:
        match = pattern.fullmatch(text)
        if match:
            return fill(english, [_english(v) or v for v in match.groups()])
    return None


def tr(text: str, chosen: Optional[str] = None) -> str:
    """画面の文を、今の言語（または chosen）にする"""
    if (chosen or language()) == JAPANESE or not text:
        return text
    return _english(text) or text


def translated(data: Any, chosen: Optional[str] = None, key: str = "") -> Any:
    """画面へ返すデータの中の文を、今の言語（または chosen）にする。元のデータは変えない"""
    if (chosen or language()) == JAPANESE or key in KEPT:
        return data
    if isinstance(data, str):
        return _python_catalog()[0].get(data, data) if key in WRITTEN else tr(data, chosen)
    if isinstance(data, dict):
        return {k: translated(v, chosen, str(k)) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [translated(v, chosen, key) for v in data]
    return data
