"""docs/ja と docs/en が同じ内容か。

訳の良し悪しは見られないので、片方だけを直した時にずれるもの（文書、節、表の行、コード、値、リンク）を
節ごとに比べる。文書を直す時は、必ず両方を直す。
"""

import re
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
JA, EN = ROOT / "docs" / "ja", ROOT / "docs" / "en"
NAMES = sorted(p.name for p in JA.glob("*.md"))
JAPANESE = re.compile(r"[ぁ-ヿ㐀-鿿]")
LINK = re.compile(r"\]\(([^)\s]+)\)")


def _sections(path: Path) -> list[tuple[str, str]]:
    """見出しごとの (見出し, 本文)。コードの中の # は見出しにしない。"""
    sections, fenced = [("", [])], False
    for line in path.read_text("utf-8").splitlines():
        fenced ^= line.lstrip().startswith("```")
        if not fenced and re.match(r"#{1,6} ", line):
            sections.append((line, []))
        else:
            sections[-1][1].append(line)
    return [(title, "\n".join(body)) for title, body in sections]


def _heading(title: str) -> tuple[int, str]:
    """見出しの深さと番号。言葉は言語で違うので比べない。"""
    number = re.match(r"#+ ((?:Phase |Step |M)?\d[\d.]*)?", title)
    return len(title) - len(title.lstrip("#")), (number[1] if number else None) or ""


def _shape(body: str) -> dict:
    prose = re.sub(r"```.*?```", "", body, flags=re.S)
    code = re.findall(r"`([^`\n]+)`", prose)
    return {
        "表の行": len(re.findall(r"^\s*\|", prose, re.M)),
        "箇条書き": len(re.findall(r"^\s*(?:[-*]|\d+\.) ", prose, re.M)),
        "コードの囲み": body.count("```"),
        # 訳す部分（<版> と <version>、画面の言葉）のあるコードは比べない
        "コード": {c for c in code if not JAPANESE.search(c) and "<" not in c},
        # 測った値としきい値。整数は「1万」と 10,000 のように書き方が変わる
        "小数": set(re.findall(r"(?<![A-Za-z0-9_.])\d+\.\d+(?!\.?\d)", prose)),
        "リンク": Counter(x.split("#")[0] for x in LINK.findall(prose) if "../" not in x),
    }


def test_both_languages_have_the_same_documents():
    assert NAMES
    assert sorted(p.name for p in EN.glob("*.md")) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_both_languages_have_the_same_content(name):
    ja, en = _sections(JA / name), _sections(EN / name)
    headings = zip_longest([_heading(t) for t, _ in ja], [_heading(t) for t, _ in en])
    assert [pair for pair in headings if pair[0] != pair[1]] == []
    different = []
    for (title, ja_body), (_, en_body) in zip(ja, en, strict=True):
        left, right = _shape(ja_body), _shape(en_body)
        for key in left:
            if left[key] != right[key]:
                if isinstance(left[key], set):
                    left[key], right[key] = left[key] - right[key], right[key] - left[key]
                different.append(f"{title} {key}: ja {left[key]} / en {right[key]}")
    assert not different, "\n".join(different)


@pytest.mark.parametrize("path", [*JA.glob("*.md"), *EN.glob("*.md"), *ROOT.glob("README*.md")])
def test_links_in_the_documents_work(path):
    for link in LINK.findall(path.read_text("utf-8")):
        if link.startswith("http"):
            continue
        file, _, anchor = link.partition("#")
        target = (path.parent / file).resolve() if file else path
        assert target.exists(), link
        if anchor:
            titles = [t.lstrip("# ").lower() for t, _ in _sections(target)]
            # GitHub の決まり: 記号を除き、空白を - にする
            assert anchor in {re.sub(r"[^\w\- ]", "", t).replace(" ", "-") for t in titles}, link


@pytest.mark.parametrize("name", NAMES)
def test_english_documents_are_in_english(name):
    """日本語は、画面の言葉と発言の例としてだけ（「」とコードの中、例の表）残す。"""
    text = (EN / name).read_text("utf-8")
    text = re.sub(r"```.*?```|`[^`\n]*`|「[^」\n]*」", "", text, flags=re.S)
    # 読み上げる文の表と、コマンドの引数の説明は、後ろに英語を添えてある
    left = [
        line
        for line in text.splitlines()
        if JAPANESE.search(line.replace("[日本語]", ""))
        and not re.search(r"[。ぁ-ヿ㐀-鿿]+ (?:\(|is )|～まって", line)
    ]
    assert left == []
