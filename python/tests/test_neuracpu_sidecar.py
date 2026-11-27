import re

import pytest

from src.neuracpu.sidecar import (
    Wikipedia,
    best_passages,
    is_relevant,
    join_headings,
    keywords,
    line_range,
    search_terms,
    select_evidence,
    title_candidates,
)


def tokens(text):
    return re.findall(r"\w", text)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("富士山の高さは？", "富士山の高さ"),
        ("ネットで llama.cpp について調べて", "llama.cpp"),
        ("日本の首都はどこ？", "日本の首都"),
        ("Qwen3.5 はいつ発表された？", "Qwen3.5 はいつ発表された"),
        ("？", "？"),
    ],
)
def test_search_terms_drops_question_wording(query, expected):
    assert search_terms(query) == expected


def test_best_passages_keeps_short_text():
    assert best_passages(tokens, "犬", "犬は動物です。猫も動物です。", 100) == (
        "犬は動物です。\n猫も動物です。"
    )


def test_best_passages_picks_overlapping_paragraphs_within_budget():
    text = "冒頭の定義です。\n" + "\n".join(f"関係のない段落{i}です。" * 3 for i in range(20))
    text += "\n富士山の標高は3776メートルです。"
    picked = best_passages(tokens, "富士山の標高", text, 60)
    assert "3776" in picked
    assert picked.startswith("冒頭")  # 冒頭は定義が多いので残す
    assert len(picked) <= 60 * 1.3 + 20


def test_line_range_drops_the_file_name():
    assert line_range({"path": "C:/x/manual.html", "locator": "manual.html:181-204"}) == "181-204行"
    assert line_range({"path": "a.pdf", "locator": "a.pdf:p3"}) == "p3"


@pytest.mark.parametrize(
    "dense, sparse, expected",
    [
        (0.66, 11.7, True),
        (0.53, 4.2, False),
        (0.56, 7.2, False),
        (0.63, 0.0, True),
        (0.56, 9.7, False),
        (0.44, 1.4, False),
    ],
)
def test_is_relevant(dense, sparse, expected):
    assert is_relevant({"dense_score": dense, "sparse_score": sparse}) is expected


@pytest.mark.parametrize(
    "query, expected",
    [
        ("将棋の駒は全部で何枚？", "将棋 駒"),
        ("東京タワーの高さは？", "東京タワー"),  # 送り仮名で切れた1文字は外す
        ("ダイナマイトを発明したのは誰？", "ダイナマイト 発明"),
        ("ネットで llama.cpp について調べて", "llama.cpp"),
        ("Raspberry Pi 5 の最新の OS のバージョンは？", "Raspberry Pi 5 最新 OS バージョン"),
    ],
)
def test_keywords_for_wikipedia(query, expected):
    assert keywords(query) == expected


def test_title_candidates_try_the_noun_phrase_then_the_longest_word():
    assert title_candidates("将棋の駒は全部で何枚？") == ["将棋の駒", "将棋"]
    assert title_candidates("東京タワーの高さは？") == ["東京タワー"]


def test_wikipedia_waits_between_requests_and_caches_answers():
    now = [100.0]
    slept = []
    wiki = Wikipedia(clock=lambda: now[0], sleep=slept.append)
    fetched = []

    def fake_fetch(request):
        fetched.append(request.full_url)
        if "list=search" in request.full_url:
            return {"query": {"search": [{"title": "富士山"}]}}
        page = {"title": "富士山", "extract": "標高3776m", "fullurl": "u"}
        return {"query": {"pages": {"1": page}}}

    wiki._fetch = fake_fetch
    assert wiki.search("富士山の高さは？")[0]["title"] == "富士山"
    assert wiki.search("富士山の高さは？")[0]["title"] == "富士山"
    assert len(fetched) == 2  # 検索と本文の2回。2回目は覚えた答えを使う
    wiki.search("エベレストの標高は？")
    assert slept and all(s == pytest.approx(1.0) for s in slept)  # 続けて問い合わせる時は1秒あける


def test_wikipedia_backs_off_after_429():
    import urllib.error

    now = [0.0]
    wiki = Wikipedia(clock=lambda: now[0], sleep=lambda s: None)
    calls = []

    def limited(request):
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, None)

    wiki._fetch = limited
    with pytest.raises(urllib.error.HTTPError):
        wiki.search("富士山の高さは？")
    with pytest.raises(RuntimeError):
        wiki.search("エベレストの標高は？")  # 待っている間は問い合わせない
    assert len(calls) == 1
    now[0] += Wikipedia.BACKOFF_SEC + 1
    with pytest.raises(urllib.error.HTTPError):
        wiki.search("エベレストの標高は？")
    assert len(calls) == 2


def test_table_cells_stay_separated():
    from html.parser import HTMLParser
    from types import SimpleNamespace

    from src.neuracpu.sidecar import keep_table_cells

    class TextHTMLParser(HTMLParser):  # NeuraCPU の読み取り器と同じ形
        def __init__(self):
            super().__init__()
            self.parts = []
            self.skip_depth = 0

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.parts.append("\n")

        def handle_data(self, data):
            self.parts.append(data)

    module = SimpleNamespace(_TextHTMLParser=TextHTMLParser)
    keep_table_cells(module)
    keep_table_cells(module)  # 2回呼んでも区切りは1つ
    parser = TextHTMLParser()
    parser.feed(
        "<table><tr><td>Control Center を開く</td><td>uv run python -m src.gui.web</td></tr>"
    )
    text = "".join(parser.parts)
    assert "Control Center を開く ｜ uv run python -m src.gui.web" in text


def test_heading_is_kept_with_its_body_and_a_trailing_heading_is_dropped():
    paragraphs = ["## 統合GUIの機能", "ツールを起動します。", "## 画面の呼び方"]
    assert join_headings(paragraphs) == ["統合GUIの機能: ツールを起動します。"]


def test_overlapping_chunks_are_not_repeated_in_the_evidence():
    first = "起動のコマンドは launcher です。\n右上で Control Center を開きます。"
    second = "右上で Control Center を開きます。\nブラウザのアドレスは 127.0.0.1:8765 です。"
    picked = select_evidence(tokens, "Control Center を開く", [first, second], 400)
    text = "\n".join(part for _, part in picked)
    assert text.count("右上で Control Center を開きます。") == 1
    assert "8765" in text
