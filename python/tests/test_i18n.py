"""画面の日本語と英語（src/i18n）"""

import json
import re
import tomllib

import pytest
import ui_texts

import src.i18n as i18n
from src.models import REASON_TEXT

STATIC = ui_texts.SRC / "gui/web/static"
# 訳さずに残す、ウィンドウの文: ロボットとの会話、頼みの言葉、状態を見分ける言葉
CONVERSATION = {
    "停止しました。",
    "発話します。",
    "応答を取得できませんでした。",
    "こんにちは。PiCar-Xです。",
    "喋って",
    "しゃべって",
    "話して",
    "発話して",
    "高負荷",
}
# 表に置き、表示する時に tr() へ渡す文
SHOWN_LATER = {"話す・動かす", "運転してデータを集める", "集めたデータを見る"}


def slots(text):
    return sorted({slot[1] for slot in i18n.SLOT.finditer(text)})


def python_texts():
    texts = {}
    for path in i18n.CATALOG_DIR.glob("*.json"):
        if path.stem != "web":
            texts.update(i18n.catalog(path.stem))
    return texts


def html_texts(html):
    """HTML の中の、画面に出る文"""
    html = re.sub(r"<!--.*?-->|<(script|style)\b.*?</\1>", "", html, flags=re.S)
    found = re.findall(r'(?:title|aria-label|placeholder)="([^"]+)"', html)
    found += [text.strip() for text in re.findall(r">([^<]+)<", html)]
    return {text for text in found if i18n.HAS_JAPANESE.search(text)}


def test_every_text_from_the_server_has_english():
    assert {t: at for t, at in ui_texts.server_texts().items() if t not in python_texts()} == {}


def test_every_text_of_the_windows_has_english():
    wrapped, bare = ui_texts.window_texts()
    have = python_texts()
    assert {text: at for text, at in wrapped.items() if text not in have} == {}
    assert set(bare) == CONVERSATION | SHOWN_LATER
    assert SHOWN_LATER <= set(have)


def test_every_text_of_control_center_has_english():
    wrapped, bare = ui_texts.script_texts(STATIC / "app.js")
    have = i18n.catalog("web")
    assert {t for t in wrapped if i18n.HAS_JAPANESE.search(t) and t not in have} == set()
    script = (STATIC / "app.js").read_text("utf-8")
    uses = re.findall(r'\btr\.as\("([^"]+)", "([^"]+)"\)', script)
    assert uses
    assert [f"{text}（{use}）" for text, use in uses if f"{text}（{use}）" not in have] == []
    # 使う場所の名前は画面に出ない。チャットは日本語で答えるので、質問の例も日本語のまま
    assert len(set(bare) - {use for _, use in uses}) == 4, bare
    page = html_texts((STATIC / "index.html").read_text("utf-8"))
    assert {t for t in page if t not in have} == set()


def test_every_cause_and_stop_reason_has_english():
    def texts(data):
        if isinstance(data, dict):
            data = list(data.values())
        if isinstance(data, list):
            return [text for value in data for text in texts(value)]
        return [data] if isinstance(data, str) and i18n.HAS_JAPANESE.search(data) else []

    causes = tomllib.loads((ui_texts.PYTHON_DIR / "configs/causes.toml").read_text("utf-8"))
    shown = texts(causes) + list(REASON_TEXT.values())
    assert [t for t in shown if i18n.HAS_JAPANESE.search(i18n.tr(t, i18n.ENGLISH))] == []


@pytest.mark.parametrize("path", sorted(i18n.CATALOG_DIR.glob("*.json")), ids=lambda p: p.stem)
def test_english_keeps_the_values_and_has_no_japanese(path):
    for japanese, english in json.loads(path.read_text("utf-8")).items():
        # 単位の「回」のように、英語では要らない語だけが空になる
        assert english or len(japanese) <= 2, japanese
        assert slots(english) == slots(japanese), japanese
        # ロボットに言う言葉は、日本語のまま「」で見せる
        rest = re.sub("「[^」]*」", "", english)
        assert not i18n.HAS_JAPANESE.search(rest), f"{japanese}: {english}"


def test_english_fills_in_values_and_plurals():
    assert i18n.tr("保存 1 フレーム", "en") == "1 frame saved"
    assert i18n.tr("保存 1,234 フレーム", "en") == "1,234 frames saved"
    assert i18n.tr("前進できません: 障害物が近い", "en") == "Cannot drive forward: obstacle nearby"


def test_values_do_not_swallow_the_sentence_before():
    # 前の文を、後の文の値（回数など）に入れない
    first, second = "車を確認しています…", "保存 2 フレーム"
    assert i18n.tr(f"{first}。{second}", "en") == "Checking the car…. 2 frames saved"


def test_japanese_and_unknown_texts_are_shown_as_they_are():
    assert i18n.tr("保存 1 フレーム") == "保存 1 フレーム"
    assert i18n.tr("うちの猫が前を通った", "en") == "うちの猫が前を通った"
    data = {"note": "保存 1 フレーム", "lines": ["前進"], "title": "前進"}
    assert i18n.translated(data, "en") == {**data, "title": "Forward"}


def test_the_chosen_language_is_shared_by_the_next_window():
    assert i18n.language() == "ja"
    i18n.set_language("en")
    i18n._language = None
    assert i18n.language() == "en"
    i18n.CHOICE.write_text("fr", "utf-8")
    assert i18n.refresh() == "ja"
    with pytest.raises(ValueError):
        i18n.set_language("fr")


def manual(name):
    return re.sub(r"<!--.*?-->", "", (STATIC / name).read_text("utf-8"), flags=re.S)


def test_both_manuals_have_the_same_structure():
    """日本語と英語の操作マニュアルは、章、表、リンク、引数が同じ順に並ぶ"""
    blocks = r"<(/?(?:section|h\d|p|ul|ol|li|table|thead|tbody|tr|td|th|div)\b[^>]*)>"
    japanese, english = manual("manual.html"), manual("manual.en.html")
    assert re.findall(blocks, japanese) == re.findall(blocks, english)
    for pattern in (r'href="[^"]+"', r"<code>(--[\w-]+)"):
        assert sorted(re.findall(pattern, japanese)) == sorted(re.findall(pattern, english))


def test_the_english_manual_has_no_japanese_except_words_for_the_robot():
    text = re.sub("「[^」]*」", "", manual("manual.en.html"))
    left = [line.strip() for line in text.splitlines() if re.search("[ぁ-んァ-ヶ一-鿿]", line)]
    # 切り替えのボタンは相手の言葉で書いてあり、部屋の名前は引数の例
    assert all("日本語" in line or "寝室" in line for line in left), left
