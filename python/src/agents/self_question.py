"""この車の作りや能力を聞く質問か（「重さは？」「階段は登れる？」「声を変えられる？」）を見分ける。

モデルはこの車のことを知らないので、こういう質問に知識で答えると作り話になる
（「重さは約3キログラムです」「保証期間は1年間です」）。NeuraCPU の会話は、当てはまる質問に
資料だけで答え、資料になければ分からないと答える。

- はっきりほかの物の話（「電気自動車」「人間の耳」「〜を発明したのは」）は、先に外す
- 例文（self_examples.py）との意味の近さで決める。検索サーバーの埋め込みが使えない時は、
  「きみ」「このロボット」のような呼び方と、作りや能力の言葉の両方がある時だけ当てはまる
"""

import re

from src.agents.self_examples import ABOUT_CAR, NOT_ABOUT_CAR
from src.agents.window_guide import OTHER_THINGS
from src.agents.window_meaning import DATA_DIR, WindowMeaning

# この車を指す言葉
_ME = re.compile(
    r"きみ|君|あなた|お前|おまえ|PiCar|ピーカー|この(?:ロボット|車|子)(?!の言葉)|車体|本体", re.I
)
# 作り、能力、手入れの言葉
_SPEC = re.compile(
    r"重さ|体重|大きさ|サイズ|身長|高さ|長さ|横幅|幅は|直径|値段|価格|いくら|何円|メーカー|会社|製品|"
    r"部品|材質|素材|何でできて|型番|性能|画素|解像度|速度|時速|防水|濡れ|保証|寿命|充電|何時間|"
    r"できる|られる|れる(?:の)?[?？]|付いて|付けら|載せ|登れ|変えら|センサー|モーター|メモリ|動いてるの"
)
# この車ではない物と、一般の知識の聞き方
_OTHER = re.compile(
    rf"{OTHER_THINGS.pattern}|発明|歴史|由来|語源|という言葉|とは(?:何|なに)?[?？]?$|"
    r"って(?:何|なに)[?？]?$|の違い|昔|"
    r"(?:私|わたし|僕|ぼく|俺|おれ|うち|父|母|兄|姉|弟|妹|友だち|友達)の"
)
# 気持ちや好みの話は、資料になくても会話として答えてよい
_FEELING = re.compile(
    r"好き|嫌い|思う|気持ち|幸せ|楽し|寂し|悲し|怖|うれし|嬉し|疲れ|眠|夢|友だち|友達"
)
# 例文の交差検証で、作りや能力の質問の87%を見分け、ほかの発言の7%を取り違えた値
LEVEL = 0.0

self_meaning = WindowMeaning(DATA_DIR / "self_examples.npz", ABOUT_CAR, NOT_ABOUT_CAR)


def may_be_about_me(text: str) -> bool:
    """意味の近さを調べる前の、明らかに違うものを外す確かめ"""
    if _FEELING.search(text):
        return False
    return bool(_ME.search(text)) or not _OTHER.search(text)


async def asks_about_me(text: str, client=None) -> bool:
    """この車の作りや能力を聞いているか"""
    text = text.strip()
    if not may_be_about_me(text):
        return False
    if client is not None:
        await self_meaning.prepare(text, client)
    score = self_meaning.score(text)
    if score is None:
        return bool(_ME.search(text) and _SPEC.search(text))
    return score > LEVEL
