"""この車の作りや能力を聞く質問か（「重さは？」「階段は登れる？」「声を変えられる？」）を見分ける。

モデルはこの車のことを知らないので、こういう質問に知識で答えると作り話になる
（「重さは約3キログラムです」「保証期間は1年間です」）。NeuraCPU の会話は、当てはまる質問に
資料だけで答え、資料になければ分からないと答える。

- はっきりほかの物の話（「電気自動車」「人間の耳」「〜を発明したのは」）は、先に外す
- 例文（self_examples.py）との意味の近さで決める。検索サーバーの埋め込みが使えない時は、
  「きみ」「このロボット」のような呼び方と、作りや能力の言葉の両方がある時だけ当てはまる

Gemini は資料を検索しないので、ツールを使わずに答えた返事が、渡した画面の説明と参考情報に
基づくかを文字の重なりで確かめる（unfounded_about_me）。
"""

import re
import unicodedata
from typing import Iterable

from src.agents.other_things import OTHER_THINGS
from src.agents.self_examples import ABOUT_CAR, NOT_ABOUT_CAR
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


NOT_IN_DOCS = "それは、わたしの資料に書いていないので、分かりません。"
# 返事の文字の3つ組のうち、根拠の文にもある割合がこれより低ければ、根拠なしとみなす。
# 2026-12-18 の Gemini の返事で、作り話（「全高は約15センチです」）は 0.10 以下、
# 画面の説明から答えた返事（「0.4 秒だけ前に進みます」）は 0.23 以上だった。
# 同じ返事で決めた値で、調整に使っていない返事ではまだ確かめていない
GROUNDED = 0.15
# 根拠の文になくても数えない語（名前は参考情報と指示の文にしかない）
_NAMES = re.compile(r"PiCar-?X|ピカーX", re.I)


def _plain(text: str) -> str:
    text = _NAMES.sub("", unicodedata.normalize("NFKC", text))
    return re.sub(r"[\s、。，,.「」『』（）()！!？?・*`:：]", "", text)


def grounded_share(answer: str, sources: Iterable[str]) -> float:
    """返事の文字の3つ組のうち、根拠の文にもある割合"""
    answer = _plain(answer)
    grams = {answer[i : i + 3] for i in range(len(answer) - 2)}
    if not grams:
        return 1.0
    source = "\n".join(_plain(text) for text in sources)
    return sum(gram in source for gram in grams) / len(grams)


async def unfounded_about_me(
    question: str, answer: str, sources: Iterable[str], client=None
) -> bool:
    """この車の作りや能力の質問に、根拠の文にない中身で答えたか（作り話の疑い）"""
    # 判定器が自信を持った時はその種類で、なければ規則で決める（intent_judge.py、段2）
    from src.agents.intent_judge import about_me_for_turn

    if not await about_me_for_turn(question, client):
        return False
    return grounded_share(answer, sources) < GROUNDED
