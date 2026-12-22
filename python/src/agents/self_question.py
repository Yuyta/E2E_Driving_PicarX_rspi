"""この車の作りや能力を聞く質問か（「重さは？」「階段は登れる？」「声を変えられる？」）を見分ける。

モデルはこの車のことを知らないので、こういう質問に知識で答えると作り話になる
（「重さは約3キログラムです」「保証期間は1年間です」）。NeuraCPU の会話は、当てはまる質問に
資料だけで答え、資料になければ分からないと答える。

- はっきりほかの物の話（「電気自動車」「人間の耳」「〜を発明したのは」）は、先に外す
- 例文（self_examples.py）との意味の近さで決める。検索サーバーの埋め込みが使えない時は、
  「きみ」「このロボット」のような呼び方と、作りや能力の言葉の両方がある時だけ当てはまる

Gemini は資料を検索しないので、ツールを使わずに答えた返事が、渡した画面の説明と参考情報に
基づくかを、PC の中の AI に「はい・いいえ」で確かめる（unfounded_about_me、段5）。PC の中の AI が
答えられない時は、文字の重なりで確かめる。
"""

import asyncio
import json
import os
import re
import time
import unicodedata
from functools import lru_cache
from typing import Iterable, Optional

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
# 例文の交差検証で、作りや能力の質問の87%を見分け、ほかの発言の7%を取り違えた値
LEVEL = 0.0

self_meaning = WindowMeaning(DATA_DIR / "self_examples.npz", ABOUT_CAR, NOT_ABOUT_CAR)


def may_be_about_me(text: str) -> bool:
    """意味の近さを調べる前の、明らかに違うものを外す確かめ。

    気持ちや好みの話（「走るのは好き？」）は、例文（NOT_ABOUT_CAR）との意味の近さで外れる。
    語の一覧で外していたが、外さなくても評価の答えは変わらなかった（調査の報告書 5.8）
    """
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


# 名前と数。根拠にも質問にもない名前や数が返事にあれば、確かめるまでもなく作り話とみなす
_NAMED = re.compile(r"[A-Za-z][A-Za-z0-9+#.-]*|[ァ-ヴー]{2,}")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def new_words(question: str, answer: str, sources: Iterable[str]) -> list[str]:
    """根拠にも質問にもない、名前（英字とカタカナの語）と数

    PC の中の AI は、「SunFounder です」「4メートル先まで測れます」のような返事を、根拠になくても
    通すことがあった（2026-12-23）
    """
    known = unicodedata.normalize("NFKC", "\n".join([question, *sources])).lower()
    said = unicodedata.normalize("NFKC", answer)
    numbers = set(_NUMBER.findall(known))
    return [word for word in _NAMED.findall(said) if word.lower() not in known] + [
        number for number in _NUMBER.findall(said) if number not in numbers
    ]


# PC の中の AI に、返事が根拠から言えるかを聞く（docs/CHAT_IMPROVEMENT_RESEARCH.md の 5.10）。
# 文字の重なりより、根拠から言える返事を多く通し、言えない返事を多く止めた
CHECK_ENV = "PICARX_MODEL_CHECK"  # "0" で止めて、文字の重なりだけで確かめる
CHECK_SECONDS = 8.0  # これより遅い時（モデルの読み込み中など）は、文字の重なりで確かめる
CHECK_TOKENS = 20
# 最後に使ってからこの間は、モデルがメモリにあるとみなす（Ollama が手放すのは10分後）
CHECKER_LOADED_SEC = 9 * 60
_checker_used = float("-inf")  # 確かめのモデルが最後に答えた時刻（time.monotonic）
_reading_ahead = 0  # 先に読ませている途中の数
CHECK_PROMPT = (
    "根拠の文と、質問への返事がある。返事に書いてある事実（場所、数、できること、状態）が、"
    "すべて根拠の文から言えるなら supported を true にする。根拠にない事実や、根拠と違う事実が"
    "1つでもあれば false。物の付いている場所や向き（前、後ろ、横）、数が根拠と違う時も false。"
    "根拠に「できる」と書いていないことを「できる」と答えたら false。"
    "返事が正しそうでも、根拠に書いていなければ false。JSON だけを書く。"
)
CHECK_SCHEMA = {
    "type": "object",
    "properties": {"supported": {"type": "boolean"}},
    "required": ["supported"],
}


@lru_cache(maxsize=1)
def _checker():
    from src.config import settings
    from src.llm_factory import LLMFactory

    return LLMFactory.create_local(
        model=settings.neuracpu_model,
        temperature=0.0,
        num_predict=CHECK_TOKENS,
        format=CHECK_SCHEMA,
    )


def _check_messages(question: str, sources: Iterable[str], answer: str = ""):
    """根拠と質問を先に置く。答えの前までは、read_ahead が読んだ所を使い回せる"""
    from langchain_core.messages import HumanMessage, SystemMessage

    evidence = "\n".join(source for source in sources if source)
    text = f"根拠:\n{evidence}\n\n質問: {question}\n返事: {answer}"
    return [SystemMessage(content=CHECK_PROMPT), HumanMessage(content=text)]


async def read_ahead(question: str, sources: Iterable[str], client=None) -> None:
    """Gemini が答えを書いている間に、確かめ役のモデルと根拠を先に読ませておく。

    この車の作りや能力の質問の時だけ。Gemini を選んでいる時は PC の中の AI が読み込まれて
    いないので、最初の1回は CHECK_SECONDS だけ待たせた後、文字の重なりに戻っていた
    （2026-12-22）。読み込みが答えに間に合わなければ、supported は待たずに文字の重なりへ譲り、
    読み込みは続けて次の質問から使う。失敗しても何も変えない
    """
    global _checker_used, _reading_ahead
    from src.agents.intent_judge import about_me_for_turn

    try:
        if os.environ.get(CHECK_ENV) == "0" or not await about_me_for_turn(question, client):
            return
        _reading_ahead += 1
        try:
            await _checker().ainvoke(_check_messages(question, sources))
            _checker_used = time.monotonic()
        finally:
            _reading_ahead -= 1
    except Exception:
        pass


def _still_loading() -> bool:
    """先読みの途中で、モデルがまだメモリにないらしいか"""
    return _reading_ahead > 0 and time.monotonic() - _checker_used > CHECKER_LOADED_SEC


async def supported(question: str, answer: str, sources: Iterable[str]) -> Optional[bool]:
    """返事が根拠から言えるか。PC の中の AI が答えられない時は None"""
    global _checker_used
    if os.environ.get(CHECK_ENV) == "0" or _still_loading():
        return None
    try:
        reply = await asyncio.wait_for(
            _checker().ainvoke(_check_messages(question, sources, answer)), CHECK_SECONDS
        )
        _checker_used = time.monotonic()
        value = json.loads(str(reply.content)).get("supported")
    except Exception:  # Ollama が動いていない、遅い、形が違う
        return None
    return value if isinstance(value, bool) else None


async def unfounded_about_me(
    question: str, answer: str, sources: Iterable[str], client=None
) -> bool:
    """この車の作りや能力の質問に、根拠の文にない中身で答えたか（作り話の疑い）"""
    # 判定器が自信を持った時はその種類で、なければ規則で決める（intent_judge.py、段2）
    from src.agents.intent_judge import about_me_for_turn

    if not await about_me_for_turn(question, client):
        return False
    sources = list(sources)
    if new_words(question, answer, sources):
        return True
    verdict = await supported(question, answer, sources)
    if verdict is not None:
        return not verdict
    return grounded_share(answer, sources) < GROUNDED
