"""カメラの画像を PC のローカル VLM に見せて、見える物を文章にする。

- 画像は Pi から PC へ1枚だけ取り、PC の外へは送らない。Gemini の Agent には説明の文章だけを返す
- CPU で1枚あたり約8秒かかる。聞かれた時だけ使う
- モデルの読み込みに約5.6秒かかるので、空きメモリが足りれば起動時に読み、30分は残す（`warm_up`）
- Gemini が look を使うと決める前に、見始めておく（`prefetch`）。Gemini の1往復分が縮む
- 「周りの様子どう？」では、カメラを左・正面・右に振って写し、1枚ずつ見せる（`look_around`）。
  並べた1枚を見せると、聞くたびに答えが変わった（2026-12-29 実機）。左右の名前はここで付ける
- 生成した画像の試験では、床に置いた細い棒を見落とした。走行の安全の判断には使わない
"""

import asyncio
import re
import time
from typing import List, NamedTuple, Optional

import httpx

from src.config import settings
from src.llm_factory import OLLAMA_NUM_CTX, OLLAMA_NUM_THREAD, LLMFactory
from src.picarx_client.client import CameraPanError, PicarxClient
from src.vision.look_around import Shot, look_around, side_by_side
from src.vision.pc_memory import free_memory_gb

# 画像処理部を持つ元のモデル。会話用のテキスト専用モデルとは別に読み込まれる
VLM_MODEL = "qwen3.5:4b"
# 読み込みに約5.6秒かかる（2026-11-07 計測）。メモリを約3.2GB 使うが、会話の間は残す
VLM_KEEP_ALIVE = "30m"
# 起動時に読み込むのに要る空きメモリ。VLM 3.2 + 会話や確かめのモデル 2.5 + 検索サーバー 0.8。
# これより少ない時は、先に読んでも最初の1枚は約24秒のままで（足りていれば約6秒）、会話の AI の
# 最初の返事が12〜17秒から17〜31秒に延びた（2026-12-23 計測）
WARM_UP_FREE_GB = 6.5
MAX_DESCRIPTION_TOKENS = 120
# 初回はモデルの読み込みを含む
VLM_TIMEOUT_SEC = 60.0
CAMERA_TIMEOUT_SEC = 6.0
# 先に見た結果は、この秒数までに使われなければ捨てる。古い画像で答えないため
PREFETCH_MAX_AGE_SEC = 20.0

LOOK_PROMPT = (
    "これは PiCar-X（床を走る小型ロボットカー）の前方カメラの画像です。"
    "質問に、日本語の1〜2文で答えてください。"
    "画像に写っている物だけを答え、はっきりしない物は「よく分からない」と言ってください。\n"
    "質問: {question}"
)
UNSURE = "よく分からない"
# 見回す時に、1枚ごとに聞く。車の話をすると、写っていない「ロボットカー」を答えることがあった
AROUND_PROMPT = (
    "床に近い高さのカメラで写した室内の画像です。はっきり写っている物の名前だけを、大きい物から3つまで、"
    "日本語で「、」で区切って答えてください。説明は要りません。"
    f"何か分からなければ「{UNSURE}」とだけ答えてください。"
)
MAX_THINGS = 3
# 今見えている物を聞く発言。過去の話は記憶で答えるので含めない
LOOK_QUESTION = re.compile(
    r"(何|なに)(が|か)(見え|写|映|ある|置)|見えるもの|見えてる|見えますか|"
    r"(周り|まわり|部屋).{0,6}(様子|どう|見)|見(回|まわ|渡)(す|し|せ)|カメラ.{0,6}(見|映|写)|"
    r"(映|写)っ(た|てる|ている)(もの|物)"
)
# 正面だけでなく、左右も見る発言
AROUND = re.compile(r"周り|まわり|周囲|見(回|まわ|渡)(す|し|せ)|左右")
# カメラの仕組みや性能の質問。「カメラ映像の遅れは？」に、見えた物を答えていた
ABOUT_CAMERA = re.compile(r"遅れ|遅延|解像度|何枚|何度|フレームレート|角度|設定|仕組み|しきい値")
PAST_WORDS = re.compile(r"さっき|昨日|きのう|前回|この前|先週|覚え")
# 動いてから見る頼みごと。先に見ると動く前の画像になるので、先には見ない
MOTION_WORDS = re.compile(
    r"進ん|進め|前進|下が|さが|後退|バック|戻っ|戻れ|曲が|回っ|回れ|向い|向け|動い|動か|走っ|走ら|行っ|来て"
)
ACKNOWLEDGEMENT = "見てみます。"
CAMERA_FAILED = "カメラの画像を取得できませんでした。"
VLM_FAILED = "画像を認識できませんでした。"
FRONT_ONLY = "カメラを振れなかったので、正面だけ見ました。"


def _direction(angle: int) -> str:
    return "正面" if angle == 0 else ("左" if angle < 0 else "右")


def _seen(angle: int, answer: str) -> str:
    """1枚の答え（物の名前の並び）に、写した向きを付けた文"""
    names = [name.strip() for name in re.split(r"[、,\n]", answer.split("。")[0])]
    names = list(dict.fromkeys(name for name in names if name and UNSURE not in name))[:MAX_THINGS]
    if not names:
        return f"{_direction(angle)}はよく分かりません。"
    return f"{_direction(angle)}には{'、'.join(names)}が見えます。"


def is_look_question(text: str) -> bool:
    if PAST_WORDS.search(text) or ABOUT_CAMERA.search(text):
        return False
    return bool(LOOK_QUESTION.search(text))


class Look(NamedTuple):
    """見た結果。失敗した時は `ok` が False で、`text` に利用者へ伝える文がある"""

    text: str
    ok: bool
    seconds: float = 0.0
    detail: Optional[str] = None


class LocalVision:
    def __init__(
        self, client=None, llm=None, clock=time.monotonic, http=None, free_memory=free_memory_gb
    ):
        self._client = client
        self._llm = llm
        self._clock = clock
        self._http = http
        self._free_memory = free_memory
        self._prefetched = None  # (見始めた時刻, 結果を待つ task)
        # 振っている途中のカメラで、別の質問の画像を写さない
        self._camera_lock = asyncio.Lock()

    def _camera(self):
        if self._client is None:
            self._client = PicarxClient(timeout=CAMERA_TIMEOUT_SEC)
        return self._client

    def _model(self):
        if self._llm is None:
            self._llm = LLMFactory.create_local(
                model=VLM_MODEL,
                temperature=0.0,
                num_predict=MAX_DESCRIPTION_TOKENS,
                keep_alive=VLM_KEEP_ALIVE,
                client_kwargs={"timeout": VLM_TIMEOUT_SEC},
            )
        return self._llm

    async def warm_up(self) -> bool:
        """モデルを読み込んでおく。失敗しても、見る時に読み込み直すだけなので会話は止めない。

        空きメモリが足りない時は読まず、見る時に読む。
        """
        free = self._free_memory()
        if free is not None and free < WARM_UP_FREE_GB:
            return False
        # 見る時と同じ設定で読み込む。num_ctx が違うと、見る時に読み込み直しになる
        body = {
            "model": VLM_MODEL,
            "keep_alive": VLM_KEEP_ALIVE,
            "options": {"num_ctx": OLLAMA_NUM_CTX, "num_thread": OLLAMA_NUM_THREAD},
        }
        try:
            if self._http is not None:
                response = await self._http.post("/api/generate", json=body)
            else:
                async with httpx.AsyncClient(
                    base_url=settings.ollama_base_url, timeout=VLM_TIMEOUT_SEC
                ) as http:
                    response = await http.post("/api/generate", json=body)
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    def prefetch(self, question: str) -> bool:
        """見る質問を受けた時点で見始める。動いてから見る頼みごとでは見ない。

        実行中のイベントループの中から呼ぶ。次の `describe` がこの結果を使う。
        """
        self._discard_prefetch()
        if MOTION_WORDS.search(question):
            return False
        task = asyncio.ensure_future(self._look_now(question))
        self._prefetched = (self._clock(), task)
        return True

    async def describe(self, question: str) -> Look:
        if self._prefetched is not None:
            started, task = self._prefetched
            self._prefetched = None
            if self._clock() - started <= PREFETCH_MAX_AGE_SEC:
                return await task
            task.cancel()
        return await self._look_now(question)

    def _discard_prefetch(self) -> None:
        if self._prefetched is not None:
            self._prefetched[1].cancel()
            self._prefetched = None

    async def _look_now(self, question: str) -> Look:
        started = self._clock()
        around = bool(AROUND.search(question))
        shots = await self._shots_around() if around else None
        try:
            if shots:
                seen = ""
                for shot in shots:
                    seen += _seen(shot.angle, await self._ask(AROUND_PROMPT, shot.image_base64))
                return Look(seen, True, self._clock() - started)
            try:
                async with self._camera_lock:
                    image = (await self._camera().get_camera_snapshot()).image_base64
            except (httpx.HTTPError, ValueError) as error:
                return Look(CAMERA_FAILED, False, detail=str(error))
            text = await self._ask(LOOK_PROMPT.format(question=question.strip()), image)
        except (httpx.HTTPError, ConnectionError, TimeoutError, ValueError) as error:
            return Look(VLM_FAILED, False, detail=str(error))
        return Look((FRONT_ONLY if around else "") + text, True, self._clock() - started)

    async def _ask(self, prompt: str, image: str) -> str:
        """画像を1枚見せて聞く。空の応答は `ValueError`"""
        # 読むと約0.7秒かかる。モデルの名前だけを使う画面では読まない
        from langchain_core.messages import HumanMessage

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image}"},
            ]
        )
        text = str((await self._model().ainvoke([message])).content).strip()
        if not text:
            raise ValueError("空の応答")
        return text

    async def _shots_around(self) -> Optional[List[Shot]]:
        """左・正面・右の画像。走行中などで振れない時は None"""
        try:
            async with self._camera_lock:
                return await look_around(self._camera())
        except (httpx.HTTPError, ValueError, CameraPanError):
            return None

    async def image_around(self) -> Optional[str]:
        """左・正面・右を写して1枚に並べる。走行中などで振れない時は None"""
        shots = await self._shots_around()
        return side_by_side(shots) if shots else None

    async def turn_camera(self, angle: int, hold_ms: int) -> None:
        """カメラをその向きへ向ける。`hold_ms` がたつと、Pi が正面へ戻す"""
        async with self._camera_lock:
            await self._camera().pan_camera(angle, hold_ms)


_shared: Optional[LocalVision] = None


def shared_vision() -> LocalVision:
    """Gemini の look と、ローカル LLM の Agent と、GUI の先読みで同じものを使う"""
    global _shared
    if _shared is None:
        _shared = LocalVision()
    return _shared
