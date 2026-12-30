"""「こっちを見て」: 止まったままカメラを左右に振り、見つけた人の方へ向ける（ROADMAP の M9）

- 人を見つけるのは、PC の中で動く画像認識（会話の「何が見える？」と同じモデル）。画像は PC の
  外へ送らない
- 車のカメラは床に近く、上には向けられない。顔ではなく、足や服も含めた人の左右の位置に合わせる
- 向けてよいかは Pi が決める。走行中や緊急停止中は断られ、期限が来たら Pi が自分で正面へ戻す
- 声の方向は分からない（車のマイクは1つ）ので、見回して探す

人の範囲を答えさせる方法（e2e/places/people.py）は、1回30秒かかり、向きも20度以上ずれた。
横の位置の数字を1つだけ答えさせると約9秒になった（合成した絵、2026-12-23）。画像の大きさは
「周りの様子どう？」と同じ（`look_around.SHOT_WIDTH`）。幅320にすると16秒かかり、向きの正しさは
変わらなかった。

本物のカメラと実際の人（1人、1部屋、6か所）では、人の中心とのずれは最大11度だった（2026-12-30）。
1枚ずつ左右の端を答えさせる方法は、時間が約2倍かかり、近くの人では良くならなかった。
"""

import json
from typing import Awaitable, Callable, Optional

import httpx

from src.agents.motion_guard import FACE, spoken
from src.config import settings
from src.llm_factory import OLLAMA_NUM_CTX, OLLAMA_NUM_THREAD
from src.models import MAX_PAN_HOLD_MS
from src.picarx_client.client import CameraPanError
from src.vision.local_vlm import (
    VLM_FAILED,
    VLM_KEEP_ALIVE,
    VLM_MODEL,
    LocalVision,
    shared_vision,
)
from src.vision.look_around import angle_at

ACKNOWLEDGEMENT = "見回してみます。"
FACED = "はい、そちらを見ています。"
NOBODY = "見回しましたが、人が見つかりませんでした。前か、斜め前に来てください。"
CANNOT_TURN = "今はカメラを振れません。止まっている時に、もう一度言ってください。"
# 会話の上限（60秒）より先に諦める。モデルの読み込みを含む
FIND_TIMEOUT_SEC = 45.0
PROMPT = (
    "Three photos taken by a small robot on the floor, joined side by side: left, center, right. "
    "Is a person, or a part of a person such as legs or feet, visible? "
    'Answer JSON {"person":true or false,"x":horizontal center of the nearest person in the whole '
    "picture, 0 (left edge) to 1000 (right edge), or -1 if nobody}."
)
SCHEMA = {
    "type": "object",
    "properties": {"person": {"type": "boolean"}, "x": {"type": "integer"}},
    "required": ["person", "x"],
}


def asks_to_face(text: str) -> bool:
    """「こっちを見て」「私の方を向いて」のような頼みか"""
    return FACE.fullmatch(spoken(text)) is not None


async def find_person(image_base64: str) -> Optional[float]:
    """一番近い人の、画像の中の横の位置（左端 0〜右端 1）。いなければ None

    失敗は `httpx.HTTPError` か `ValueError`
    """
    body = {
        "model": VLM_MODEL,
        "stream": False,
        "think": False,
        "keep_alive": VLM_KEEP_ALIVE,
        "format": SCHEMA,
        # num_ctx が会話と違うと、Ollama がモデルを読み込み直す
        "options": {
            "temperature": 0,
            "num_predict": 30,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_thread": OLLAMA_NUM_THREAD,
        },
        "messages": [{"role": "user", "content": PROMPT, "images": [image_base64]}],
    }
    async with httpx.AsyncClient(
        base_url=settings.ollama_base_url, timeout=FIND_TIMEOUT_SEC
    ) as http:
        response = await http.post("/api/chat", json=body)
    response.raise_for_status()
    try:
        answer = json.loads(response.json()["message"]["content"])
        person, x = answer["person"], int(answer["x"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"画像認識の答えを読めません: {error}") from error
    return min(x, 1000) / 1000 if person and x >= 0 else None


async def face_user(
    vision: Optional[LocalVision] = None,
    find: Callable[[str], Awaitable[Optional[float]]] = find_person,
) -> str:
    """カメラを人の方へ向けて、話す返事を返す"""
    vision = vision or shared_vision()
    image = await vision.image_around()
    if image is None:
        return CANNOT_TURN
    try:
        place = await find(image)
    except (httpx.HTTPError, ValueError):
        return VLM_FAILED
    if place is None:
        return NOBODY
    try:
        await vision.turn_camera(angle_at(place), MAX_PAN_HOLD_MS)
    except (httpx.HTTPError, CameraPanError):
        return CANNOT_TURN
    return FACED
