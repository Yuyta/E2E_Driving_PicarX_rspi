"""車輪を動かさずにカメラを左右に振り、周りを何枚かの画像に写す（ROADMAP の M4）。

会話の「周りの様子どう？」と、場所の認識の画像集めで使う。

- 振ってよいかは Pi が決める。走行中、自律走行中、緊急停止中は断られる。カメラが横を向いている間は、
  Pi が走行を拒否する
- 最後に必ず正面へ戻し、落ち着くまで待つ。通信が切れて戻せない時は、Pi が期限切れで自分で戻す
- 画像は Pi から PC に取るだけで、PC の外へは送らない
"""

import asyncio
import base64
import io
import math
import time
from typing import List, NamedTuple, Optional, Sequence

import httpx
from PIL import Image

from src.models import MAX_PAN_DEG
from src.picarx_client.client import CameraPanError

HFOV_DEG = 53.5  # カメラの水平画角
# 水平画角が約53.5°なので、50°ずつ振ると隣の画像と少し重なり、合わせて約150°が写る
AROUND_ANGLES = (-50, 0, 50)
# 1方向ごとに使う時間より長くする。途中で通信が切れたら、この時間で Pi が正面へ戻す
HOLD_MS = 5000
# 向きが落ち着いた後のフレームが届くのを待つ時間
FRESH_TIMEOUT_SEC = 2.0
FRESH_POLL_SEC = 0.05
# 並べた画像の間に入れる黒い線の幅
GAP_PX = 6
# 並べる時の、1枚の幅。小さいほど速いが、細かい物を見落とす。元の画像に対する倍率では決めない。
# 倍率だと、確かめた絵（幅640）と本物のカメラ（幅320）とで、画像認識に渡る大きさが変わる
SHOT_WIDTH = 224


class Shot(NamedTuple):
    angle: int  # 正面が 0、正が右（度）
    image_base64: str


async def _fresh_snapshot(client, settled_at: float, clock, sleep):
    """動いている間に写ったフレームを使わない。Pi は最大0.5秒前のフレームを返すことがある"""
    deadline = settled_at + FRESH_TIMEOUT_SEC
    while True:
        snapshot = await client.get_camera_snapshot()
        if snapshot.age_ms / 1000.0 <= clock() - settled_at:
            return snapshot
        if clock() >= deadline:
            raise CameraPanError("カメラの新しい画像が届きません")
        await sleep(FRESH_POLL_SEC)


async def look_around(
    client,
    angles: Sequence[int] = AROUND_ANGLES,
    clock=time.monotonic,
    sleep=asyncio.sleep,
) -> List[Shot]:
    """`angles` の順にカメラを向けて1枚ずつ写す。

    振れない時は `CameraPanError`、通信の失敗は `httpx.HTTPError` を送出する。
    """
    shots: List[Shot] = []
    try:
        for angle in angles:
            await sleep(await client.pan_camera(angle, HOLD_MS))
            snapshot = await _fresh_snapshot(client, clock(), clock, sleep)
            shots.append(Shot(angle, snapshot.image_base64))
    finally:
        # 途中で失敗した時も、取り消された時も正面へ戻す
        try:
            await sleep(await client.pan_camera(0))
        except (httpx.HTTPError, CameraPanError):
            pass  # Pi が期限切れで戻す
    return shots


def angle_at(x: float, angles: Sequence[int] = AROUND_ANGLES) -> int:
    """`side_by_side` の画像の横の位置（左端 0〜右端 1）が、どの向きか（度、正が右）

    カメラを振れる範囲に収める
    """
    place = min(max(x, 0.0), 1.0) * len(angles)
    index = min(int(place), len(angles) - 1)
    half = math.tan(math.radians(HFOV_DEG / 2))
    offset = math.degrees(math.atan((place - index - 0.5) * 2 * half))
    return round(min(max(sorted(angles)[index] + offset, -MAX_PAN_DEG), MAX_PAN_DEG))


def side_by_side(shots: Sequence[Shot], shot_width: int = SHOT_WIDTH) -> Optional[str]:
    """左から右の順に横へ並べた1枚の JPEG（Base64）。画像を読めなければ None"""
    images = []
    for shot in sorted(shots, key=lambda s: s.angle):
        try:
            image = Image.open(io.BytesIO(base64.b64decode(shot.image_base64))).convert("RGB")
        except (ValueError, OSError):  # 壊れた Base64 と、読めない画像
            return None
        scale = min(shot_width / image.width, 1.0)
        size = (round(image.width * scale), round(image.height * scale))
        images.append(image if size == image.size else image.resize(size, Image.Resampling.BOX))
    if not images:
        return None
    width = sum(image.width for image in images) + GAP_PX * (len(images) - 1)
    wide = Image.new("RGB", (width, max(image.height for image in images)))
    x = 0
    for image in images:
        wide.paste(image, (x, 0))
        x += image.width + GAP_PX
    encoded = io.BytesIO()
    wide.save(encoded, "JPEG", quality=90)
    return base64.b64encode(encoded.getvalue()).decode("ascii")
