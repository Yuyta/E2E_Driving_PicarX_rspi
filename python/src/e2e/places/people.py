"""集めた画像に写り込んだ人（足、手、服）を見つけ、場所の照合から外す（ROADMAP の M4）

同じ人の足や服が別の部屋の画像にも写ると、それを手がかりに場所を間違える。人の写った範囲だけを
特徴点と色の計算から外し（recognize.py の `extract`）、ほとんどが人で隠れた画像は使わない。

- 見つけるのは PC の中で動く画像認識（会話の「何が見える？」と同じモデル）。画像は PC の外へ送らない
- 1枚に5〜20秒かかるので、結果を `visit.json` に残して2度は調べない。元の画像は消さず、変えない
- 見落としや間違いがありうる。`--sheet` で、見つけた範囲に枠を描いた一覧を作って目で確かめられる

`recognize` は調べていない画像を先に調べるので、普段は実行しなくてよい:
    uv run python -m src.e2e.places.people
    uv run python -m src.e2e.places.people --sheet
"""

import argparse
import base64
import functools
import json
import re
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import cv2
import httpx
import numpy as np

from src.config import settings
from src.e2e.places.images import (
    Box,
    CollectError,
    ShotRecord,
    Visit,
    default_images_dir,
    load_visits,
    save_visit,
)
from src.llm_factory import OLLAMA_NUM_CTX, OLLAMA_NUM_THREAD
from src.vision.local_vlm import VLM_MODEL

# 最初の1枚はモデルの読み込みを含む
TIMEOUT_SEC = 120.0
KEEP_ALIVE = "10m"
MAX_BOXES = 6
# 1枚にかかる秒数（PC の CPU。続けて処理して熱くなると遅くなる）
SECONDS_PER_PICTURE = (5, 20)
# 床の高さから見ると、足の上には脚と体がある。脚を見落としても外れるように、上端まで人とみなす
STANDING = re.compile(r"foot|feet|sock|shoe|slipper|leg|trouser|pants|ankle|knee", re.I)
# 座標は画像の大きさによらず 0〜1000 で返る
SCALE = 1000
# 位置だけを聞くと、一部だけ写った足を見落とした（2026-12-16、60枚のうち6枚）。
# 写っているかを先に答えさせてから、位置を答えさせる
PROMPT = (
    "This photo was taken near the floor by someone holding a small camera. Is any part of a "
    "person (foot, sock, shoe, leg, trousers, hand, arm) visible, even partly or blurred? "
    'Answer JSON {"visible":"<all visible parts, or none>","people":['
    '{"part":"leg","bbox_2d":[x1,y1,x2,y2]},{"part":"foot","bbox_2d":[x1,y1,x2,y2]}]} '
    "with one box for every visible part, legs and trousers as well as feet, coordinates from "
    '0 to 1000. If no part of a person is visible, "visible" is "none" and "people" is [].'
)
SCHEMA = {
    "type": "object",
    "properties": {
        "visible": {"type": "string", "maxLength": 60},
        "people": {
            "type": "array",
            "maxItems": MAX_BOXES,
            "items": {
                "type": "object",
                "properties": {
                    "part": {"type": "string"},
                    "bbox_2d": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
                "required": ["part", "bbox_2d"],
            },
        },
    },
    "required": ["visible", "people"],
}


def parse_boxes(text: str) -> List[Box]:
    """モデルの答えを、画像の幅と高さに対する割合（左、上、右、下）にする"""
    boxes = []
    for person in json.loads(text)["people"]:
        x1, y1, x2, y2 = (min(max(v / SCALE, 0.0), 1.0) for v in person["bbox_2d"])
        if x2 > x1 and y2 > y1:
            boxes.append((x1, 0.0 if STANDING.search(person["part"]) else y1, x2, y2))
    return boxes


def find_people(jpeg: bytes, http: httpx.Client) -> List[Box]:
    """画像の中の人の範囲。失敗は `httpx.HTTPError` か `ValueError`"""
    body = {
        "model": VLM_MODEL,
        "stream": False,
        "think": False,
        "keep_alive": KEEP_ALIVE,
        "format": SCHEMA,
        "options": {
            "temperature": 0,
            "num_predict": 300,
            # 会話と同じ値にする。違うと Ollama がモデルを読み込み直す
            "num_ctx": OLLAMA_NUM_CTX,
            "num_thread": OLLAMA_NUM_THREAD,
        },
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [base64.b64encode(jpeg).decode("ascii")],
            }
        ],
    }
    response = http.post("/api/chat", json=body)
    response.raise_for_status()
    try:
        return parse_boxes(response.json()["message"]["content"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"画像認識の答えを読めません: {error}") from error


def unchecked(visits: Sequence[Visit]) -> int:
    return sum(shot.people is None for visit in visits for shot in visit.shots)


def check_visits(
    visits: Sequence[Visit],
    find: Optional[Callable[[bytes], List[Box]]] = None,
    out: Callable[[str], None] = functools.partial(print, flush=True),
) -> None:
    """まだ調べていない画像を調べて、訪問ごとに保存する。途中で止めても、続きから調べられる"""
    total = unchecked(visits)
    if not total:
        return
    low, high = (max(1, round(total * seconds / 60)) for seconds in SECONDS_PER_PICTURE)
    out(f"人の写り込みを PC の中だけで調べます（{total}枚、{low}〜{high}分）")
    with httpx.Client(base_url=settings.ollama_base_url, timeout=TIMEOUT_SEC) as http:
        find = find or (lambda jpeg: find_people(jpeg, http))
        done = failed = 0
        for visit in visits:
            todo = [shot for shot in visit.shots if shot.people is None]
            try:
                for shot in todo:
                    try:
                        shot.people = find((visit.folder / shot.file).read_bytes())
                    except ValueError:
                        failed += 1  # 答えの形が崩れた画像だけ飛ばす。次の時に調べ直す
                    except httpx.HTTPError as error:
                        raise CollectError(
                            "画像認識（Ollama）を使えないので、人の写り込みを調べられません: "
                            f"{error or type(error).__name__}"
                        ) from error
                    done += 1
                    if done % 10 == 0:
                        save_visit(visit)
                        out(f"  {done}/{total}枚")
            finally:
                if todo:
                    save_visit(visit)
    found = sum(bool(shot.people) for visit in visits for shot in visit.shots)
    out(
        f"人が写っていた画像: {found}枚" + (f"、調べられなかった画像: {failed}枚" if failed else "")
    )


def draw_sheet(visit: Visit, only_people: bool = True, columns: int = 5) -> Optional[np.ndarray]:
    """見つけた範囲を赤い枠で示した一覧。目で確かめる用"""
    tiles = []
    for shot in visit.shots:
        if only_people and not shot.people:
            continue
        tiles.append(_tile(visit, shot))
    if not tiles:
        return None
    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (-len(tiles) % columns)
    return np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])


def _tile(visit: Visit, shot: ShotRecord) -> np.ndarray:
    data = np.frombuffer((visit.folder / shot.file).read_bytes(), np.uint8)
    image = cv2.resize(cv2.imdecode(data, cv2.IMREAD_COLOR), (320, 240))
    for x1, y1, x2, y2 in shot.people or []:
        corners = (round(x1 * 320), round(y1 * 240)), (round(x2 * 320), round(y2 * 240))
        cv2.rectangle(image, *corners, (0, 0, 255), 2)
    label = Path(shot.file).stem
    cv2.putText(image, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(image, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return cv2.copyMakeBorder(image, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Find people in the place pictures (M4)")
    parser.add_argument("--images", default=str(default_images_dir()), help="Picture folder")
    parser.add_argument("--sheet", action="store_true", help="Also draw sheets to check by eye")
    args = parser.parse_args(argv)
    try:
        visits = load_visits(args.images)
        check_visits(visits)
        if args.sheet:
            for visit in visits:
                for name, only in (("people", True), ("all", False)):
                    sheet = draw_sheet(visit, only)
                    if sheet is None:
                        continue
                    path = visit.folder / f"sheet_{name}.jpg"
                    path.write_bytes(cv2.imencode(".jpg", sheet)[1].tobytes())
                    print(f"一覧: {path}")
    except CollectError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
