"""立つ位置が変わっても場所を見分けるための画像特徴（DINOv2-small、ROADMAP の M4）。

SIFT は同じ模様を探すので、1〜2m 動いて写る大きさや角度が変わると合わなくなる。DINOv2 は、
14 ピクセル四方の区画ごとに「何が写っているか」を 384 個の数で表すので、位置の違いに強いと見込める
（実際の部屋で効くかは recognize.py で測る）。

PC の CPU だけで動き、画像を外へ送らない。モデルは Git に入らない `data/models/` に置き、
自動ではダウンロードしない。ない時は DINOv2 を使う方法だけを飛ばす。
"""

import functools
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

MODEL_FILE = Path(__file__).resolve().parents[3] / "data/models/dinov2-small/model.onnx"
# Meta の DINOv2-small を ONNX に変換したもの（Apache-2.0、88.5MB）。版を固定する
MODEL_URL = (
    "https://huggingface.co/onnx-community/dinov2-small/resolve/"
    "8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model.onnx"
)
PATCH = 14
GRID = 16  # 縦横の区画の数
# 区画のこの割合より多くが見えていれば使う（残りは人で隠れている）
MIN_VISIBLE = 0.8
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])


@functools.cache
def _session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def available() -> bool:
    return MODEL_FILE.is_file()


def how_to_get() -> str:
    return (
        "DINOv2 のモデルがないので、使う方法を飛ばしました。"
        f"{MODEL_URL} を {MODEL_FILE} へ置くと測れます"
    )


def embed(image: np.ndarray, visible: np.ndarray) -> Optional[np.ndarray]:
    """見えている区画ごとの特徴（n, 384）。長さ1。モデルがなければ None

    `visible` は画像と同じ大きさで、人の範囲が 0、それ以外が 255"""
    if not available():
        return None
    side = GRID * PATCH
    pixels = cv2.resize(image, (side, side), interpolation=cv2.INTER_CUBIC)[..., ::-1]
    batch = ((pixels.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    # 先頭の1つは画像全体の特徴。人の分だけを除けないので使わない
    patches = _session(MODEL_FILE).run(None, {"pixel_values": batch})[0][0][1:]
    seen = cv2.resize(visible, (GRID, GRID), interpolation=cv2.INTER_AREA).ravel()
    patches = patches[seen > MIN_VISIBLE * 255]
    return patches / np.maximum(np.linalg.norm(patches, axis=1, keepdims=True), 1e-9)
