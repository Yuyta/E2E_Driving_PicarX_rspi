"""発言を、例文との意味の近さで見分ける部分（window_guide.py と self_question.py が使う）。

文の意味は、NeuraCPU の検索サーバーの埋め込み（POST /embed。この PC の中だけ）で比べる。
検索サーバーが動いていない時や、古い NeuraCPU の時は何もせず、window_guide.py は今までどおり
文字の並びだけで決める。このために検索サーバーを起動することはない。

- 例文の埋め込みは初めの1回だけ背景で作り（約640文で1分ほど）、data/neuracpu/ に残す
- 利用者の発言は、埋め込みも文もファイルに残さない
"""

import asyncio
import hashlib
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from src.agents.window_examples import OTHER_WINDOW, THIS_WINDOW
from src.neuracpu.client import EMBED_TIMEOUT_SEC

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "neuracpu"
CACHE_FILE = DATA_DIR / "window_examples.npz"
# 線形の判定の正則化。値は例文の中の交差検証で選んだ（docs/CHAT_RESPONSIBILITY_PLAN.md）
RIDGE = 1.0
KEEP = 256


class MeaningJudge:
    """例文の埋め込みから作る線形の判定。正なら、正の例文（統合チャットの担当など）に近い"""

    def __init__(self, vectors: np.ndarray, labels: np.ndarray):
        self._mean = vectors.mean(axis=0)
        self._bias = float(labels.mean())
        centered = vectors - self._mean
        kernel = centered @ centered.T + RIDGE * np.eye(len(vectors))
        self._weights = centered.T @ np.linalg.solve(kernel, labels - self._bias)

    def score(self, vector: Sequence[float]) -> float:
        return float((np.asarray(vector) - self._mean) @ self._weights + self._bias)


def _examples_id(examples: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(examples).encode("utf-8")).hexdigest()[:16]


def _load(path: Path, embedding_id: str, examples: Sequence[str]) -> Optional[np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as data:
            same = str(data["embedding_id"]) == embedding_id
            if same and str(data["examples_id"]) == _examples_id(examples):
                return data["vectors"]
    except (OSError, ValueError, KeyError):
        pass
    return None


def _save(path: Path, embedding_id: str, examples: Sequence[str], vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    working = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    examples_id = _examples_id(examples)
    np.savez(working, embedding_id=embedding_id, examples_id=examples_id, vectors=vectors)
    os.replace(working, path)


# 直近に埋め込んだ発言のベクトル（メモリの中だけ。ファイルに残さない）。1つの判定器
# （intent_judge.py）が、同じ発言をもう一度埋め込まずに使う
_recent: "OrderedDict[str, tuple[str, np.ndarray]]" = OrderedDict()
_recent_lock = threading.Lock()


def remember_vector(text: str, embedding_id: str, vector: Sequence[float]) -> None:
    with _recent_lock:
        _recent[text] = (embedding_id, np.asarray(vector))
        _recent.move_to_end(text)
        while len(_recent) > KEEP:
            _recent.popitem(last=False)


def recent_vector(text: str, embedding_id: str) -> Optional[np.ndarray]:
    with _recent_lock:
        found = _recent.get(text)
    return found[1] if found is not None and found[0] == embedding_id else None


# 検索サーバーが計算している途中の発言。会話が待つのは EMBED_TIMEOUT_SEC までだが、計算は捨てずに
# 続ける。前は1秒で要求ごと打ち切り、同じターンの後の判定が同じ発言をもう一度計算させていた
LATE_SEC = 10.0
_waiting: "dict[tuple[str, str], Future]" = {}


def _embed_turn(text: str, embedding_id: str, client) -> "Future":
    """発言の埋め込みを背景で求める。同じ発言を求めている途中なら、それを返す"""
    key = (embedding_id, text)
    with _recent_lock:
        if key in _waiting:
            return _waiting[key]
        future = _waiting[key] = Future()

    def run() -> None:
        vector = None
        try:
            made = client.embed([text], timeout=LATE_SEC)
            if made is not None and made.embedding_id == embedding_id:
                vector = np.asarray(made.vectors[0])
                remember_vector(text, embedding_id, vector)
        except Exception:
            pass  # 求められない時は、文字の並びだけで決める
        finally:
            with _recent_lock:
                _waiting.pop(key, None)
            future.set_result(vector)

    threading.Thread(target=run, daemon=True).start()
    return future


async def turn_vector(text: str, embedding_id: str, client) -> Optional[np.ndarray]:
    """発言の埋め込み。間に合わなければ None（計算は続き、後の判定が使える）"""
    vector = recent_vector(text, embedding_id)
    if vector is not None:
        return vector
    waiting = asyncio.wrap_future(_embed_turn(text, embedding_id, client))
    done, _ = await asyncio.wait({waiting}, timeout=EMBED_TIMEOUT_SEC)
    return waiting.result() if done else None


class WindowMeaning:
    """発言の点数を先に求めておき（prepare）、判定の側は待たずに読む（score）"""

    def __init__(
        self,
        cache_file: Optional[Path] = None,
        positive: Sequence[str] = OTHER_WINDOW,
        negative: Sequence[str] = THIS_WINDOW,
    ):
        self._cache_file = cache_file
        self._examples: List[str] = [*positive, *negative]
        self._labels = np.r_[np.ones(len(positive)), -np.ones(len(negative))]
        self._lock = threading.Lock()
        self._judge: Optional[MeaningJudge] = None
        self._embedding_id = ""
        self._building: Optional[threading.Thread] = None
        self._scores: "OrderedDict[str, float]" = OrderedDict()

    def score(self, text: str) -> Optional[float]:
        with self._lock:
            return self._scores.get(text)

    def build(self, client) -> None:
        """例文の埋め込みを読むか作る（同期。背景で呼ぶ）。できなければ何も変えない"""
        path = self._cache_file or CACHE_FILE
        embedding_id = client.embedding_id()
        if not embedding_id:
            return
        vectors = _load(path, embedding_id, self._examples)
        if vectors is None:
            made = client.embed(self._examples, timeout=120.0)
            if made is None or made.embedding_id != embedding_id:
                return
            vectors = np.asarray(made.vectors, dtype=np.float32)
            try:
                _save(path, embedding_id, self._examples, vectors)
            except OSError:
                pass  # 残せなくても、今回は使える
        if vectors.ndim != 2 or len(vectors) != len(self._labels):
            return
        judge = MeaningJudge(vectors, self._labels)
        with self._lock:
            self._judge, self._embedding_id = judge, embedding_id
            self._scores.clear()

    def _build_in_background(self, client) -> None:
        with self._lock:
            if self._building is not None and self._building.is_alive():
                return
            self._building = threading.Thread(
                target=self.build_quietly, args=(client,), daemon=True
            )
            self._building.start()

    def build_quietly(self, client) -> None:
        try:
            self.build(client)
        except Exception:
            pass  # 作れない間は、文字の並びだけで決める

    async def prepare(self, text: str, client) -> None:
        """発言の点数を求めておく。検索サーバーがすぐ使えない時は、待たずに何もしない"""
        text = text.strip()
        embedding_id = client.embedding_id() if hasattr(client, "embedding_id") else ""
        if not embedding_id or self.score(text) is not None:
            return
        with self._lock:
            judge = self._judge if self._embedding_id == embedding_id else None
        if judge is None:
            self._build_in_background(client)
            return
        vector = await turn_vector(text, embedding_id, client)
        if vector is None:
            return
        with self._lock:
            self._scores[text] = judge.score(vector)
            while len(self._scores) > KEEP:
                self._scores.popitem(last=False)


shared_meaning = WindowMeaning()
