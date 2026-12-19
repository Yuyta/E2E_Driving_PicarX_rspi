"""発言の担当（種類）を、1つの判定器で決める（docs/CHAT_IMPROVEMENT_RESEARCH.md の 3.1）。

今は記録だけに使う段1。返事は今までどおり規則（window_guide、self_question、body_context など）
が決め、ここで決めた種類の名前と自信の差（1番と2番の点数の差）を応答時間の記録に残す。
発言の文は残さない。

- 文字の1〜3つ組の単純ベイズ（いつでも使える）に、例文の埋め込みの線形の判定（NeuraCPU の
  検索サーバーが動いている時だけ）を足す
- 例文は intent_examples.py。外した言い方は、正しい種類の例文を足して直す。ここは変えない
"""

import math
import threading
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.agents.intent_examples import LABELS, labeled
from src.agents.window_guide import _grams
from src.agents.window_meaning import DATA_DIR, RIDGE, _load, _save, recent_vector

CACHE_FILE = DATA_DIR / "intent_examples.npz"
# 文字の判定の正則化と、埋め込みの点数に掛ける重み。例文の交差検証（5つに分ける）で選んだ
# （src/neuracpu/eval_intent.py、2026-12-19）。文字だけ 67%、埋め込みも使うと 74%
CHAR_RIDGE = 0.3
MEANING_WEIGHT = 1.0

NAMES = tuple(LABELS)


@dataclass(frozen=True)
class Intent:
    label: str
    margin: float  # 1番と2番の点数の差。小さいほど迷っている
    second: str
    with_meaning: bool


def _fit(kernel: np.ndarray, labels: Sequence[str], ridge: float) -> np.ndarray:
    """種類ごとの列に、その種類なら +1、違えば -1 を当てる線形回帰（カーネルの形）の係数。

    例文の数は種類で40倍ほど違う（統合チャット 338、停止 6）。そのままでは少ない種類がほとんど
    選ばれなかったので、どの種類も例文の重みの合計が同じになるようにする
    """
    targets = -np.ones((len(labels), len(NAMES)))
    for row, label in enumerate(labels):
        targets[row, NAMES.index(label)] = 1.0
    sizes = Counter(labels)
    weights = np.array([len(labels) / (len(sizes) * sizes[label]) for label in labels])
    return np.linalg.solve(kernel + ridge * np.diag(1.0 / weights), targets)


class CharIntent:
    """文字の1〜3つ組の重なりで、どの種類の例文に近いかを見る（カーネルの線形回帰）。

    2つの文の近さは、共通の組の数を両方の組の数の幾何平均で割った値。単純ベイズは例文の少ない
    種類（場所の7文）に寄った（2026-12-19、この判定を作った時の交差検証）
    """

    def __init__(self, rows: Sequence[tuple[str, str]], ridge: float = CHAR_RIDGE):
        self._grams = [_grams(text) for text, _ in rows]
        self._index: Dict[str, List[int]] = {}
        for row, grams in enumerate(self._grams):
            for gram in grams:
                self._index.setdefault(gram, []).append(row)
        kernel = np.stack([self._similarity(grams) for grams in self._grams])
        self._alpha = _fit(kernel, [label for _, label in rows], ridge)

    def _similarity(self, grams: set) -> np.ndarray:
        shared = Counter(row for gram in grams for row in self._index.get(gram, ()))
        values = np.zeros(len(self._grams))
        for row, count in shared.items():
            values[row] = count / math.sqrt(len(grams) * len(self._grams[row]))
        return values

    def scores(self, text: str) -> np.ndarray:
        return self._similarity(_grams(text)) @ self._alpha


class MeaningIntent:
    """例文の埋め込みから作る、種類ごとの線形の判定"""

    def __init__(self, vectors: np.ndarray, labels: Sequence[str]):
        self._mean = vectors.mean(axis=0)
        centered = vectors - self._mean
        self._weights = centered.T @ _fit(centered @ centered.T, labels, RIDGE)

    def scores(self, vector: Sequence[float]) -> np.ndarray:
        return (np.asarray(vector) - self._mean) @ self._weights


def decide(
    char: np.ndarray, meaning: Optional[np.ndarray], weight: float = MEANING_WEIGHT
) -> Intent:
    total = char if meaning is None else char + weight * meaning
    order = np.argsort(total)[::-1]
    first, second = int(order[0]), int(order[1])
    return Intent(
        label=NAMES[first],
        margin=round(float(total[first] - total[second]), 3),
        second=NAMES[second],
        with_meaning=meaning is not None,
    )


@lru_cache(maxsize=1)
def char_intent() -> CharIntent:
    return CharIntent(labeled())


class IntentJudge:
    """種類の判定。例文の埋め込みは背景で作り、発言の埋め込みは担当の判定の物を借りる"""

    def __init__(self, cache_file=CACHE_FILE):
        rows = labeled()
        self._cache_file = cache_file
        self._examples = [text for text, _ in rows]
        self._labels = [label for _, label in rows]
        self._lock = threading.Lock()
        self._meaning: Optional[MeaningIntent] = None
        self._embedding_id = ""
        self._building: Optional[threading.Thread] = None

    def build(self, client) -> None:
        """例文の埋め込みを読むか作る（同期。背景で呼ぶ）。できなければ何も変えない"""
        embedding_id = client.embedding_id()
        if not embedding_id:
            return
        vectors = _load(self._cache_file, embedding_id, self._examples)
        if vectors is None:
            made = client.embed(self._examples, timeout=180.0)
            if made is None or made.embedding_id != embedding_id:
                return
            vectors = np.asarray(made.vectors, dtype=np.float32)
            try:
                _save(self._cache_file, embedding_id, self._examples, vectors)
            except OSError:
                pass
        if vectors.ndim != 2 or len(vectors) != len(self._labels):
            return
        meaning = MeaningIntent(vectors, self._labels)
        with self._lock:
            self._meaning, self._embedding_id = meaning, embedding_id

    def _build_quietly(self, client) -> None:
        try:
            self.build(client)
        except Exception:
            pass  # 作れない間は、文字の並びだけで決める

    def _build_in_background(self, client) -> None:
        with self._lock:
            if self._building is not None and self._building.is_alive():
                return
            self._building = threading.Thread(
                target=self._build_quietly, args=(client,), daemon=True
            )
            self._building.start()

    def judge(self, text: str, client=None) -> Intent:
        """種類を決める。待ちも、検索サーバーの呼び出しも足さない（会話の速さと順番を変えない）。

        発言の埋め込みは、担当の判定（window_meaning.py）がこのターンに求めた物があれば使う。
        なければ文字の並びだけで決める。例文の埋め込みがまだなら、背景で作り始める
        """
        text = text.strip()
        embedding_id = ""
        if client is not None and hasattr(client, "embedding_id"):
            embedding_id = client.embedding_id()
        with self._lock:
            meaning = self._meaning if embedding_id and self._embedding_id == embedding_id else None
        if embedding_id and meaning is None:
            self._build_in_background(client)
        vector = recent_vector(text, embedding_id) if meaning is not None else None
        scores = meaning.scores(vector) if vector is not None else None
        return decide(char_intent().scores(text), scores)


shared_intent = IntentJudge()


_char_thread: Optional[threading.Thread] = None
_char_lock = threading.Lock()


def _char_ready() -> bool:
    """文字の判定ができているか。まだなら背景で作り始める（約0.8秒。会話のターンを待たせない）"""
    global _char_thread
    if char_intent.cache_info().currsize:
        return True
    with _char_lock:
        if _char_thread is None or not _char_thread.is_alive():
            _char_thread = threading.Thread(target=char_intent, daemon=True)
            _char_thread.start()
    return False


def observe(text: str, client) -> Optional[Intent]:
    """記録のためだけに種類を決める。判定ができる前の回と、失敗した時は何も返さない"""
    try:
        if not _char_ready():
            return None
        return shared_intent.judge(text, client)
    except Exception:
        return None


def observe_on_pc(text: str) -> Optional[Intent]:
    """NeuraCPU 以外の AI の時。PC の中の検索サーバーが動いている時だけ埋め込みを使う"""
    from src.neuracpu.client import shared_client

    try:
        client = shared_client()
    except Exception:
        client = None
    return observe(text, client)
