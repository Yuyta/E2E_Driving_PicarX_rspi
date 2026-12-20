"""発言の担当（種類）を、1つの判定器で決める（docs/CHAT_IMPROVEMENT_RESEARCH.md の 3.1、段1・段2）。

段1: 各ターンで種類の名前と自信の差（1番と2番の点数の差）を応答時間の記録に残す。
発言の文は残さない。
段2: 判定器が自信を持った時だけ、規則の代わりに3つの判断（統合チャットへの案内、この車の質問、
今の状態の質問）に使う。自信は、例文の交差検証で、その種類を選んだ時の誤りが MAX_ERROR 以下に
なる点数の差で決める。走行と停止は任せない（4章の固定する規則）。自信がない時は今までどおり規則

- 文字の1〜3つ組の重なりの判定（いつでも使える）に、例文の埋め込みの線形の判定（NeuraCPU の
  検索サーバーが動いている時だけ）を足す。自信を使うのは、埋め込みも使えた時だけ
- 例文は intent_examples.py。外した言い方は、正しい種類の例文を足して直す。ここは変えない
"""

import json
import math
import os
import random
import threading
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.agents.intent_examples import LABELS, labeled
from src.agents.window_guide import _grams
from src.agents.window_meaning import (
    DATA_DIR,
    RIDGE,
    _examples_id,
    _load,
    _save,
    recent_vector,
)

CACHE_FILE = DATA_DIR / "intent_examples.npz"
# 文字の判定の正則化と、埋め込みの点数に掛ける重み。例文の交差検証（5つに分ける）で選んだ
# （src/neuracpu/eval_intent.py、2026-12-19）。文字だけ 67%、埋め込みも使うと 74%
CHAR_RIDGE = 0.3
MEANING_WEIGHT = 1.0
# 段2で判定器に任せる時の、誤りの上限（交差検証で、その種類を選んだ時に外れる割合）
MAX_ERROR = 0.05
FOLDS = 5
# 自信があっても任せない種類。走行の語があると、頼みでなくても走行と停止を選んだ
# （走行の語の封をした組で 16/25。docs/CHAT_IMPROVEMENT_RESEARCH.md の 5.3）
NEVER = ("drive", "stop")
# 0 にすると段2を止め、記録だけに戻す（評価で前後を比べる時と、困った時に戻すため）
DECIDES_ENV = "PICARX_INTENT_DECIDES"
ABOUT_ME = ("self_spec", "this_screen")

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

    def similarity(self, text: str) -> np.ndarray:
        """例文ごとの近さ（0〜1）"""
        return self._similarity(_grams(text))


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


# ------------------------------------------------------------------ 自信のしきい値


def folds(rows: Sequence[tuple[str, str]], seed: int = 0) -> List[List[int]]:
    """種類ごとに順に配って、どの組にも各種類が入るようにする"""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    groups: List[List[int]] = [[] for _ in range(FOLDS)]
    by_label: Dict[str, List[int]] = {}
    for index in order:
        by_label.setdefault(rows[index][1], []).append(index)
    turn = 0
    for indexes in by_label.values():
        for index in indexes:
            groups[turn % FOLDS].append(index)
            turn += 1
    return groups


def out_of_fold(rows, vectors: Optional[np.ndarray], ridge: float, weight: float):
    """交差検証で、学習に使わなかった例文ごとの（正しい種類, 判定した種類, 点数の差）"""
    found = []
    for held in folds(rows):
        held_set = set(held)
        keep = [i for i in range(len(rows)) if i not in held_set]
        char = CharIntent([rows[i] for i in keep], ridge)
        meaning = None
        if vectors is not None and weight:
            meaning = MeaningIntent(vectors[keep], [rows[i][1] for i in keep])
        for index in held:
            text, label = rows[index]
            scores = meaning.scores(vectors[index]) if meaning is not None else None
            intent = decide(char.scores(text), scores, weight)
            found.append((label, intent.label, intent.margin))
    return found


def thresholds(found, max_error: float = MAX_ERROR) -> Dict[str, Optional[float]]:
    """種類ごとに、その種類を選んだ時の誤りが max_error 以下になる、最も小さい点数の差。

    誤りの割合は (誤り + 1) / (数 + 1) で見積もる（数が少ないほど厳しくなる）。届かない種類は None
    """
    chosen: Dict[str, Optional[float]] = {}
    for name in NAMES:
        picks = sorted((margin, got == label) for label, got, margin in found if got == name)
        chosen[name] = None
        for start in range(len(picks)):
            above = picks[start:]
            wrong = sum(not right for _, right in above)
            if (wrong + 1) / (len(above) + 1) <= max_error:
                chosen[name] = picks[start][0]
                break
    return chosen


def _limits_key(embedding_id: str, rows: Sequence[tuple[str, str]]) -> dict:
    examples_id = _examples_id([f"{label}\t{text}" for text, label in rows])
    return {
        "embedding_id": embedding_id,
        "examples_id": examples_id,
        "char_ridge": CHAR_RIDGE,
        "meaning_weight": MEANING_WEIGHT,
        "max_error": MAX_ERROR,
    }


def _load_limits(path, key: dict) -> Optional[Dict[str, Optional[float]]]:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or saved.get("key") != key:
        return None
    limits = saved.get("limits")
    return limits if isinstance(limits, dict) and set(limits) == set(NAMES) else None


def _save_limits(path, key: dict, limits: Dict[str, Optional[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    working = path.with_name(f"{path.stem}.tmp.json")
    working.write_text(json.dumps({"key": key, "limits": limits}), encoding="utf-8")
    working.replace(path)


# ------------------------------------------------------------------ 判定器


class IntentJudge:
    """種類の判定。例文の埋め込みは背景で作り、発言の埋め込みは担当の判定の物を借りる"""

    def __init__(self, cache_file=CACHE_FILE):
        rows = labeled()
        self._rows = rows
        self._cache_file = cache_file
        # 自信のしきい値は、例文の埋め込みと同じ所に置く（intent_examples_limits.json）
        cache = Path(cache_file)
        self._limits_file = cache.with_name(f"{cache.stem}_limits.json")
        self._limits: Dict[str, Optional[float]] = {}
        self._examples = [text for text, _ in rows]
        self._labels = [label for _, label in rows]
        self._lock = threading.Lock()
        self._meaning: Optional[MeaningIntent] = None
        self._unit: Optional[np.ndarray] = None  # 例文の埋め込み（長さ1）。近い例文を選ぶ（段4）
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
        limits = self._find_limits(embedding_id, vectors)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        unit = vectors / np.where(norms == 0, 1, norms)
        with self._lock:
            self._meaning, self._embedding_id = meaning, embedding_id
            self._limits, self._unit = limits, unit

    def _find_limits(self, embedding_id: str, vectors: np.ndarray) -> Dict[str, Optional[float]]:
        """自信のしきい値を読むか、交差検証で求める（例文か埋め込みが変わった時だけ。数秒）"""
        key = _limits_key(embedding_id, self._rows)
        limits = _load_limits(self._limits_file, key)
        if limits is None:
            found = out_of_fold(self._rows, vectors, CHAR_RIDGE, MEANING_WEIGHT)
            limits = thresholds(found)
            try:
                _save_limits(self._limits_file, key, limits)
            except OSError:
                pass
        return limits

    def sure(self, intent: Optional[Intent]) -> Optional[str]:
        """判定器に任せてよい種類。自信がない時、埋め込みを使えなかった時、走行と停止は None"""
        if os.environ.get(DECIDES_ENV, "1") == "0":
            return None
        if intent is None or not intent.with_meaning or intent.label in NEVER:
            return None
        with self._lock:
            limit = self._limits.get(intent.label)
        return intent.label if limit is not None and intent.margin >= limit else None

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

    def nearest(self, text: str, client=None, count: int = 5) -> List[tuple[str, str]]:
        """意味の近い例文（文, 種類）を近い順に。段4で、指示に入れる例を選ぶ。

        発言の埋め込みは、担当の判定がこのターンに求めた物を使う（呼び出しを足さない）。
        埋め込みがない時は、文字の1〜3つ組の重なりで選ぶ
        """
        text = text.strip()
        embedding_id = ""
        if client is not None and hasattr(client, "embedding_id"):
            embedding_id = client.embedding_id()
        with self._lock:
            unit = self._unit if embedding_id and self._embedding_id == embedding_id else None
        vector = recent_vector(text, embedding_id) if unit is not None else None
        if vector is not None:
            near = unit @ (np.asarray(vector) / (np.linalg.norm(vector) or 1))
        else:
            near = char_intent().similarity(text)
        order = np.argsort(near)[::-1][:count]
        return [self._rows[int(row)] for row in order if near[int(row)] > 0]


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


# ------------------------------------------------------------------ 段2: ターンの判断

# このターンで判定器に任せる種類（自信がある時だけ）。ターンごとに decide_turn が決め直す。
# 会話の画面はターンを並行して進めるので、Agent のインスタンスではなくターンの文脈に置く
_turn_sure: ContextVar[Optional[str]] = ContextVar("intent_sure", default=None)


def decide_turn(text: str, client) -> Optional[Intent]:
    """種類を決めて、自信がある時はこのターンの判断に使えるようにする。記録用の種類を返す"""
    intent = observe(text, client)
    try:
        _turn_sure.set(shared_intent.sure(intent))
    except Exception:
        _turn_sure.set(None)
    return intent


def decide_turn_on_pc(text: str) -> Optional[Intent]:
    """NeuraCPU 以外の AI の時。PC の中の検索サーバーが動いている時だけ埋め込みを使う"""
    from src.neuracpu.client import shared_client

    try:
        client = shared_client()
    except Exception:
        client = None
    return decide_turn(text, client)


def turn_sure() -> Optional[str]:
    return _turn_sure.get()


def guide_for_turn(text: str) -> Optional[str]:
    """統合チャットへの案内。判定器が自信を持てばその種類で、なければ規則（window_guide.guide）で。

    判定器が「統合チャットの担当」と決めても、走行の頼み（LLM を呼ばない即答）は案内しない
    """
    from src.agents.utterance_rules import asks_turn_side, fast_motion
    from src.agents.window_guide import GUIDE, guide

    sure = turn_sure()
    if sure is None:
        return guide(text)
    if sure != "operator" or fast_motion(text) is not None or asks_turn_side(text):
        return None
    return GUIDE


def state_allowed() -> bool:
    """今の状態の規則（body_context.state_topics）で答えてよいか。判定器が別の種類と決めたら答えない"""
    sure = turn_sure()
    return sure is None or sure == "state"


async def about_me_for_turn(text: str, client) -> bool:
    """この車の作りや画面の質問か。判定器が自信を持てばその種類で、なければ規則で"""
    from src.agents.self_question import asks_about_me

    sure = turn_sure()
    if sure is None:
        return await asks_about_me(text, client)
    return sure in ABOUT_ME
