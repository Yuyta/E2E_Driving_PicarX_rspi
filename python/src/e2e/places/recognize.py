"""カメラ画像の特徴で、教えた場所のどこにいるかを当てる試作と、その正答率の測定（ROADMAP の M4）。

1問は1か所で見回した数枚の画像。場所ごとに一番似た画像の似ている度合いを求め、1位の場所を答える。
1位と2位の差（確かさ）がしきい値より小さい時は「分からない」と答える。

方法（どれも PC の CPU だけで動く）:
- color: 色の分布。照明で変わるので、比べるための基準
- vlad: SIFT の特徴点を、集めた画像から作った語彙でまとめた1本のベクトル（VLAD）
- match: vlad で候補を絞り、特徴点の位置関係まで合う数で比べる
- dino: 「何が写っているか」を表す DINOv2 の特徴（embed.py）の平均。立つ位置の違いに強いと見込む
- dino_vlad: DINOv2 の特徴を、vlad と同じようにまとめたもの。物の種類ごとの違いが残る
- mix: dino_vlad、vlad、color の似ている度合いの平均

dino、dino_vlad、mix は、手本の平均を引いてから比べる。床や壁のように、どの部屋にも写るものの
影響を減らすため。

測り方:
- 訪問を丸ごと外し、残りの訪問だけを手本にして当てる。同じ時に写した画像が手本に入ると、
  実際より高い正答率が出る
- 正答率は部屋ごとに求めて平均する（画像の多い部屋に引っ張られないように）。「分からない」は正答に
  数えず、間違いとは分けて示す。場所を間違えて動き出す方が、人に聞くより困るため
- 正解の部屋を手本から全部外した時に、別の部屋だと答えてしまう割合も測る（教えていない部屋の代わり）
- しきい値は、採点する訪問を除いた残りの結果から決める

使い方:
    uv run python -m src.e2e.places.recognize
    uv run python -m src.e2e.places.recognize --method match --json result.json
"""

import argparse
import functools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.e2e.places import embed
from src.e2e.places.graph import PlaceError, PlaceGraph, PlaceStore, default_path
from src.e2e.places.images import (
    Box,
    CollectError,
    Visit,
    default_images_dir,
    load_visits,
)
from src.e2e.places.people import check_visits, unchecked

DINO_METHODS = ("dino", "dino_vlad", "mix")
METHODS = ("color", "vlad", "match", *DINO_METHODS)
MAX_KEYPOINTS = 400
# 室内の画像は暗い壁や床が多く、SIFT の既定（0.04、補正なし）では特徴点がほとんど出ない。
# 走行の記録画像で、4フレーム後の画像と合う割合が 35% → 67% になり、別の日の画像とは合わなかった
CONTRAST_THRESHOLD = 0.01
CLAHE_CLIP = 3.0
# 人の範囲を、画像の大きさのこの割合だけ広げて外す
PEOPLE_MARGIN = 0.05
WORDS = 32
VOCABULARY_SAMPLES = 20000
# match で位置関係まで調べる画像の数（場所ごと）
SHORTLIST = 5
RATIO = 0.8
RANSAC_PX = 6.0
# この数より少ない一致は、偶然と区別できない
MIN_INLIERS = 8
# 一致の数を 0〜1 にする時の、0.5 になる数
HALF_INLIERS = 20
# 間違って答える割合がこれ以下になるように、しきい値を決める
MAX_WRONG = 0.05
TARGET_ACCURACY = 0.9


@dataclass(frozen=True)
class Features:
    points: np.ndarray  # (n, 2)
    descriptors: np.ndarray  # (n, 128)。長さ1
    color: np.ndarray  # 長さ1
    patches: Optional[np.ndarray] = None  # (n, 384)。長さ1。DINOv2 を使わない時は None


def visible_mask(shape: Tuple[int, int], people: Sequence[Box]) -> np.ndarray:
    """人の範囲を 0、それ以外を 255 にする。特徴点は周りの模様も見るので、少し広げて外す"""
    height, width = shape
    mask = np.full((height, width), 255, np.uint8)
    for x1, y1, x2, y2 in people:
        left, right = (x1 - PEOPLE_MARGIN) * width, (x2 + PEOPLE_MARGIN) * width
        top, bottom = (y1 - PEOPLE_MARGIN) * height, (y2 + PEOPLE_MARGIN) * height
        mask[max(0, int(top)) : math.ceil(bottom), max(0, int(left)) : math.ceil(right)] = 0
    return mask


def extract(jpeg: bytes, people: Sequence[Box] = (), dino: bool = False) -> Features:
    """`people` は写り込んだ人の範囲。そこの特徴点と色は使わない。

    `dino` は DINOv2 の特徴も求める（1枚約0.1秒かかるので、使う時だけ）"""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise CollectError("読めない画像があります")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(CLAHE_CLIP, (8, 8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=MAX_KEYPOINTS, contrastThreshold=CONTRAST_THRESHOLD)
    mask = visible_mask(gray.shape, people)
    keypoints, raw = sift.detectAndCompute(gray, mask)
    if raw is None:
        points, descriptors = np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    else:
        points = np.float32([k.pt for k in keypoints])
        # RootSIFT: 合計を1にして平方根をとると、内積でヒストグラムの近さを比べられる
        descriptors = np.sqrt(raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-9))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # 上（壁や家具）と下（床）を分けて数える
    bands = [
        cv2.calcHist([band], [0, 1], seen, [16, 4], [0, 180, 0, 256]).ravel()
        for band, seen in zip(np.array_split(hsv, 3), np.array_split(mask, 3))
    ]
    color = np.sqrt(np.concatenate(bands))
    patches = embed.embed(image, mask) if dino else None
    return Features(points, descriptors, _unit(color), patches)


def _unit(vector: np.ndarray) -> np.ndarray:
    """長さを1にする。0のベクトルはそのまま"""
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def build_vocabulary(descriptors: Sequence[np.ndarray]) -> np.ndarray:
    pool = np.concatenate(descriptors)
    if len(pool) > VOCABULARY_SAMPLES:
        pool = pool[np.random.default_rng(0).choice(len(pool), VOCABULARY_SAMPLES, replace=False)]
    if len(pool) < WORDS:
        raise CollectError("特徴点が少なすぎます。物や模様が写る向きの画像を足してください")
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    _, _, centers = cv2.kmeans(
        np.ascontiguousarray(pool, np.float32), WORDS, None, criteria, 1, cv2.KMEANS_PP_CENTERS
    )
    return centers


def vlad(d: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """特徴点がない画像は0のベクトル（どの画像とも似ていない）"""
    out = np.zeros_like(centers)
    if len(d):
        distance = (centers**2).sum(axis=1)[None] - 2 * d @ centers.T
        words = distance.argmin(axis=1)
        for word in np.unique(words):
            out[word] = _unit((d[words == word] - centers[word]).sum(axis=0))
    return _unit(out.ravel())


def count_inliers(a: Features, b: Features) -> int:
    """位置関係まで合う特徴点の数"""
    if len(a.points) < MIN_INLIERS or len(b.points) < MIN_INLIERS:
        return 0
    similarity = a.descriptors @ b.descriptors.T
    best = similarity.argmax(axis=1)
    rows = np.arange(len(best))
    first = similarity[rows, best]
    similarity[rows, best] = -1.0
    second = similarity.max(axis=1)
    # 長さ1どうしなので、距離の2乗は 2 - 2 × 内積
    good = (1 - first) < RATIO**2 * (1 - second)
    # 相手の1つの点に集まった一致は、模様のない所でよく起きるので1つと数える
    _, unique = np.unique(best[good], return_index=True)
    src, dst = a.points[good][unique], b.points[best[good]][unique]
    if len(src) < MIN_INLIERS:
        return 0
    cv2.setRNGSeed(0)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX)
    inliers = 0 if mask is None else int(mask.sum())
    return inliers if inliers >= MIN_INLIERS else 0


class Guess(NamedTuple):
    place: str  # 1位の場所
    confidence: float  # 1位と2位の差
    scores: Dict[str, float]


class PlaceRecognizer:
    """手本の画像（場所の ID → 特徴）から、見回した画像の場所を当てる"""

    def __init__(self, method: str):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.method = method
        self._references: Dict[str, List[Features]] = {}
        self._vectors: Dict[str, np.ndarray] = {}
        self._words: Optional[np.ndarray] = None  # SIFT の語彙
        self._patch_words: Optional[np.ndarray] = None  # DINOv2 の語彙
        self._common: Optional[List[np.ndarray]] = None  # 手本の平均

    def fit(self, references: Dict[str, List[Features]]) -> "PlaceRecognizer":
        self._references = {p: list(f) for p, f in references.items() if f}
        pool = [f for fs in self._references.values() for f in fs]
        if self.method in DINO_METHODS and any(f.patches is None for f in pool):
            raise CollectError(embed.how_to_get())
        if self.method in ("vlad", "match", "mix"):
            self._words = build_vocabulary([f.descriptors for f in pool])
        if self.method in ("dino_vlad", "mix"):
            self._patch_words = build_vocabulary([f.patches for f in pool])
        if self.method in DINO_METHODS:
            self._common = [np.mean(p, axis=0) for p in zip(*(self._parts(f) for f in pool))]
        self._vectors = {
            place: np.stack([self._vector(f) for f in features])
            for place, features in self._references.items()
        }
        return self

    def _parts(self, features: Features) -> List[np.ndarray]:
        if self.method == "color":
            return [features.color]
        if self.method in ("vlad", "match"):
            return [vlad(features.descriptors, self._words)]
        if self.method == "dino":
            patches = features.patches
            return [patches.mean(axis=0) if len(patches) else np.zeros(patches.shape[1])]
        parts = [vlad(features.patches, self._patch_words)]
        if self.method == "mix":
            parts += [vlad(features.descriptors, self._words), features.color]
        return parts

    def _vector(self, features: Features) -> np.ndarray:
        parts = self._parts(features)
        if self._common is not None:
            # 何も写っていない部分は0のままにして、どの画像とも似ていないことにする
            parts = [_unit(p - c) if p.any() else p for p, c in zip(parts, self._common)]
        return np.concatenate(parts) / math.sqrt(len(parts))

    def _score(self, query: Features, vector: np.ndarray, place: str) -> float:
        similarity = self._vectors[place] @ vector
        if self.method != "match":
            return float(similarity.max())
        nearest = np.argsort(-similarity)[:SHORTLIST]
        inliers = max(count_inliers(query, self._references[place][i]) for i in nearest)
        return inliers / (inliers + HALF_INLIERS)

    def recognize(self, query: Sequence[Features], exclude: Optional[str] = None) -> Guess:
        """`exclude` の場所は手本にないものとして当てる"""
        places = [p for p in self._references if p != exclude]
        if len(places) < 2:
            raise ValueError("at least two places are needed to compare")
        vectors = [self._vector(f) for f in query]
        scores = {
            p: float(np.mean([self._score(f, v, p) for f, v in zip(query, vectors)]))
            for p in places
        }
        ranked = sorted(scores, key=scores.get, reverse=True)
        return Guess(ranked[0], scores[ranked[0]] - scores[ranked[1]], scores)


# ---------------------------------------------------------------------- 正答率の測定


@dataclass
class Answer:
    """1問の結果。truth が None なら「分からない」が正しい"""

    visit: str
    spot: int
    truth: Optional[str]
    guess: str
    confidence: float
    threshold: float = 0.0

    @property
    def accepted(self) -> bool:
        return self.confidence >= self.threshold

    @property
    def result(self) -> str:
        if not self.accepted:
            return "unknown"
        return "correct" if self.guess == self.truth else "wrong"


def choose_threshold(answers: Sequence[Answer], max_wrong: float = MAX_WRONG) -> float:
    """間違って答える割合が `max_wrong` 以下になる、一番低いしきい値。なければ答えない（無限大）。

    手本にある場所の問いと、ない場所の問いは数が違うので、別々に確かめる"""
    groups = [
        [(a.confidence, a.guess != a.truth) for a in answers if (a.truth is None) == missing]
        for missing in (False, True)
    ]
    for threshold in [0.0, *sorted({a.confidence for a in answers})]:
        if all(
            sum(wrong and c >= threshold for c, wrong in group) <= max_wrong * len(group)
            for group in groups
        ):
            return threshold
    return math.inf


def evaluate(
    visits: Sequence[Visit],
    method: str,
    features: Callable[[Path], Features],
    recognizer: Callable[[str], PlaceRecognizer] = PlaceRecognizer,
) -> Tuple[List[Answer], float]:
    """訪問を1つずつ外して当てる。結果と、1問に手本との照合でかかった時間の中央値（秒）を返す"""
    answers: List[Answer] = []
    times: List[float] = []
    for held_out in visits:
        references: Dict[str, List[Features]] = defaultdict(list)
        for visit in visits:
            if visit.id != held_out.id and visit.place is not None:
                paths = [p for ps in visit.spots().values() for p in ps]
                references[visit.place] += [features(p) for p in paths]
        if len(references) < 2:
            continue
        model = recognizer(method).fit(references)
        for spot, paths in held_out.spots().items():
            query = [features(p) for p in paths]
            started = time.perf_counter()
            guess = model.recognize(query)
            times.append(time.perf_counter() - started)
            known = held_out.place in references
            answers.append(
                Answer(
                    held_out.id,
                    spot,
                    held_out.place if known else None,
                    guess.place,
                    guess.confidence,
                )
            )
            if known and len(references) >= 3:
                other = model.recognize(query, exclude=held_out.place)
                answers.append(Answer(held_out.id, spot, None, other.place, other.confidence))
    for visit_id in {a.visit for a in answers}:
        threshold = choose_threshold([a for a in answers if a.visit != visit_id])
        for answer in answers:
            if answer.visit == visit_id:
                answer.threshold = threshold
    return answers, float(np.median(times)) if times else 0.0


def summarize(answers: Sequence[Answer]) -> dict:
    known: Dict[str, Counter] = defaultdict(Counter)
    missing: Counter = Counter()
    for answer in answers:
        if answer.truth is None:
            missing[answer.result] += 1
        else:
            known[answer.truth][answer.result] += 1
    places = {
        place: {
            "questions": counts.total(),
            **{r: counts[r] / counts.total() for r in ("correct", "unknown", "wrong")},
        }
        for place, counts in sorted(known.items())
    }
    forced = defaultdict(list)
    for answer in answers:
        if answer.truth is not None:
            forced[answer.truth].append(answer.guess == answer.truth)

    def mean(values) -> Optional[float]:
        values = list(values)
        return float(np.mean(values)) if values else None

    return {
        "accuracy": mean(p["correct"] for p in places.values()),
        "unknown": mean(p["unknown"] for p in places.values()),
        "wrong": mean(p["wrong"] for p in places.values()),
        # しきい値を使わず、必ずどこかを答えた時の正答率（特徴そのものの比べ方）
        "forced_accuracy": mean(np.mean(v) for v in forced.values()),
        "questions": sum(p["questions"] for p in places.values()),
        "missing_place_wrong": missing["wrong"] / missing.total() if missing else None,
        "missing_place_questions": missing.total(),
        "places": places,
    }


def data_notes(visits: Sequence[Visit], names: Dict[str, str]) -> List[str]:
    """正答率をそのまま信じられない理由"""
    by_place: Dict[str, List[Visit]] = defaultdict(list)
    for visit in visits:
        if visit.place is not None:
            by_place[visit.place].append(visit)
    notes = []
    once = [names[p] for p, vs in by_place.items() if len(vs) < 2]
    if once:
        notes.append(f"訪問が1回だけなので、正答率を測れない場所: {'、'.join(once)}")
    same_day = [
        names[p]
        for p, vs in by_place.items()
        if len(vs) >= 2 and len({v.started_at[:10] for v in vs}) == 1
    ]
    if same_day:
        notes.append(f"同じ日の訪問だけなので、高めに出る場所: {'、'.join(same_day)}")
    if len(by_place) < 3:
        notes.append("教えた場所が3つ未満なので、教えていない部屋の試験ができません")
    return notes


def _percent(value: Optional[float]) -> str:
    return "  ―" if value is None else f"{value * 100:3.0f}%"


def format_report(results: Dict[str, dict], names: Dict[str, str], notes: List[str]) -> str:
    lines = ["方法      正答率 分からない 間違い 教えていない部屋で間違い 必ず答えた時 1問の照合"]
    for method, r in results.items():
        lines.append(
            f"{method:9} {_percent(r['accuracy'])}   {_percent(r['unknown'])}      "
            f"{_percent(r['wrong'])}   {_percent(r['missing_place_wrong'])}"
            f"                     {_percent(r['forced_accuracy'])}         "
            f"{r['seconds'] * 1000:.0f}ms"
        )
    best = max(results, key=lambda m: (results[m]["accuracy"] or 0.0, -(results[m]["wrong"] or 0)))
    lines.append(f"\n{best} の部屋ごとの結果（正答 / 分からない / 間違い）")
    for place, p in results[best]["places"].items():
        lines.append(
            f"  {names[place]}: {_percent(p['correct'])} / {_percent(p['unknown'])} / "
            f"{_percent(p['wrong'])}（{p['questions']}問）"
        )
    reached = (results[best]["accuracy"] or 0.0) >= TARGET_ACCURACY
    verdict = "届いています" if reached else "届いていません"
    lines.append(f"目標の {TARGET_ACCURACY * 100:.0f}% に{verdict}")
    lines += [f"注意: {note}" for note in notes]
    return "\n".join(lines)


def usable_visits(visits: Sequence[Visit], graph: PlaceGraph) -> List[Visit]:
    """場所グラフから消した場所の画像は使わない"""
    return [v for v in visits if v.place is None or v.place in graph.places]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Measure place recognition by visit (M4)")
    parser.add_argument("--file", default=str(default_path()), help="Place graph file (JSON)")
    parser.add_argument("--images", default=str(default_images_dir()), help="Picture folder")
    parser.add_argument("--method", choices=METHODS, help="Only this method (default: all)")
    parser.add_argument("--json", help="Also write the numbers to this file")
    args = parser.parse_args(argv)

    try:
        graph = PlaceStore(args.file).load()
        visits = usable_visits(load_visits(args.images), graph)
        names = {p.id: p.name for p in graph.places.values()}
        counts = Counter(v.place for v in visits if v.place is not None)
        if len(counts) < 2 or max(counts.values()) < 2:
            raise CollectError(
                "測るには、2つ以上の場所と、2回以上訪ねた場所が要ります"
                "（places.images の look か carry で集めます）"
            )
        notes = data_notes(visits, names)
        try:
            check_visits(visits)
        except CollectError as error:
            print(error, file=sys.stderr)
        if unchecked(visits):
            notes.append(f"人の写り込みを調べていない画像が{unchecked(visits)}枚あります")
        people = {v.folder / s.file: s.people or [] for v in visits for s in v.shots}
        methods = [args.method] if args.method else list(METHODS)
        if not embed.available():
            methods = [m for m in methods if m not in DINO_METHODS]
            notes.append(embed.how_to_get())
            if not methods:
                raise CollectError(embed.how_to_get())
        dino = any(m in DINO_METHODS for m in methods)
        features = functools.cache(lambda path: extract(path.read_bytes(), people[path], dino))
        results = {}
        for method in methods:
            answers, seconds = evaluate(visits, method, features)
            results[method] = {**summarize(answers), "seconds": seconds}
        print(format_report(results, names, notes))
        if args.json:
            # 部屋の名前は書かない（場所の ID だけ）
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump({"visits": len(visits), "methods": results}, f, indent=1)
                f.write("\n")
    except (PlaceError, CollectError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
