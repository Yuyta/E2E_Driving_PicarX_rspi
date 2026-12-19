"""地図を、人が見て判断できる絵にする。同じ場所を2通りに描く（ROADMAP の M4）

- 「環境マップ」: どこが通れて、どこに物があり、どこが未探索か。通った道と止まった所も重ねる
- 「信頼度マップ」: その形をどこまで信じてよいか。何回も測って一致した所、1〜2回しか測っていない所、
  「通れる」と「物がある」が食い違う所に分ける

測った回数は、違う場所か違う向きから測った時だけ数える（止まったまま同じ所を測り続けても1回）。
超音波は細い線ではなく幅のある音なので、正面から左右 10° ずつの扇形を測ったとみなす。

「信頼度マップ」で分かるのは、測定どうしが合っているかだけ。車の位置は指令からの推定なので、全体が
実際の部屋とずれていても、ここには出ない。
"""

import io
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .occupancy_grid import OccupancyGridMap

SHAPE, QUALITY = "shape", "quality"
LATTICE_M = 0.025  # 絵の1マス
BEAM_HALF_DEG = 10.0  # 超音波の広がり（片側）
RANGE_M = 1.0  # これより遠い物は描かない（OccupancyGridMap と同じ）
VIEW_STEP_M, VIEW_STEP_DEG = 0.05, 10.0  # これだけ動くか向きを変えたら、別の測定とみなす
ENOUGH_VIEWS = 3
MARGIN_M, MIN_SPAN_M = 0.3, 2.0
# 車の形（前後、左右。m）。絵のための、おおよその大きさ
CAR_SHAPE = ((-0.125, -0.075), (0.05, -0.075), (0.125, 0.0), (0.05, 0.075), (-0.125, 0.075))

UNKNOWN, UNKNOWN_LINE = (222, 225, 229), (206, 210, 216)
FREE, OBJECT, MAYBE = (255, 255, 255), (52, 60, 72), (168, 152, 136)
AUTO, HUMAN, TRACE = (37, 110, 220), (226, 120, 0), (90, 96, 106)
GOOD, WEAK, CONFLICT = (102, 194, 148), (250, 214, 110), (214, 51, 108)
INK, START, TROUBLE, CLIFF, STOP = (
    (30, 34, 40),
    (20, 140, 60),
    (208, 40, 40),
    (124, 58, 190),
    (95, 105, 120),
)

TITLES = {SHAPE: "環境マップ", QUALITY: "信頼度マップ"}
# 凡例の言葉。図の上の文字も、Control Center の文字も、ここから取る
LABELS = {
    "free": "走行可能",
    "object": "障害物",
    "maybe": "障害物（不確実）",
    "unknown": "未探索",
    "good": f"高（{ENOUGH_VIEWS}回以上一致）",
    "weak": f"低（{ENOUGH_VIEWS - 1}回以下）",
    "conflict": "矛盾",
    "auto": "自律走行",
    "human": "手動操縦",
    "path": "走行経路",
    "start": "開始",
    "end": "終了",
}
LEVELS = (("good", "高", GOOD), ("weak", "低", WEAK), ("conflict", "矛盾", CONFLICT))
LINES = {"auto": AUTO, "human": HUMAN, "path": TRACE}

# 記録の出来事のうち、地図に印を付けるもの: 印、色、説明
MARKS: Dict[str, Tuple[str, Tuple[int, int, int], str]] = {
    "no_motion": ("!", TROUBLE, "スタック"),
    "cliff": ("▼", CLIFF, "段差停止"),
    "obstacle": ("×", STOP, "障害物停止"),
}
FONTS = (
    "C:/Windows/Fonts/YuGothB.ttc",
    "C:/Windows/Fonts/meiryob.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
)


@dataclass
class Survey:
    """絵にする範囲と、マスごとの測った回数。行は上（y が大きい方）から並ぶ"""

    left: float  # 範囲の左端（m）
    top: float  # 範囲の上端（m）
    span: float  # 1辺（m）
    free: np.ndarray  # 「通れる」と測った回数
    hit: np.ndarray  # 「物がある」と測った回数
    counted: bool  # 古い地図は回数が残っていないので、信頼度は出せない

    @property
    def seen(self) -> np.ndarray:
        return (self.free + self.hit) > 0

    @property
    def objects(self) -> np.ndarray:
        return (self.hit > 0) & (self.hit >= self.free)

    @property
    def maybe(self) -> np.ndarray:
        """物があると測ったのに、通れると測った回数の方が多い所。消さずに残す"""
        return (self.hit > 0) & ~self.objects & (self.hit * 6 >= self.free + self.hit)

    @property
    def conflict(self) -> np.ndarray:
        less = np.minimum(self.free, self.hit)
        return (less >= 2) & (less * 4 >= self.free + self.hit)

    @property
    def good(self) -> np.ndarray:
        return (self.free + self.hit >= ENOUGH_VIEWS) & ~self.conflict

    def shares(self) -> Optional[Dict[str, float]]:
        """測った所のうち、よくとれた所、測定が少ない所、食い違う所の割合と、測った広さ"""
        seen = int(self.seen.sum())
        if not self.counted or not seen:
            return None
        good, conflict = int(self.good.sum()) / seen, int(self.conflict.sum()) / seen
        return {
            "seen_m2": round(seen * (self.span / len(self.free)) ** 2, 2),
            "good": round(good, 3),
            "weak": round(1 - good - conflict, 3),
            "conflict": round(conflict, 3),
        }


def _views(track: np.ndarray) -> List[Tuple[float, float, float, float]]:
    """続けて同じ所から測ったものを1回にまとめる。(x, y, 向き, 距離 m)"""
    views: List[Tuple[float, float, float, float]] = []
    last, group = None, []

    def close() -> None:
        if group:
            middle = group[len(group) // 2]
            distance = float(np.median([row[4] for row in group])) / 100.0
            views.append((middle[1], middle[2], middle[3], distance))

    for row in track:
        if not math.isfinite(row[4]) or row[4] <= 0:
            continue
        key = (
            round(row[1] / VIEW_STEP_M),
            round(row[2] / VIEW_STEP_M),
            round(math.degrees(row[3]) / VIEW_STEP_DEG),
        )
        if key != last:
            close()
            last, group = key, []
        group.append(row)
    close()
    return views


def _path_m(grid_map: OccupancyGridMap) -> np.ndarray:
    if grid_map.track is not None and len(grid_map.track):
        return grid_map.track[:, 1:3]
    return np.array([grid_map.grid_to_world(x, y) for x, y in grid_map.path], dtype=float)


def survey(grid_map: OccupancyGridMap) -> Survey:
    counted = grid_map.track is not None and len(grid_map.track) > 0
    views = _views(grid_map.track) if counted else []
    points = [_path_m(grid_map)]
    if counted:
        for x, y, theta, distance in views:
            reach = min(distance, RANGE_M)
            points.append([[x + reach * math.cos(theta), y + reach * math.sin(theta)]])
    else:
        rows, cols = np.nonzero(np.abs(grid_map.grid - 0.5) > 0.05)
        if len(rows):
            points.append(
                [
                    grid_map.grid_to_world(c, r)
                    for c in (cols.min(), cols.max())
                    for r in (rows.min(), rows.max())
                ]
            )
    edge = np.concatenate([np.asarray(p, dtype=float).reshape(-1, 2) for p in points])
    low, high = edge.min(axis=0), edge.max(axis=0)
    center = (low + high) / 2
    size = max(1, math.ceil(max(MIN_SPAN_M, *(high - low + 2 * MARGIN_M)) / LATTICE_M))
    span = size * LATTICE_M
    left, top = center[0] - span / 2, center[1] + span / 2

    along = (np.arange(size) + 0.5) * LATTICE_M
    xs, ys = np.meshgrid(left + along, top - along)
    free, hit = np.zeros((size, size), np.int32), np.zeros((size, size), np.int32)
    if counted:
        for x, y, theta, distance in views:
            away = np.hypot(xs - x, ys - y)
            turn = np.abs((np.arctan2(ys - y, xs - x) - theta + np.pi) % (2 * np.pi) - np.pi)
            beam = turn <= math.radians(BEAM_HALF_DEG)
            free[beam & (away < min(distance - LATTICE_M, RANGE_M))] += 1
            if distance < RANGE_M:
                hit[beam & (np.abs(away - distance) <= LATTICE_M)] += 1
    else:
        cols = np.rint(grid_map.origin_x + xs / grid_map.cell_size).astype(int)
        rows = np.rint(grid_map.origin_y - ys / grid_map.cell_size).astype(int)
        inside = (cols >= 0) & (cols < grid_map.width) & (rows >= 0) & (rows < grid_map.height)
        value = np.full(xs.shape, 0.5)
        value[inside] = grid_map.grid[rows[inside], cols[inside]]
        free, hit = (value < 0.45).astype(np.int32), (value > 0.55).astype(np.int32)
    return Survey(left, top, span, free, hit, counted)


def marks(grid_map: OccupancyGridMap) -> List[Dict]:
    """印を付ける出来事。近くで続いた同じ出来事は1つにまとめて回数を数える"""
    if grid_map.track is None or not len(grid_map.track):
        return []
    found: List[Dict] = []
    for event in grid_map.events:
        if event["kind"] not in MARKS:
            continue
        if event["t"] > grid_map.track[-1, 0] + 1.0:
            continue  # 記録が終わった後のもの
        row = grid_map.track[int(np.argmin(np.abs(grid_map.track[:, 0] - event["t"])))]
        x, y = float(row[1]), float(row[2])
        near = [
            m
            for m in found
            if m["kind"] == event["kind"] and math.hypot(m["x"] - x, m["y"] - y) < 0.15
        ]
        if near:
            near[0]["count"] += 1
        else:
            found.append({"kind": event["kind"], "t": event["t"], "x": x, "y": y, "count": 1})
    return found


# ---------------------------------------------------------------------------- 描く


def _font(size: int):
    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)  # 日本語は出ないが、絵は描ける


FILLS = {
    "free": FREE,
    "object": OBJECT,
    "maybe": MAYBE,
    "unknown": UNKNOWN,
    "good": GOOD,
    "weak": WEAK,
    "conflict": CONFLICT,
}
# 塗りの斜線: (斜めの向き, 間隔, 線の太さ, 線の色)
HATCHES = {"unknown": (1, 18, 2, UNKNOWN_LINE), "conflict": (-1, 12, 3, (255, 255, 255))}


@lru_cache(maxsize=8)
def _hatch(key: str, height: int, width: int) -> np.ndarray:
    """斜線の入る画素（大きさごとに一度だけ作る。読み取り専用）"""
    sign, period, thick, _ = HATCHES[key]
    lines = (np.arange(height)[:, None] + sign * np.arange(width)[None, :]) % period < thick
    lines.flags.writeable = False
    return lines


def _fill(key: str, height: int, width: int) -> np.ndarray:
    """塗りの見た目。地図と凡例の両方で使う。色だけに頼らないよう、未探索と矛盾には斜線を入れる"""
    image = np.empty((height, width, 3), np.uint8)
    image[:] = FILLS[key]
    if key in HATCHES:
        image[_hatch(key, height, width)] = HATCHES[key][3]
    return image


def _colors(view: Survey, mode: str, size: int) -> np.ndarray:
    """マスごとに塗りの種類を決めてから大きくし、色は最後に一度だけ塗る（大きな絵を何枚も作らない）"""
    if mode == SHAPE:
        layers = (("free", view.seen), ("maybe", view.maybe), ("object", view.objects))
    else:
        layers = (("weak", view.seen), ("good", view.good), ("conflict", view.conflict))
    keys = ["unknown", *(key for key, _ in layers)]
    kinds = np.zeros(view.free.shape, np.uint8)  # 0 は未探索。後の層ほど上に塗る
    for number, (_, mask) in enumerate(layers, start=1):
        kinds[mask] = number
    index = (np.arange(size) * len(view.free) / size).astype(int)
    kinds = kinds[np.ix_(index, index)]
    palette = np.array([FILLS[key] for key in keys] + [HATCHES[k][3] for k in HATCHES], np.uint8)
    for line, key in enumerate(HATCHES, start=len(keys)):
        if key in keys:
            kinds[(kinds == keys.index(key)) & _hatch(key, size, size)] = line
    return palette[kinds]


def draw(grid_map: OccupancyGridMap, view: Survey, mode: str = SHAPE, size: int = 680):
    """地図の部分だけの絵（size 四方）"""
    k = 2  # 2倍で描いて縮め、線をなめらかにする
    full = size * k
    scale = full / view.span
    image = Image.fromarray(_colors(view, mode, full))
    pen = ImageDraw.Draw(image)

    def at(x: float, y: float) -> Tuple[float, float]:
        return (x - view.left) * scale, (view.top - y) * scale

    # 1 m ごとの線（出発した所が基準）
    for i in range(math.ceil(view.left), math.floor(view.left + view.span) + 1):
        pen.line([at(i, view.top), at(i, view.top - view.span)], fill=(188, 194, 202), width=k)
    for i in range(math.ceil(view.top - view.span), math.floor(view.top) + 1):
        pen.line([at(view.left, i), at(view.left + view.span, i)], fill=(188, 194, 202), width=k)

    path = _path_m(grid_map)
    spots = [at(x, y) for x, y in path]
    if mode == SHAPE and view.counted:
        human = grid_map.track[:, 5] > 0
        # 自律か人かが変わる所で区切った線。白い縁取りで、物の上でも見える
        cuts = [0, *(np.flatnonzero(np.diff(human[:-1])) + 1), len(spots) - 1]
        for color, width in (((255, 255, 255), 9), (None, 5)):
            for start, end in zip(cuts, cuts[1:]):
                fill = color or (HUMAN if human[start] else AUTO)
                _line(pen, spots[start : end + 1], fill, width * k)
        _arrows(pen, grid_map, at, k)
    else:
        _line(pen, spots, TRACE, 2 * k)

    _car(pen, grid_map, at)
    for mark in marks(grid_map):
        if mode == QUALITY and mark["kind"] != "no_motion":
            continue
        _pin(pen, at(mark["x"], mark["y"]), mark, k)
    _start(pen, at(*path[0]), k)
    _ruler(pen, full, scale, k)
    return image.resize((size, size), Image.LANCZOS)


def _line(pen, spots, fill, width: int) -> None:
    """止まっていた間の同じ点と、1画素に満たない動きを省いた、なめらかな線"""
    kept = [spots[0]]
    for spot in spots[1:]:
        if math.dist(spot, kept[-1]) >= 3:
            kept.append(spot)
    if len(kept) > 1:
        pen.line(kept, fill=fill, width=width, joint="curve")


def _arrows(pen, grid_map: OccupancyGridMap, at, k: int) -> None:
    """前へ進んだ向きを、0.7 m ごとに矢じりで示す（後退には付けない）"""
    if grid_map.track is None:
        return
    since = 0.35
    for before, row in zip(grid_map.track, grid_map.track[1:]):
        dx, dy = row[1] - before[1], row[2] - before[2]
        step = math.hypot(dx, dy)
        since += step
        if since < 0.7 or dx * math.cos(row[3]) + dy * math.sin(row[3]) <= 0:
            continue
        since = 0.0
        x, y = at(row[1], row[2])
        _tip(pen, x, y, dx / step, -dy / step, HUMAN if before[5] else AUTO, k)


def _tip(pen, x: float, y: float, ux: float, uy: float, color, k: int) -> None:
    """矢じり。白い縁を下に敷いて、重なった線と見分けられるようにする"""
    for fill, front, back, side in (((255, 255, 255), 11, 8, 10), (color, 9, 7, 8)):
        corners = ((front, 0), (-back, side), (-back, -side))
        pen.polygon(
            [(x + (a * ux - b * uy) * k, y + (a * uy + b * ux) * k) for a, b in corners], fill=fill
        )


def _pin(pen, spot, mark: Dict, k: int) -> None:
    """出来事の印。同じ所で続いた時は回数も書く"""
    text, color, _ = MARKS[mark["kind"]]
    x, y = spot
    r = 10 * k
    pen.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(255, 255, 255), width=2 * k)
    if text == "×":  # 文字だと細くて見えにくい
        a = 4 * k
        for side in (1, -1):
            ends = [(x - a, y - a * side), (x + a, y + a * side)]
            pen.line(ends, fill=(255, 255, 255), width=2 * k)
    else:
        pen.text((x, y), text, fill=(255, 255, 255), font=_font(13 * k), anchor="mm")
    if mark["count"] > 1:
        _label(pen, (x + r + 2 * k, y - r), f"{mark['count']}回", color, k)


def _label(pen, spot, text: str, color, k: int, anchor: str = "lm") -> None:
    pen.text(
        spot,
        text,
        fill=color,
        font=_font(13 * k),
        anchor=anchor,
        stroke_width=3 * k,
        stroke_fill=(255, 255, 255),
    )


def _ring(pen, x: float, y: float, k: int) -> None:
    r = 7 * k
    pen.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=START, width=3 * k)


def _start(pen, spot, k: int) -> None:
    _ring(pen, *spot, k)
    _label(pen, (spot[0], spot[1] + 18 * k), LABELS["start"], START, k, "mm")


def _car(pen, grid_map: OccupancyGridMap, at) -> None:
    """最後の位置と向き。大きさは実物に合わせる"""
    c, s = math.cos(grid_map.robot_theta), math.sin(grid_map.robot_theta)
    x, y = grid_map.robot_x, grid_map.robot_y
    _body(pen, [at(x + a * c - b * s, y + a * s + b * c) for a, b in CAR_SHAPE])


def _body(pen, corners) -> None:
    pen.polygon(corners, fill=INK, outline=(255, 255, 255), width=4)


def _ruler(pen, full: int, scale: float, k: int) -> None:
    length = 1.0 if scale < full * 0.4 else 0.5
    x, y = 16 * k, full - 18 * k
    pen.rectangle(
        [x - 8 * k, y - 22 * k, x + length * scale + 8 * k, y + 9 * k], fill=(255, 255, 255)
    )
    pen.line([(x, y), (x + length * scale, y)], fill=INK, width=3 * k)
    for end in (x, x + length * scale):
        pen.line([(end, y - 5 * k), (end, y + 5 * k)], fill=INK, width=3 * k)
    pen.text(
        (x + length * scale / 2, y - 6 * k),
        "1 m" if length == 1.0 else "50 cm",
        fill=INK,
        font=_font(12 * k),
        anchor="mb",
    )


# ---------------------------------------------------------------------------- 1枚にまとめる

CAUTION = "自己位置は指令値からの推定。地図全体の歪みは信頼度に含みません。"
NO_COUNTS = "計測回数の記録がないため、信頼度は表示できません"
NO_DISTANCE = "距離の記録がないため、信頼度は表示できません"
SAMPLE_W, SAMPLE_H = 26, 24  # 凡例の見本の大きさ


def label(key: str) -> str:
    return MARKS[key][2] if key in MARKS else LABELS[key]


def legend(grid_map: OccupancyGridMap, view: Survey, mode: str) -> List[str]:
    """その絵に出てくるものだけの凡例（LABELS と MARKS の名前）"""
    if mode == QUALITY:
        keys = ["good", "weak", "conflict", "unknown", "path"]
    elif view.counted:
        human = grid_map.track[:-1, 5] > 0
        absent = {"maybe": not view.maybe.any(), "auto": human.all(), "human": not human.any()}
        keys = ["free", "object", "maybe", "unknown", "auto", "human"]
        keys = [key for key in keys if not absent.get(key)]
    else:  # 測った回数も、自律か人かも残っていない
        keys = ["free", "object", "unknown", "path"]
    used = {m["kind"] for m in marks(grid_map)}
    shown = MARKS if mode == SHAPE else ("no_motion",)
    return keys + ["start", "end"] + [kind for kind in shown if kind in used]


def sample(key: str, k: int = 2):
    """凡例の見本（背景は透明、k 倍の大きさ）。図と同じ関数で描くので、形も色も同じになる"""
    zoom = 2 * k  # 大きく描いて縮める
    image = Image.new("RGBA", (SAMPLE_W * zoom, SAMPLE_H * zoom))
    pen = ImageDraw.Draw(image)
    x, y = SAMPLE_W * zoom / 2, SAMPLE_H * zoom / 2
    if key in MARKS:
        _pin(pen, (x, y), {"kind": key, "count": 1}, zoom)
    elif key == "start":
        _ring(pen, x, y, zoom)
    elif key == "end":
        size = 88 * zoom  # 車の全長が 22 画素
        _body(pen, [(x + ahead * size, y + side * size) for ahead, side in CAR_SHAPE])
    elif key in LINES:
        width = 2 if key == "path" else 5
        pen.line([(0, y), (SAMPLE_W * zoom, y)], fill=LINES[key], width=width * zoom)
        if key != "path":
            _tip(pen, x, y, 1, 0, LINES[key], zoom)
    else:
        box = 16
        cell = Image.fromarray(_fill(key, box * 2, box * 2)).resize((box * zoom, box * zoom))
        pen_cell = ImageDraw.Draw(cell)
        edge = box * zoom - 1
        pen_cell.rectangle([0, 0, edge, edge], outline=(140, 146, 155), width=zoom)
        image.paste(cell, (round(x - box * zoom / 2), round(y - box * zoom / 2)))
    return image.resize((SAMPLE_W * k, SAMPLE_H * k), Image.LANCZOS)


def _png(image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def panels(grid_map: OccupancyGridMap) -> Dict:
    """Control Center に渡す形。絵と凡例の見本は PNG、言葉と数字は画面の文字で出す"""
    view = survey(grid_map)
    shares = view.shares()
    return {
        "seen_m2": shares["seen_m2"] if shares else None,
        "levels": [
            {"text": text, "color": "#%02x%02x%02x" % color, "share": shares[key]}
            for key, text, color in (LEVELS if shares else ())
        ],
        "panels": [
            {
                "mode": mode,
                "title": TITLES[mode],
                "png": _png(draw(grid_map, view, mode)),
                "legend": [
                    {"png": _png(sample(key)), "text": label(key)}
                    for key in legend(grid_map, view, mode)
                ],
            }
            for mode in ((SHAPE, QUALITY) if shares else (SHAPE,))
        ],
        "note": None if shares else NO_DISTANCE if view.counted else NO_COUNTS,
    }


def _legend(sheet, x: int, y: int, width: int, keys) -> None:
    pen, font, left = ImageDraw.Draw(sheet), _font(14), x
    for key in keys:
        need = SAMPLE_W + 6 + pen.textlength(label(key), font=font)
        if x + need > left + width:
            x, y = left, y + SAMPLE_H + 4
        image = sample(key, 1)
        sheet.paste(image, (round(x), y), image)
        pen.text((x + SAMPLE_W + 6, y + SAMPLE_H / 2), label(key), fill=INK, font=font, anchor="lm")
        x += need + 18


def poster(grid_map: OccupancyGridMap, title: str, size: int = 640):
    """2枚の地図と凡例をまとめた絵。画像の保存と、窓での表示に使う"""
    view = survey(grid_map)
    shares = view.shares()
    modes = (SHAPE, QUALITY) if shares else (SHAPE,)
    gap, head, foot = 24, 84, 124
    sheet = Image.new("RGB", (gap + (size + gap) * len(modes), head + size + foot), (248, 249, 250))
    pen = ImageDraw.Draw(sheet)
    pen.text((gap, 27), title, fill=INK, font=_font(20), anchor="lm")
    for i, mode in enumerate(modes):
        x = gap + (size + gap) * i
        pen.text((x, 65), TITLES[mode], fill=INK, font=_font(17), anchor="lm")
        sheet.paste(draw(grid_map, view, mode, size), (x, head))
        pen.rectangle([x, head, x + size, head + size], outline=(170, 176, 185))
        _legend(sheet, x, head + size + 10, size, legend(grid_map, view, mode))
    if shares:
        x = gap + size + gap
        parts = [f"計測 {shares['seen_m2']:.1f} m²"]
        parts += [f"{name} {shares[key]:.0%}" for key, name, _ in LEVELS]
        text = "　".join(parts)
        pen.text((x + size, 65), text, fill=INK, font=_font(14), anchor="rm")
        pen.text((gap, head + size + foot - 18), CAUTION, fill=STOP, font=_font(13), anchor="lm")
    else:
        note = NO_DISTANCE if view.counted else NO_COUNTS
        pen.text((gap + size, 65), note, fill=TROUBLE, font=_font(14), anchor="rm")
    return sheet
