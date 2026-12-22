"""場所グラフ: 家の中の場所と、そのつながり（ROADMAP の M4）

家全体の精密な地図は目指さず、「キッチン」「廊下」のような場所と、どこからどこへ行けるかを持つ。
M5 の行き先への移動（`go_to`）はこのグラフで道筋を決め、分かれ道ごとの意図（any / left / right）を
走行モデルへ渡す。見回り（`explore`）と行き先からは、立ち入らない場所（浴室、玄関など）を外す。

- 場所: 名前、別名、立ち入らない印、階、メモ、地図の上の目安の位置（任意）
- つながり: 2つの場所を結ぶ。向きごとに、出る時に渡す意図と、通った回数・失敗の回数を持つ
- 最後にいた場所: 起動時の場所の確認の手がかり（そのまま信じない。M4 の起動時の場所の確認）

保存先は `data/places/graph.json`（Git に入らない。家の間取りは個人の情報）。書き込みは
作業用のファイルに書いてから置き換えるので、途中で止まっても壊れない。

使い方（会話で教えられるようになるまでの、机の上での操作）:
    uv run python -m src.e2e.places.graph add リビング
    uv run python -m src.e2e.places.graph add キッチン --alias 台所
    uv run python -m src.e2e.places.graph connect リビング キッチン --intent left --back right
    uv run python -m src.e2e.places.graph no-go 浴室
    uv run python -m src.e2e.places.graph route リビング キッチン
    uv run python -m src.e2e.places.graph list
"""

import argparse
import json
import os
import sys
import tempfile
import threading
import unicodedata
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

try:
    from ..intent import INTENT_ANY, INTENTS
except ImportError:
    from src.e2e.intent import INTENT_ANY, INTENTS

SCHEMA_VERSION = 1
# 会話の画面と机の上の操作が同じファイルを使うよう、起動した場所に関係なく決める
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "places" / "graph.json"
PLACES_ENV = "PICARX_PLACES_FILE"
MAX_NAME = 40
# 名前の比べ方で無視する呼び方（「キッチンの部屋」も「キッチン」として探す）
_SUFFIXES = ("のへや", "の部屋", "部屋")


class PlaceError(ValueError):
    """場所グラフの操作が正しくない（画面や会話にそのまま出せる文）"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_name(name: str) -> str:
    """名前を比べる形にする（全角と半角、大文字と小文字、空白、「の部屋」の違いを無視する）"""
    text = unicodedata.normalize("NFKC", str(name)).casefold()
    text = "".join(text.split())
    for suffix in _SUFFIXES:
        if text.endswith(suffix) and len(text) > len(suffix):
            text = text[: -len(suffix)]
            break
    return text


def _clean_name(name: str) -> str:
    name = unicodedata.normalize("NFKC", str(name)).strip()
    if not name:
        raise PlaceError("場所の名前が空です")
    if len(name) > MAX_NAME or any(ch in name for ch in "\r\n\t\0"):
        raise PlaceError(f"場所の名前は1行で {MAX_NAME} 文字までにしてください")
    return name


def _known(cls, raw: Dict[str, Any]) -> Dict[str, Any]:
    """新しい版で足した項目は読み飛ばす（古いプログラムでも読めるように）"""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in raw.items() if k in names}


def _check_intent(intent: str) -> str:
    if intent not in INTENTS:
        raise PlaceError(f"意図は {', '.join(INTENTS)} のどれかにしてください: {intent!r}")
    return intent


@dataclass
class Place:
    id: str
    name: str
    aliases: List[str] = field(default_factory=list)
    no_go: bool = False  # 立ち入らない（行き先と見回りから外す）
    level: Optional[int] = None  # 階（分かっている時だけ）
    note: str = ""
    # 占有格子の地図の上の目安の位置（m）。地図と一緒に使う時だけ
    map_xy: Optional[Tuple[float, float]] = None
    # 床センサーの普段の値 {"at", "baseline": [左, 中央, 右]}（floor.py）。閾値としては使わない
    floors: List[Dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    def names(self) -> List[str]:
        return [self.name, *self.aliases]


@dataclass
class Passage:
    """つながりの片方の向き（from → to）"""

    intent: str = INTENT_ANY  # この向きへ出る時に走行モデルへ渡す意図
    traversals: int = 0  # 通れた回数
    failures: int = 0  # 通れなかった回数
    last_traversed: Optional[str] = None


@dataclass
class Link:
    """2つの場所のつながり。向きごとに Passage を持つ"""

    a: str
    b: str
    a_to_b: Passage = field(default_factory=Passage)
    b_to_a: Passage = field(default_factory=Passage)

    def passage(self, src: str) -> Passage:
        if src == self.a:
            return self.a_to_b
        if src == self.b:
            return self.b_to_a
        raise KeyError(src)

    def other(self, place_id: str) -> str:
        return self.b if place_id == self.a else self.a


@dataclass
class RouteStep:
    """道筋の1歩: place から next_place へ、intent を渡して出る"""

    place: str
    next_place: str
    intent: str


class PlaceGraph:
    """場所とつながり。名前は別名も含めて重ならない"""

    def __init__(self) -> None:
        self.places: Dict[str, Place] = {}
        self.links: List[Link] = []
        self.last_place: Optional[str] = None
        self.last_place_at: Optional[str] = None
        self._next_id = 1

    # ------------------------------------------------------------------ 場所

    def find(self, name_or_id: str) -> Optional[Place]:
        """名前、別名、ID のどれかで探す。なければ None"""
        if name_or_id in self.places:
            return self.places[name_or_id]
        key = normalize_name(name_or_id)
        for place in self.places.values():
            if any(normalize_name(n) == key for n in place.names()):
                return place
        return None

    def get(self, name_or_id: str) -> Place:
        place = self.find(name_or_id)
        if place is None:
            raise PlaceError(f"「{name_or_id}」という場所はまだありません")
        return place

    def _check_unused(self, name: str, allow: Optional[Place] = None) -> None:
        other = self.find(name)
        if other is not None and other is not allow:
            raise PlaceError(f"「{name}」はもう「{other.name}」の名前に使っています")

    def add_place(self, name: str, aliases: Iterable[str] = (), **fields: Any) -> Place:
        name = _clean_name(name)
        self._check_unused(name)
        clean_aliases = []
        for alias in aliases:
            alias = _clean_name(alias)
            self._check_unused(alias)
            if normalize_name(alias) not in {normalize_name(n) for n in [name, *clean_aliases]}:
                clean_aliases.append(alias)
        place_id = f"p{self._next_id:03d}"
        self._next_id += 1
        place = Place(id=place_id, name=name, aliases=clean_aliases)
        self.places[place_id] = place
        if fields:
            self.update_place(place_id, **fields)
        return place

    def update_place(self, name_or_id: str, **fields: Any) -> Place:
        """name、no_go、level、note、map_xy を変える"""
        place = self.get(name_or_id)
        allowed = {"name", "no_go", "level", "note", "map_xy"}
        unknown = set(fields) - allowed
        if unknown:
            raise PlaceError(f"変えられない項目です: {', '.join(sorted(unknown))}")
        if "name" in fields:
            new = _clean_name(fields["name"])
            self._check_unused(new, allow=place)
            # 新しい名前が別名にあれば、別名からは外す
            place.aliases = [a for a in place.aliases if normalize_name(a) != normalize_name(new)]
            place.name = new
        if "no_go" in fields:
            place.no_go = bool(fields["no_go"])
        if "level" in fields:
            level = fields["level"]
            place.level = None if level is None else int(level)
        if "note" in fields:
            place.note = str(fields["note"])[:500]
        if "map_xy" in fields:
            xy = fields["map_xy"]
            place.map_xy = None if xy is None else (float(xy[0]), float(xy[1]))
        place.updated_at = _now()
        return place

    def add_alias(self, name_or_id: str, alias: str) -> Place:
        place = self.get(name_or_id)
        alias = _clean_name(alias)
        self._check_unused(alias, allow=place)
        if normalize_name(alias) not in {normalize_name(n) for n in place.names()}:
            place.aliases.append(alias)
            place.updated_at = _now()
        return place

    def remove_place(self, name_or_id: str) -> Place:
        place = self.get(name_or_id)
        del self.places[place.id]
        self.links = [link for link in self.links if place.id not in (link.a, link.b)]
        if self.last_place == place.id:
            self.last_place = None
            self.last_place_at = None
        return place

    # ------------------------------------------------------------------ つながり

    def link(self, a: str, b: str) -> Optional[Link]:
        pa, pb = self.get(a).id, self.get(b).id
        for link in self.links:
            if {link.a, link.b} == {pa, pb}:
                return link
        return None

    def connect(
        self, a: str, b: str, intent: str = INTENT_ANY, back_intent: Optional[str] = None
    ) -> Link:
        """a と b をつなぐ。intent は a から b へ出る時、back_intent は b から a へ出る時の意図。
        もうつながっていれば、意図だけ変える（通った回数は残す）"""
        pa, pb = self.get(a), self.get(b)
        if pa.id == pb.id:
            raise PlaceError("同じ場所どうしはつなげません")
        link = self.link(pa.id, pb.id)
        if link is None:
            link = Link(pa.id, pb.id)
            self.links.append(link)
        link.passage(pa.id).intent = _check_intent(intent)
        if back_intent is not None:
            link.passage(pb.id).intent = _check_intent(back_intent)
        return link

    def disconnect(self, a: str, b: str) -> None:
        link = self.link(a, b)
        if link is None:
            raise PlaceError(f"「{self.get(a).name}」と「{self.get(b).name}」はつながっていません")
        self.links.remove(link)

    def neighbors(self, name_or_id: str) -> List[Place]:
        place_id = self.get(name_or_id).id
        ids = [link.other(place_id) for link in self.links if place_id in (link.a, link.b)]
        return [self.places[i] for i in ids]

    def record_traversal(self, src: str, dst: str, ok: bool = True) -> Passage:
        """src から dst へ通れたか（M5 の到着の検証の結果）を残す。道筋の選び方と報告に使う"""
        link = self.link(src, dst)
        if link is None:
            raise PlaceError(
                f"「{self.get(src).name}」と「{self.get(dst).name}」はつながっていません"
            )
        passage = link.passage(self.get(src).id)
        if ok:
            passage.traversals += 1
            passage.last_traversed = _now()
        else:
            passage.failures += 1
        return passage

    # ------------------------------------------------------------------ 道筋

    def route(self, start: str, goal: str) -> List[RouteStep]:
        """start から goal への道筋（通る場所が一番少ないもの）。立ち入らない場所は通らない。

        goal が立ち入らない場所、または行けない時は PlaceError。start と goal が同じなら空。
        1つの場所から次の候補が複数ある時は、通れた回数が多く、失敗が少ないつながりを先に調べる"""
        src, dst = self.get(start), self.get(goal)
        if dst.no_go:
            raise PlaceError(f"「{dst.name}」は立ち入らない場所なので、行き先にできません")
        if src.id == dst.id:
            return []
        # 幅優先で、各場所への一番少ない歩数を求める。並びを決めておき、結果を毎回同じにする
        previous: Dict[str, Optional[str]] = {src.id: None}
        queue = deque([src.id])
        while queue:
            here = queue.popleft()
            if here == dst.id:
                break
            options = []
            for link in self.links:
                if here not in (link.a, link.b):
                    continue
                there = link.other(here)
                if there in previous or self.places[there].no_go:
                    continue
                passage = link.passage(here)
                options.append((passage.failures - passage.traversals, there))
            for _, there in sorted(options):
                previous[there] = here
                queue.append(there)
        if dst.id not in previous:
            raise PlaceError(f"「{src.name}」から「{dst.name}」へ行く道筋がありません")
        path = [dst.id]
        while previous[path[-1]] is not None:
            path.append(previous[path[-1]])
        path.reverse()
        steps = []
        for here, there in zip(path, path[1:]):
            steps.append(RouteStep(here, there, self.link(here, there).passage(here).intent))
        return steps

    def describe_route(self, steps: List[RouteStep]) -> str:
        if not steps:
            return "もうそこにいます"
        labels = {"any": "まっすぐ（おまかせ）", "left": "左", "right": "右"}
        parts = [self.places[steps[0].place].name]
        for step in steps:
            parts.append(f"→（{labels[step.intent]}）→ {self.places[step.next_place].name}")
        return " ".join(parts)

    # ------------------------------------------------------------------ 最後にいた場所

    def set_last_place(self, name_or_id: Optional[str]) -> None:
        self.last_place = None if name_or_id is None else self.get(name_or_id).id
        self.last_place_at = _now() if name_or_id is not None else None

    # ------------------------------------------------------------------ 保存と読み込み

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": SCHEMA_VERSION,
            "next_id": self._next_id,
            "last_place": self.last_place,
            "last_place_at": self.last_place_at,
            "places": [asdict(p) for p in self.places.values()],
            "links": [asdict(link) for link in self.links],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlaceGraph":
        if data.get("version") != SCHEMA_VERSION:
            raise PlaceError(f"場所グラフの形式の版 {data.get('version')!r} は読めません")
        graph = cls()
        for raw in data.get("places", []):
            raw = dict(raw)
            if raw.get("map_xy") is not None:
                raw["map_xy"] = tuple(raw["map_xy"])
            place = Place(**_known(Place, raw))
            graph.places[place.id] = place
        for raw in data.get("links", []):
            link = Link(
                a=raw["a"],
                b=raw["b"],
                a_to_b=Passage(**_known(Passage, raw.get("a_to_b", {}))),
                b_to_a=Passage(**_known(Passage, raw.get("b_to_a", {}))),
            )
            if link.a not in graph.places or link.b not in graph.places:
                raise PlaceError(f"つながりが知らない場所を指しています: {link.a} - {link.b}")
            graph.links.append(link)
        ids = [int(p[1:]) for p in graph.places if p[1:].isdigit()]
        graph._next_id = max([int(data.get("next_id", 1)), *[i + 1 for i in ids]])
        last = data.get("last_place")
        graph.last_place = last if last in graph.places else None
        graph.last_place_at = data.get("last_place_at") if graph.last_place else None
        return graph


def default_path() -> Path:
    return Path(os.getenv(PLACES_ENV) or DEFAULT_PATH)


class PlaceStore:
    """場所グラフのファイル。読み書きは1つのロックで行う（会話と画面から同時に触れるため）"""

    def __init__(self, path: Union[str, Path, None] = None):
        self.path = Path(path) if path is not None else default_path()
        self._lock = threading.RLock()

    def load(self) -> PlaceGraph:
        with self._lock:
            if not self.path.is_file():
                return PlaceGraph()
            with open(self.path, "r", encoding="utf-8") as f:
                return PlaceGraph.from_dict(json.load(f))

    def save(self, graph: PlaceGraph) -> Path:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".graph.", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(graph.to_dict(), f, ensure_ascii=False, indent=1)
                    f.write("\n")
                os.replace(tmp, self.path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        return self.path

    @contextmanager
    def edit(self) -> Iterator[PlaceGraph]:
        """読み込みから保存までを1つのロックで行う。変わらなければ書かず、失敗したら保存しない"""
        with self._lock:
            graph = self.load()
            before = graph.to_dict()
            yield graph
            if graph.to_dict() != before:
                self.save(graph)


# ---------------------------------------------------------------------- コマンド


def format_graph(graph: PlaceGraph) -> str:
    if not graph.places:
        return "場所はまだありません（add で足します）"
    lines = []
    for place in graph.places.values():
        marks = []
        if place.no_go:
            marks.append("立ち入らない")
        if place.level is not None:
            marks.append(f"{place.level}階")
        if graph.last_place == place.id:
            marks.append("最後にいた場所")
        alias = f"（別名: {'、'.join(place.aliases)}）" if place.aliases else ""
        mark = f" [{'、'.join(marks)}]" if marks else ""
        lines.append(f"{place.id} {place.name}{alias}{mark}")
        for link in graph.links:
            if place.id not in (link.a, link.b):
                continue
            passage = link.passage(place.id)
            other = graph.places[link.other(place.id)]
            lines.append(
                f"    → {other.name}: 意図 {passage.intent}、"
                f"通れた {passage.traversals} 回、失敗 {passage.failures} 回"
            )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Places in the home and how they connect (M4)")
    parser.add_argument("--file", default=str(default_path()), help="Place graph file (JSON)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Show places and connections")
    p = sub.add_parser("add", help="Add a place")
    p.add_argument("name")
    p.add_argument("--alias", action="append", default=[])
    p.add_argument("--level", type=int)
    p.add_argument("--no_go", action="store_true", help="Never go there (bathroom, entrance)")
    p = sub.add_parser("rename", help="Rename a place")
    p.add_argument("place")
    p.add_argument("new_name")
    p = sub.add_parser("alias", help="Add another name for a place")
    p.add_argument("place")
    p.add_argument("alias")
    p = sub.add_parser("remove", help="Remove a place and its connections")
    p.add_argument("place")
    p = sub.add_parser("connect", help="Connect two places")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--intent", default=INTENT_ANY, choices=INTENTS, help="Leaving a toward b")
    p.add_argument("--back", default=None, choices=INTENTS, help="Leaving b toward a")
    p = sub.add_parser("disconnect", help="Remove a connection")
    p.add_argument("a")
    p.add_argument("b")
    for name, value in (("no-go", True), ("go", False)):
        p = sub.add_parser(name, help="Mark as a place never to enter" if value else "Allow again")
        p.add_argument("place")
        p.set_defaults(no_go_value=value)
    p = sub.add_parser("route", help="Show the route between two places")
    p.add_argument("start")
    p.add_argument("goal")
    args = parser.parse_args(argv)

    store = PlaceStore(args.file)
    try:
        graph = store.load()
        changed = True
        if args.command == "list":
            print(format_graph(graph))
            changed = False
        elif args.command == "add":
            place = graph.add_place(args.name, args.alias, no_go=args.no_go, level=args.level)
            print(f"追加しました: {place.id} {place.name}")
        elif args.command == "rename":
            place = graph.update_place(args.place, name=args.new_name)
            print(f"名前を変えました: {place.id} {place.name}")
        elif args.command == "alias":
            place = graph.add_alias(args.place, args.alias)
            print(f"別名を足しました: {place.name}（{'、'.join(place.aliases)}）")
        elif args.command == "remove":
            print(f"消しました: {graph.remove_place(args.place).name}")
        elif args.command == "connect":
            graph.connect(args.a, args.b, args.intent, args.back)
            print(f"つなぎました: {graph.get(args.a).name} - {graph.get(args.b).name}")
        elif args.command == "disconnect":
            graph.disconnect(args.a, args.b)
            print("つながりを消しました")
        elif args.command in ("no-go", "go"):
            place = graph.update_place(args.place, no_go=args.no_go_value)
            print(f"{place.name}: {'立ち入らない' if place.no_go else '立ち入れる'}")
        elif args.command == "route":
            print(graph.describe_route(graph.route(args.start, args.goal)))
            changed = False
        if changed:
            store.save(graph)
    except PlaceError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
