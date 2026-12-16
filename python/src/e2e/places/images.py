"""場所の認識に使う画像を集めて保存する（ROADMAP の M4）。

1回の収集（1つの場所に行って写すこと）を「訪問」として1つのフォルダに残す。正答率は訪問を丸ごと
外して測るので（recognize.py）、同じ場所を別の日や別の明るさで何度か訪ねて集める。

- look: 車を床に置き、カメラを左・正面・右に振って写す（`look_around`）。本番と同じ写し方
- carry: 車を手で持って（または床の高さで動かして）歩き、1秒に1枚、ぶれの少ない画像を残す

どちらも車輪は動かさない。画像は家の中が写るので `data/places/images/`（Git に入らない）だけに置き、
PC の外へ送らない。場所は名前ではなく場所グラフの ID で残すので、名前を変えても使える。

使い方（先に「ここはキッチンだよ」か `places.graph add` で場所を教えておく）:
    uv run python -m src.e2e.places.images look キッチン
    uv run python -m src.e2e.places.images carry キッチン --seconds 30
    uv run python -m src.e2e.places.images look --unknown   # 教えない場所（試験用）
    uv run python -m src.e2e.places.images list
"""

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import cv2
import httpx
import numpy as np

from src.e2e.places.graph import PlaceError, PlaceGraph, PlaceStore, default_path
from src.picarx_client.client import CameraPanError, PicarxClient
from src.vision.look_around import look_around

SCHEMA_VERSION = 1
VISIT_FILE = "visit.json"
CARRY_SECONDS = 30.0
CARRY_INTERVAL_SEC = 1.0
# 持ち運びの画像は、この秒数ごとに1問（1か所で見回した分）として扱う
CARRY_SPOT_SEC = 5.0
# 通信の時間切れ（CAMERA_TIMEOUT_SEC）より長くし、時間切れの理由を表示できるようにする
NO_FRAME_SEC = 10.0
CAMERA_TIMEOUT_SEC = 6.0
# 画像のこの割合を超えて人で隠れていたら、場所の照合に使わない
MAX_PEOPLE_SHARE = 0.5

# 画像の幅と高さに対する割合（左、上、右、下）
Box = Tuple[float, float, float, float]


class CollectError(RuntimeError):
    """画像を集められない（画面にそのまま出せる文）"""


@dataclass
class ShotRecord:
    file: str
    spot: int  # 同じ番号の画像をまとめて1問にする
    angle: Optional[int] = None  # カメラの向き（look の時だけ。正が右）
    # 写り込んだ人の範囲（people.py）。None はまだ調べていない、空は写っていない
    people: Optional[List[Box]] = None
    # その周の始まりから回った角度の推定（手で1周する時だけ。正が右回り）。違う位置から同じ向きを
    # 写した組を選び、位置の違いにどれだけ強いかを確かめるために残す
    turned: Optional[float] = None

    def people_share(self) -> float:
        """人で隠れた割合（重なりは1回だけ数える）"""
        grid = np.zeros((100, 100), bool)
        for x1, y1, x2, y2 in self.people or []:
            grid[round(y1 * 100) : round(y2 * 100), round(x1 * 100) : round(x2 * 100)] = True
        return float(grid.mean())


@dataclass
class Visit:
    id: str
    place: Optional[str]  # 場所グラフの ID。None は教えない場所
    method: str
    started_at: str
    shots: List[ShotRecord] = field(default_factory=list)
    folder: Optional[Path] = None

    def spots(self) -> Dict[int, List[Path]]:
        """1問ごとの画像のファイル（ほとんどが人で隠れた画像は除く）"""
        spots: Dict[int, List[Path]] = defaultdict(list)
        for shot in self.shots:
            if shot.people_share() <= MAX_PEOPLE_SHARE:
                spots[shot.spot].append(self.folder / shot.file)
        return dict(sorted(spots.items()))


def default_images_dir() -> Path:
    return default_path().parent / "images"


class VisitWriter:
    """訪問のフォルダ。`visit.json` は最後に書くので、途中でやめたフォルダは読まれない"""

    def __init__(self, root: Union[str, Path], place: Optional[str], method: str):
        now = datetime.now()
        self.visit = Visit(
            id=now.strftime("%Y%m%d_%H%M%S"),
            place=place,
            method=method,
            started_at=now.isoformat(timespec="seconds"),
            folder=Path(root) / now.strftime("%Y%m%d_%H%M%S"),
        )
        self.visit.folder.mkdir(parents=True)

    def add(
        self,
        jpeg: bytes,
        spot: int,
        angle: Optional[int] = None,
        turned: Optional[float] = None,
    ) -> None:
        name = f"{len(self.visit.shots):04d}.jpg"
        (self.visit.folder / name).write_bytes(jpeg)
        self.visit.shots.append(ShotRecord(name, spot, angle, turned=turned))

    def finish(self) -> Optional[Visit]:
        """1枚もなければフォルダを消して None"""
        if not self.visit.shots:
            self.visit.folder.rmdir()
            return None
        save_visit(self.visit)
        return self.visit


def save_visit(visit: Visit) -> None:
    """作業用のファイルに書いてから置き換える（途中で止まっても、集めた画像の記録を失わない）"""
    data = {"version": SCHEMA_VERSION, **asdict(visit)}
    del data["folder"]
    working = visit.folder / f"{VISIT_FILE}.tmp"
    with open(working, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(working, visit.folder / VISIT_FILE)


def load_visits(root: Union[str, Path]) -> List[Visit]:
    visits = []
    for path in sorted(Path(root).glob(f"*/{VISIT_FILE}")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != SCHEMA_VERSION:
            raise CollectError(f"{path} の形式の版 {data.get('version')!r} は読めません")
        visits.append(
            Visit(
                id=data["id"],
                place=data["place"],
                method=data["method"],
                started_at=data["started_at"],
                shots=[ShotRecord(**shot) for shot in data["shots"]],
                folder=path.parent,
            )
        )
    return visits


def sharpness(jpeg: bytes) -> float:
    """大きいほどぶれが少ない。読めない画像は -1"""
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    return -1.0 if gray is None else float(cv2.Laplacian(gray, cv2.CV_64F).var())


def check_connection(client) -> None:
    """写し始めてから気づかないように、先に Pi のサーバーへつながるか確かめる"""
    try:
        client.get_status_sync()
    except httpx.HTTPError as error:
        raise CollectError(
            f"Pi のサーバーにつながりません（{client.base_url}）: {error or type(error).__name__}\n"
            "車の電源を確かめ、サーバーを起動してください: "
            "uv run python -m src.e2e.deploy.pi_server start"
        ) from error


def collect_look(
    client, writer: VisitWriter, ask: Callable[[str], str] = input, look=look_around
) -> None:
    """Enter のたびに、その場で見回して1問分を写す。q で終わる"""
    spot = 0
    while True:
        answer = ask(f"{spot + 1}か所目: 車を床に置いて Enter（終わる時は q）: ")
        if answer.strip().lower() in ("q", "ｑ"):
            return
        try:
            shots = asyncio.run(look(client))
        except CameraPanError as error:
            print(f"写せませんでした: {error}")
            continue
        except httpx.HTTPError as error:
            print(f"Pi とつながりません: {error or type(error).__name__}")
            continue
        for shot in shots:
            writer.add(base64.b64decode(shot.image_base64), spot, shot.angle)
        spot += 1
        print(f"  {len(shots)}枚を写しました。次は向きか位置を変えてください")


def collect_carry(
    stream,
    writer: VisitWriter,
    seconds: float = CARRY_SECONDS,
    interval: float = CARRY_INTERVAL_SEC,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """`interval` 秒ごとに、その間で一番ぶれの少ない1枚を残す"""
    started = last_frame = clock()
    seq, slot, best, best_score = 0, 0, None, -1.0

    def keep() -> None:
        if best is not None:
            writer.add(best, int(slot * interval // CARRY_SPOT_SEC))

    while clock() - started < seconds:
        frame = stream.wait_for_frame(after_seq=seq)
        now = clock()
        if frame is None:
            if now - last_frame > NO_FRAME_SEC:
                raise CollectError(f"カメラの画像が届きません: {stream.last_error or '理由は不明'}")
            continue
        seq, last_frame = frame.seq, now
        if now - started >= seconds:
            break
        current = int((now - started) // interval)
        if current != slot:
            keep()
            slot, best, best_score = current, None, -1.0
        score = sharpness(frame.jpeg)
        if score > best_score:
            best, best_score = frame.jpeg, score
    keep()


def format_visits(visits: List[Visit], graph: PlaceGraph) -> str:
    if not visits:
        return "画像はまだありません（look か carry で集めます）"
    lines = []
    for visit in visits:
        if visit.place is None:
            name = "教えない場所"
        elif visit.place in graph.places:
            name = graph.places[visit.place].name
        else:
            name = f"消した場所（{visit.place}）"
        lines.append(
            f"{visit.id} {name}: {visit.method}、{len(visit.spots())}問、{len(visit.shots)}枚"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Collect pictures of taught places (M4)")
    parser.add_argument("--file", default=str(default_path()), help="Place graph file (JSON)")
    parser.add_argument("--images", default=str(default_images_dir()), help="Picture folder")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Show the collected visits")
    for name, text in (
        ("look", "Put the car down and turn the camera at each spot"),
        ("carry", "Carry the car by hand and keep one sharp picture per second"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("place", nargs="?", help="Name of a taught place")
        p.add_argument("--unknown", action="store_true", help="A place you do not teach")
        if name == "carry":
            p.add_argument("--seconds", type=float, default=CARRY_SECONDS)
    args = parser.parse_args(argv)

    try:
        graph = PlaceStore(args.file).load()
        if args.command == "list":
            print(format_visits(load_visits(args.images), graph))
            return 0
        if bool(args.place) == args.unknown:
            raise CollectError("場所の名前か --unknown のどちらか1つを指定してください")
        place = None if args.unknown else graph.get(args.place).id
        client = PicarxClient(timeout=CAMERA_TIMEOUT_SEC)
        check_connection(client)
        writer = VisitWriter(args.images, place, args.command)
        try:
            if args.command == "look":
                collect_look(client, writer)
            else:
                print(f"{args.seconds:.0f}秒間写します。ゆっくり向きを変えながら歩いてください")
                with client.open_camera_stream() as stream:
                    collect_carry(stream, writer, args.seconds)
        except (KeyboardInterrupt, EOFError):
            print("\n途中で終わりました。写した分は残します")
        finally:
            visit = writer.finish()
        if visit is None:
            raise CollectError("1枚も写せなかったので、何も保存していません")
        print(f"保存しました: {visit.folder}（{len(visit.spots())}問、{len(visit.shots)}枚）")
    except (PlaceError, CollectError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
