"""PC と通信が届かない部屋を、Pi だけで測って後で受け取る（ROADMAP の M4）。

1. `run`: PC の近くで、部屋の名前と回数を Pi に渡す。Pi が声で案内を始める
2. 車を持って部屋へ行き、床に置いて「始めていいよ」と話しかける。Pi が車のマイクで聞き取り、
   1か所ごとに左・正面・右を写し、床の値と一緒に SD カードへ残す。通信が切れていてよい。
   **車輪は動かない**
3. PC の近くへ戻ると、`run` が自動で受け取る。画像を1枚ずつハッシュで照合し、PC に保存した物を
   読み直しても同じ時だけ、Pi の一時データを消す

受け取った物は `images.py` の `look` と同じ形の訪問になり、`places.recognize` でそのまま検証できる。
画像は家の中が写るので、Pi と PC の外へは送らない。

使い方:
    uv run python -m src.e2e.places.survey run 寝室 台所 --teach
    uv run python -m src.e2e.places.survey run 寝室 --timer   # 声の代わりに時間で進める
    uv run python -m src.e2e.places.survey fetch    # 受け取りだけ（run の画面を閉じた時）
    uv run python -m src.e2e.places.survey status
    uv run python -m src.e2e.places.survey stop     # 途中でやめる（写した分は残る）
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

import httpx

from src.e2e.places.floor import SAME_FLOOR_RATIO, check_floor, floor_gap
from src.e2e.places.graph import PlaceError, PlaceStore, default_path
from src.e2e.places.images import (
    VISIT_FILE,
    CollectError,
    ShotRecord,
    Visit,
    check_connection,
    default_images_dir,
    save_visit,
)
from src.picarx_client.client import PicarxClient, SurveyError

SURVEY_FILE = "survey.json"
FORMAT = 1
SPOTS = 6
FIRST_WAIT_SEC = 60
NEXT_WAIT_SEC = 20
POLL_SEC = 3.0
TIMEOUT_SEC = 8.0
# 電波が弱い所では1回では届かないことがある
TRIES = 3
RETRY_SEC = 1.0
UNKNOWN_NAME = "教えない部屋"
# Pi から受け取った名前でファイルを作るので、Pi が付ける形だけを受け付ける
_ID = re.compile(r"\d{8}_\d{6}(_\d+)?")
_IMAGE = re.compile(r"\d{4}\.jpg")

Out = Callable[[str], None]


class Disconnected(RuntimeError):
    """受け取りの途中で通信が切れた（Pi の記録は残っている）"""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(read: Callable[[], bytes], sleep: Callable[[float], None]) -> bytes:
    for attempt in range(TRIES):
        try:
            return read()
        except httpx.TransportError as error:
            if attempt == TRIES - 1:
                raise Disconnected(str(error) or type(error).__name__) from error
            sleep(RETRY_SEC)
    raise AssertionError("unreachable")


def progress_text(active: Optional[dict]) -> str:
    if active is None:
        return "測り終わっています"
    phase = {
        "signal": "「始めていいよ」の声を待っています",
        "waiting": "始まる時間を待っています",
        "floor": "床に置かれるのを待っています",
        "shooting": "写しています",
        "dark": "暗いので、明かりがつくのを待っています",
    }.get(active["phase"], active["phase"])
    rooms = f"（{active['place_number']}/{active['places']}部屋目）" if active["places"] > 1 else ""
    done = f"{active['spots_done']}/{active['spots']}か所"
    return f"{active['place_name']}{rooms}: {done}、{phase}"


def watch(client, out: Out = print, sleep: Callable[[float], None] = time.sleep) -> dict:
    """測り終えた車とつながるまで待つ。途中で切れてもよい"""
    lost, shown = False, None
    while True:
        try:
            status = client.survey_status_sync()
        except httpx.TransportError:
            if not lost:
                out("車と通信できなくなりました。車は1人で測り続けます。戻るまで待ちます")
            lost = True
        else:
            if lost:
                out("車とまたつながりました")
            lost = False
            text = progress_text(status["active"])
            if text != shown:
                out(text)
                shown = text
            if status["active"] is None:
                return status
        sleep(POLL_SEC)


def _parse(survey_id: str, raw: bytes) -> dict:
    record = json.loads(raw)
    if record.get("format") != FORMAT:
        raise CollectError(f"記録 {survey_id} の形式の版 {record.get('format')!r} は読めません")
    files = [image["file"] for spot in record["spots"] for image in spot["images"]]
    if record["id"] != survey_id or not all(_IMAGE.fullmatch(name) for name in files):
        raise CollectError(f"記録 {survey_id} の中身がおかしいので、受け取りません")
    if len(set(files)) != len(files):
        raise CollectError(f"記録 {survey_id} に同じ名前の画像があります")
    return record


def _save(client, folder: Path, record: dict, raw: bytes, sleep) -> None:
    """画像、`survey.json`、`visit.json` の順に書く。途中で切れたら、次に同じ所へ受け取り直す"""
    folder.mkdir(parents=True, exist_ok=True)
    shots = []
    for spot in record["spots"]:
        for image in spot["images"]:
            name = image["file"]
            data = _get(lambda name=name: client.survey_file_sync(record["id"], name), sleep)
            (folder / name).write_bytes(data)
            shots.append(ShotRecord(name, spot["spot"], image["angle"]))
    (folder / SURVEY_FILE).write_bytes(raw)
    _check_saved(folder, record, raw)
    save_visit(
        Visit(
            id=record["id"],
            place=record["place"]["id"],
            method="look",
            started_at=record["started_at"],
            shots=shots,
            folder=folder,
        )
    )


def _check_saved(folder: Path, record: dict, raw: bytes) -> None:
    """PC のディスクから読み直して、Pi が書いた時のハッシュと比べる"""
    if (folder / SURVEY_FILE).read_bytes() != raw:
        raise CollectError(f"{folder} に別の記録があるので、Pi の記録を残しました")
    broken = [
        image["file"]
        for spot in record["spots"]
        for image in spot["images"]
        if not (folder / image["file"]).is_file()
        or _sha256((folder / image["file"]).read_bytes()) != image["sha256"]
    ]
    if broken:
        raise CollectError(
            f"記録 {record['id']} の画像 {', '.join(broken)} が照合に合わないので、"
            "Pi の記録を残しました"
        )


def record_floor(store: PlaceStore, record: dict, out: Out = print) -> None:
    """その部屋の普段の床の値と比べ、初めてか普段の床なら覚える"""
    place = record["place"]
    if place["id"] is None or not record["spots"]:
        return
    name = place["name"]
    floors = [spot["floor"] for spot in record["spots"] if spot["floor"]]
    if not floors:
        out(f"「{name}」の床の値は測れませんでした（暗い床か、持ち上げたまま写した）")
        return
    middle = [round(statistics.median(values)) for values in zip(*floors)]
    if any(floor_gap(floor, middle) > SAME_FLOOR_RATIO for floor in floors):
        each = "、".join("/".join(map(str, floor)) for floor in floors)
        out(f"「{name}」は場所によって床が違うので、床の値は覚えませんでした: {each}")
        return
    try:
        out(check_floor(store, place["id"], middle).text(name))
    except PlaceError as error:
        out(f"床の値は覚えませんでした: {error}")


def fetch_one(client, survey_id: str, store: PlaceStore, images_dir: Path, out, sleep) -> None:
    if not _ID.fullmatch(survey_id):
        raise CollectError(f"Pi の記録の名前 {survey_id!r} がおかしいので、受け取りません")
    raw = _get(lambda: client.survey_file_sync(survey_id), sleep)
    record = _parse(survey_id, raw)
    name = record["place"]["name"]
    folder = Path(images_dir) / survey_id
    if not record["spots"]:
        out(f"{name}: 1か所も写っていないので、保存しません")
    elif (folder / VISIT_FILE).is_file():
        # 前に受け取った後、消す指示が届く前に切れた
        _check_saved(folder, record, raw)
        out(f"{name}: 前に受け取った記録と同じです")
    else:
        _save(client, folder, record, raw, sleep)
        images = sum(len(spot["images"]) for spot in record["spots"])
        short = "" if record["finished_at"] else f"（予定は{record['planned_spots']}か所）"
        out(f"{name}: {len(record['spots'])}か所{short}、{images}枚を受け取りました: {folder}")
        signal = [spot["wifi_dbm"] for spot in record["spots"] if spot["wifi_dbm"] is not None]
        if signal:
            out(f"  電波の強さ: {min(signal):.0f}〜{max(signal):.0f}dBm（-75 より小さいと弱い）")
        dark = sum(spot["dark"] for spot in record["spots"])
        if dark:
            out(f"  {dark}か所は暗くてよく写っていません。明るい時に測り直してください")
        record_floor(store, record, out)
    try:
        client.remove_survey_sync(survey_id, _sha256(raw))
    except httpx.TransportError as error:
        raise Disconnected(str(error) or type(error).__name__) from error
    out("  照合できたので、Pi の一時データを消しました")


def fetch_all(
    client,
    store: PlaceStore,
    images_dir: Path,
    out: Out = print,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Pi にある記録を全部受け取る。受け取れずに Pi に残した記録の数を返す"""
    try:
        status = client.survey_status_sync()
    except httpx.TransportError as error:
        raise Disconnected(str(error) or type(error).__name__) from error
    if not status["stored"]:
        out("Pi に受け取っていない記録はありません")
    kept = 0
    for item in status["stored"]:
        try:
            fetch_one(client, item["id"], store, images_dir, out, sleep)
        except (CollectError, SurveyError) as error:
            out(str(error))
            kept += 1
    return kept


def plan_for(store: PlaceStore, args) -> dict:
    """部屋の名前を場所グラフの ID にする"""
    if bool(args.places) == args.unknown:
        raise CollectError("部屋の名前か --unknown のどちらかを指定してください")
    places = [{"id": None, "name": UNKNOWN_NAME}]
    if args.places:
        with store.edit() as graph:
            missing = [name for name in args.places if graph.find(name) is None]
            if missing and not args.teach:
                raise CollectError(
                    f"まだ教えていない部屋です: {'、'.join(missing)}"
                    "（新しい部屋として覚える時は --teach を付けます）"
                )
            for name in missing:
                if graph.find(name) is None:  # 同じ新しい名前を2回書いた時
                    graph.add_place(name)
            found = [graph.get(name) for name in args.places]
        places = [{"id": place.id, "name": place.name} for place in found]
    return {
        "places": places,
        "spots": args.spots,
        "start_by": "timer" if args.timer else "voice",
        "first_wait_sec": args.first_wait,
        "next_wait_sec": args.next_wait,
    }


def run(
    client, store: PlaceStore, images_dir: Path, plan: dict, out=print, sleep=time.sleep
) -> int:
    client.start_survey_sync(plan)
    names = "、".join(place["name"] for place in plan["places"])
    if plan["start_by"] == "voice":
        how = (
            "車を持って部屋へ行き、床に置いて「始めていいよ」と話しかけてください。\n"
            f"1か所写すたびに、次の場所へ置いて同じように話しかけます（{plan['spots']}か所ずつ）。"
        )
    else:
        how = (
            "車を持って部屋へ行き、声に合わせて床に置いてください。\n"
            f"{plan['first_wait_sec']}秒後に1か所目を写し、その後は{plan['next_wait_sec']}秒ごとに"
            f"次の場所を写します（{plan['spots']}か所ずつ）。"
        )
    out(
        f"{names} を測り始めました。{how}車輪は動きません。\n"
        "PC と通信できなくなっても測り続けます。この画面はそのままにしておくと、戻った時に"
        "自動で受け取ります"
    )
    while True:
        status = watch(client, out, sleep)
        if status["last_error"]:
            out(f"途中で終わりました: {status['last_error']}")
        try:
            return fetch_all(client, store, images_dir, out, sleep)
        except Disconnected:
            out("受け取りの途中で切れました。Pi の記録は残っています。つながり次第、続けます")
            sleep(POLL_SEC)


def main(argv: Optional[List[str]] = None, client=None) -> int:
    parser = argparse.ArgumentParser(description="Survey rooms out of the PC's reach (M4)")
    parser.add_argument("--file", default=str(default_path()), help="Place graph file (JSON)")
    parser.add_argument("--images", default=str(default_images_dir()), help="Picture folder")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="Let the car survey rooms alone, then fetch the result")
    p.add_argument("places", nargs="*", help="Names of the rooms, in the order to visit")
    p.add_argument("--teach", action="store_true", help="Add names that are not known yet")
    p.add_argument("--unknown", action="store_true", help="A room you do not teach")
    p.add_argument("--spots", type=int, default=SPOTS, help="Spots per room")
    p.add_argument("--timer", action="store_true", help="Go on by time, not by your voice")
    p.add_argument("--first_wait", type=int, default=FIRST_WAIT_SEC, help="With --timer")
    p.add_argument("--next_wait", type=int, default=NEXT_WAIT_SEC, help="With --timer")
    sub.add_parser("fetch", help="Fetch what the car has, and remove it from the car")
    sub.add_parser("status", help="Show the progress and what the car has")
    sub.add_parser("stop", help="Stop surveying (the finished spots are kept)")
    args = parser.parse_args(argv)

    store = PlaceStore(args.file)
    client = client or PicarxClient.for_command(timeout=TIMEOUT_SEC)
    try:
        check_connection(client)
        if args.command == "run":
            kept = run(client, store, Path(args.images), plan_for(store, args))
        elif args.command == "fetch":
            kept = fetch_all(client, store, Path(args.images))
        else:
            stopping = args.command == "stop"
            status = client.stop_survey_sync() if stopping else client.survey_status_sync()
            print(progress_text(status["active"]))
            for item in status["stored"]:
                state = "" if item["finished"] else "、途中まで"
                print(
                    f"Pi にある記録: {item['place_name']} {item['spots']}か所、"
                    f"{item['images']}枚{state}（fetch で受け取ります）"
                )
            return 0
        if kept:
            print(f"Pi に残した記録が{kept}つあります", file=sys.stderr)
            return 1
        if args.command == "run":
            print("検証: uv run python -m src.e2e.places.recognize（2つ以上の部屋を2回ずつ測ると）")
    except KeyboardInterrupt:
        print("\nPC の画面だけ終わりました。車は測り続けます。受け取る時は fetch を使います")
    except Disconnected as error:
        print(f"車と通信できません。Pi の記録は残っています: {error}", file=sys.stderr)
        return 1
    except (PlaceError, CollectError, SurveyError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
