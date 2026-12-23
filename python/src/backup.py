"""走行データ、モデル、会話の記憶を、別のディスクへ写す（ROADMAP の M3）

    uv run python -m src.backup                       # バックアップを取る
    uv run python -m src.backup --check               # 写していないファイルの数だけを見る
    uv run python -m src.backup --verify              # 写したファイルの中身が同じか確かめる
    uv run python -m src.backup --restore_to <フォルダ>  # バックアップを、指定したフォルダへ戻す

- 写し先は `--to`、なければ Control Center の「設定」の「バックアップ先」（`PICARX_BACKUP_DIR`）
- 新しいファイルと、変わったファイルだけを写す。写し先のファイルは消さない
- 記憶の DB は SQLite の仕組みで写すので、会話の画面を開いたままでよい。1つ前の写しも残す
- 家の中の画像と会話を含むので、クラウドと同期するフォルダへは写さない
- 終わったら `data/backup.json` に日時を残す。Control Center の「確認すること」が使う
"""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from src import local_settings
from src.files import replacing

REPO = Path(__file__).resolve().parents[2]
# 写す物（リポジトリからの相対パス）。Git に入れていない物だけ
TARGETS = ("python/data", "python/models", "data")
RECORD = Path("python/data/backup.json")
DATABASES = (".db", ".sqlite", ".sqlite3")
# ファイルの時刻は、ディスクの形式によって2秒まで丸められる
TIME_SLACK_S = 2.0
CLOUD_ENV = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
CLOUD_NAMES = ("onedrive", "dropbox", "google drive", "googledrive", "icloud", "マイドライブ")


class BackupError(Exception):
    """写せない理由。画面にそのまま出す"""


def check_destination(to: Optional[str], repo: Path = REPO) -> Tuple[Path, Optional[str]]:
    """写し先と、注意（同じディスクの時）。使えなければ BackupError"""
    if not to:
        raise BackupError(
            "バックアップ先が決まっていません。"
            "Control Center の「設定」の「バックアップ先」で決めてください。"
        )
    path = Path(to).expanduser().resolve()
    if path == repo or repo in path.parents:
        raise BackupError("バックアップ先がリポジトリの中です。別のディスクを選んでください。")
    clouds = [Path(os.environ[name]).resolve() for name in CLOUD_ENV if os.environ.get(name)]
    if any(cloud == path or cloud in path.parents for cloud in clouds) or any(
        part.lower().startswith(CLOUD_NAMES) for part in path.parts
    ):
        raise BackupError(
            "バックアップ先が、クラウドと同期するフォルダです。"
            "家の中の画像と会話が PC の外へ出るので、写しません。別のディスクを選んでください。"
        )
    if path.anchor and not Path(path.anchor).exists():
        raise BackupError(f"バックアップ先のディスク（{path.anchor}）が見つかりません。")
    same = path.anchor == repo.anchor and os.name == "nt"
    note = "リポジトリと同じドライブなので、ディスクが壊れると両方なくなります。"
    return path, note if same else None


def _files(root: Path) -> Iterator[Tuple[Path, Path]]:
    """写すファイルと、root からの相対パス"""
    for target in TARGETS:
        for folder, _, names in os.walk(root / target):
            for name in names:
                path = Path(folder) / name
                relative = path.relative_to(root)
                # 書きかけのファイルと、DB の作業用のファイル
                if name.endswith((".tmp", ".part", "-wal", "-shm", "-journal")):
                    continue
                if relative != RECORD:
                    yield path, relative


def _changed_at(path: Path) -> float:
    """最後に変わった時刻。DB の新しい書き込みは、しばらく -wal のファイルだけにある"""
    times = [path.stat().st_mtime]
    if path.suffix in DATABASES:
        wal = path.with_name(path.name + "-wal")
        if wal.exists():
            times.append(wal.stat().st_mtime)
    return max(times)


def _state(path: Path, copy: Path) -> str:
    """new（まだない）、changed（変わった）、same"""
    try:
        copied = copy.stat()
    except OSError:
        return "new"
    return "changed" if _changed_at(path) > copied.st_mtime + TIME_SLACK_S else "same"


def _is_database(path: Path) -> bool:
    if path.suffix not in DATABASES:
        return False
    with open(path, "rb") as f:
        return f.read(16) == b"SQLite format 3\x00"


def _is_sound(database: Path) -> bool:
    try:
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as copy:
            return copy.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    except sqlite3.Error:
        return False


def _copy(path: Path, copy: Path) -> None:
    """途中で止まっても、壊れた写しを残さない"""
    copy.parent.mkdir(parents=True, exist_ok=True)
    changed_at = _changed_at(path)
    part = copy.with_name(copy.name + ".part")
    if _is_database(path):
        part.unlink(missing_ok=True)
        with (
            closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(part)) as target,
        ):
            source.backup(target)
        os.utime(part, (changed_at, changed_at))
        if copy.exists():
            os.replace(copy, copy.with_name(copy.name + ".prev"))
    else:
        shutil.copy2(path, part)
        if part.stat().st_size != path.stat().st_size:
            # 写している間に伸びた（書き込み中の記録）。次のバックアップで写し直す
            os.utime(part, (0, 0))
    os.replace(part, copy)


def survey(root: Path, to: Path) -> Tuple[Counter, List[Tuple[Path, Path]]]:
    """写していない物の数と一覧"""
    counts: Counter = Counter()
    todo = []
    for path, relative in _files(root):
        state = _state(path, to / relative)
        counts[state] += 1
        if state != "same":
            todo.append((path, relative))
    return counts, todo


def back_up(root: Path, to: Path, out=print) -> Dict:
    counts, todo = survey(root, to)
    failed = []
    for i, (path, relative) in enumerate(todo, 1):
        try:
            _copy(path, to / relative)
        except (OSError, sqlite3.Error) as error:
            failed.append(relative)
            out(f"写せません: {relative.as_posix()}（{error}）")
        if i % 1000 == 0:
            out(f"{i} / {len(todo)} 件")
    result = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "new": counts["new"],
        "changed": counts["changed"],
        "same": counts["same"],
        "failed": len(failed),
    }
    if not failed:
        with replacing(root / RECORD) as f:
            json.dump(result, f, indent=2)
    return result


def verify(root: Path, to: Path) -> Tuple[int, List[Path]]:
    """写したファイルの中身を比べる。(比べた数, 違うファイル)

    写した後に変わって、まだ写し直していない物は数えない。
    """

    def digest(path: Path) -> str:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    checked, broken = 0, []
    for path, relative in _files(root):
        copy = to / relative
        if _state(path, copy) != "same":
            continue
        checked += 1
        # DB の写しは、中身が同じでもバイトの並びが違うので、壊れていないかだけを見る
        same = _is_sound(copy) if _is_database(path) else digest(path) == digest(copy)
        if not same:
            broken.append(relative)
    return checked, broken


def restore(to: Path, into: Path) -> int:
    """バックアップを、空のフォルダか新しいフォルダへ戻す"""
    if into.exists() and any(into.iterdir()):
        raise BackupError("戻す先に、もうファイルがあります。空のフォルダを選んでください。")
    count = 0
    for path, relative in _files(to):
        if path.name.endswith(".prev"):
            continue
        (into / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, into / relative)
        count += 1
    return count


def read_record(python_dir: Path) -> Optional[Dict]:
    """最後のバックアップの記録。なければ None"""
    try:
        return json.loads((python_dir / "data" / "backup.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="走行データ、モデル、会話の記憶のバックアップ")
    parser.add_argument("--to", help="バックアップ先（省くと「設定」の値）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="写さずに、数だけを見る")
    mode.add_argument("--verify", action="store_true", help="写したファイルの中身を比べる")
    mode.add_argument("--restore_to", help="バックアップを、このフォルダへ戻す")
    args = parser.parse_args(argv)
    local_settings.load()
    try:
        to, note = check_destination(args.to or os.environ.get("PICARX_BACKUP_DIR"))
        if note:
            print(f"注意: {note}")
        if args.restore_to:
            count = restore(to, Path(args.restore_to))
            print(f"✓ {count:,} 件を戻しました")
            return 0
        if args.verify:
            checked, broken = verify(REPO, to)
            for relative in broken:
                print(f"中身が違います: {relative.as_posix()}")
            print(f"{'✗' if broken else '✓'} {checked:,} 件を比べ、違うものは {len(broken)} 件です")
            return 1 if broken else 0
        if args.check:
            counts, _ = survey(REPO, to)
            print(
                f"まだ写していないファイル {counts['new']:,} 件、写した後に変わったファイル "
                f"{counts['changed']:,} 件、写してあるファイル {counts['same']:,} 件"
            )
            return 0
        result = back_up(REPO, to)
    except (BackupError, OSError) as error:
        print(f"✗ {error}")
        return 1
    done = result["new"] + result["changed"] - result["failed"]
    print(
        f"{'✗' if result['failed'] else '✓'} {done:,} 件を写しました"
        f"（変わっていない {result['same']:,} 件、写せなかった {result['failed']:,} 件）"
    )
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
