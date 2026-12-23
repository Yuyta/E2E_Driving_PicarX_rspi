"""バックアップ（src/backup.py）と、取り忘れの知らせ（facts/attention.py）"""

import os
import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from src import backup
from src.facts.attention import attention


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    session = root / "python/data/raw/s1"
    session.mkdir(parents=True)
    (session / "a.jpg").write_bytes(b"picture")
    (root / "python/models/v1").mkdir(parents=True)
    (root / "python/models/v1/model.onnx").write_bytes(b"weights")
    (root / "python/.env").write_text("KEY=secret", encoding="utf-8")
    return root


def quiet(*_):
    pass


def test_only_new_and_changed_files_are_copied_and_nothing_is_removed(repo, tmp_path):
    to = tmp_path / "disk"
    first = backup.back_up(repo, to, quiet)
    assert (first["new"], first["changed"], first["failed"]) == (2, 0, 0)
    assert (to / "python/data/raw/s1/a.jpg").read_bytes() == b"picture"
    assert not (to / "python/.env").exists()  # API キーは写さない
    assert backup.read_record(repo / "python") == first

    # 記録のファイル自身は、次のバックアップの「変わったファイル」に数えない
    again = backup.back_up(repo, to, quiet)
    assert (again["new"], again["changed"], again["same"]) == (0, 0, 2)

    picture = repo / "python/data/raw/s1/a.jpg"
    model = repo / "python/models/v1/model.onnx"
    model.write_bytes(b"new weights")
    os.utime(model, (model.stat().st_mtime + 10,) * 2)
    picture.unlink()
    third = backup.back_up(repo, to, quiet)
    assert (third["new"], third["changed"]) == (0, 1)
    assert (to / "python/models/v1/model.onnx").read_bytes() == b"new weights"
    assert (to / "python/data/raw/s1/a.jpg").exists()  # 元が消えても、写しは残る


def test_the_memory_is_copied_while_a_window_is_using_it(repo, tmp_path):
    to, path = tmp_path / "disk", repo / "python/data/memory/memory.db"
    path.parent.mkdir()
    copy = to / "python/data/memory/memory.db"

    def said(database):
        with closing(sqlite3.connect(database)) as db:
            return [row[0] for row in db.execute("SELECT text FROM said")]

    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE said (text)")
        db.execute("INSERT INTO said VALUES ('1つ目')")
        db.commit()
        assert backup.back_up(repo, to, quiet)["failed"] == 0
        assert said(copy) == ["1つ目"]

        # 新しい書き込みは、しばらく memory.db ではなく -wal のファイルだけにある
        db.execute("INSERT INTO said VALUES ('2つ目')")
        db.commit()
        wal = path.with_name("memory.db-wal")
        os.utime(wal, (wal.stat().st_mtime + 10,) * 2)
        assert backup.back_up(repo, to, quiet)["changed"] == 1
    assert said(copy) == ["1つ目", "2つ目"]
    assert said(copy.with_name("memory.db.prev")) == ["1つ目"]  # 1つ前の写しも残る


def test_a_failed_backup_is_not_recorded_as_done(repo, tmp_path, monkeypatch):
    def full(path, part):
        raise OSError("ディスクの空きがありません")

    monkeypatch.setattr(backup.shutil, "copy2", full)
    lines = []
    result = backup.back_up(repo, tmp_path / "disk", lines.append)
    assert result["failed"] == 2 and "空きがありません" in lines[0]
    assert backup.read_record(repo / "python") is None


def test_verify_finds_a_damaged_copy_and_restore_brings_files_back(repo, tmp_path):
    to = tmp_path / "disk"
    backup.back_up(repo, to, quiet)
    assert backup.verify(repo, to) == (2, [])

    back = tmp_path / "back"
    assert backup.restore(to, back) == 2
    assert (back / "python/models/v1/model.onnx").read_bytes() == b"weights"
    with pytest.raises(backup.BackupError, match="もうファイルがあります"):
        backup.restore(to, back)

    copy = to / "python/data/raw/s1/a.jpg"
    times = copy.stat()
    copy.write_bytes(b"broken!")
    os.utime(copy, (times.st_atime, times.st_mtime))
    checked, broken = backup.verify(repo, to)
    assert checked == 2 and [path.name for path in broken] == ["a.jpg"]


def test_destinations_that_do_not_protect_the_data_are_refused(repo, tmp_path, monkeypatch):
    with pytest.raises(backup.BackupError, match="決まっていません"):
        backup.check_destination("", repo)
    with pytest.raises(backup.BackupError, match="リポジトリの中"):
        backup.check_destination(str(repo / "python/copy"), repo)
    monkeypatch.setenv("OneDrive", str(tmp_path / "cloud"))
    for cloud in (tmp_path / "cloud/PiCarX", tmp_path / "Dropbox/PiCarX"):
        with pytest.raises(backup.BackupError, match="PC の外へ出る"):
            backup.check_destination(str(cloud), repo)
    path, note = backup.check_destination(str(tmp_path / "disk"), repo)
    assert path == (tmp_path / "disk").resolve()
    assert (note is not None) == (os.name == "nt")  # 同じドライブ


def test_the_overview_says_when_a_backup_is_needed():
    now = datetime(2026, 12, 23, 23, 0)
    summary = {
        "incomplete_sessions": [],
        "unused_sessions": [],
        "body_error": None,
        "deployed": {"version": None},
        "last_pi_run": None,
    }
    catalog = {"models": [], "bodies": [{}], "summary": summary}
    assert attention(catalog, now) == []  # 失う物がまだない

    catalog["runs"] = [{"started_at": "2026-12-20T10:00:00+0900"}]
    (never,) = attention(catalog, now)
    assert never["level"] == "warn" and "記録がありません" in never["text"]
    assert never["href"] == "#/tools?find=バックアップ"

    catalog["backup"] = {"at": "2026-12-18T10:00:00+0900"}
    (grown,) = attention(catalog, now)
    assert "増えています" in grown["text"]
    assert grown["details"] == ["増えた物: 走行 1 件", "最後のバックアップは 2026/12/18（5 日前）"]

    catalog["backup"] = {"at": "2026-12-21T10:00:00+0900"}
    assert attention(catalog, now) == []
    (old,) = attention(catalog, datetime(2027, 1, 25))
    assert old["level"] == "info" and "日がたちました" in old["text"]
