"""書きかけを残さず、ほかのプログラムが少しの間ファイルを開いていても置き換える"""

import os

import pytest

from src import files
from src.files import replacing


def names(folder):
    return [p.name for p in folder.iterdir()]


def busy(monkeypatch, times):
    """最初の `times` 回は、ほかのプログラムが開いている時と同じ失敗をする"""
    real, calls = os.replace, []

    def replace(src, dst):
        calls.append(dst)
        if len(calls) <= times:
            raise PermissionError(13, "アクセスが拒否されました")
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(files, "RETRY_SEC", 0)
    return calls


def test_text_and_bytes_are_written_into_a_new_folder(tmp_path):
    with replacing(tmp_path / "new" / "a.json") as f:
        f.write("部屋")
    with replacing(str(tmp_path / "new" / "a.npz"), "wb") as f:
        f.write(b"\x00\x01")
    assert (tmp_path / "new" / "a.json").read_text(encoding="utf-8") == "部屋"
    assert (tmp_path / "new" / "a.npz").read_bytes() == b"\x00\x01"
    assert sorted(names(tmp_path / "new")) == ["a.json", "a.npz"]


def test_it_waits_while_another_program_reads_the_file(tmp_path, monkeypatch):
    calls = busy(monkeypatch, times=3)
    with replacing(tmp_path / "a.json") as f:
        f.write("新しい")
    assert len(calls) == 4
    assert (tmp_path / "a.json").read_text(encoding="utf-8") == "新しい"


def test_the_old_file_stays_when_the_file_is_never_free(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    path.write_text("前", encoding="utf-8")
    calls = busy(monkeypatch, times=10**6)
    with pytest.raises(PermissionError):
        with replacing(path) as f:
            f.write("新しい")
    assert len(calls) == files.RETRIES
    assert path.read_text(encoding="utf-8") == "前" and names(tmp_path) == ["a.json"]


def test_a_failure_while_writing_leaves_nothing_behind(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("前", encoding="utf-8")
    with pytest.raises(ValueError):
        with replacing(path) as f:
            f.write("途中")
            raise ValueError
    assert path.read_text(encoding="utf-8") == "前" and names(tmp_path) == ["a.json"]


def test_the_unfinished_file_is_not_seen_as_data(tmp_path):
    with replacing(tmp_path / "a.json") as f:
        f.write("途中")
        assert list(tmp_path.glob("*.json")) == []
