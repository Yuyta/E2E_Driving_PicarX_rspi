"""ファイルを、書きかけを残さずに置き換える"""

import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator, Union

RETRIES = 40
RETRY_SEC = 0.025


@contextmanager
def replacing(path: Union[str, Path], mode: str = "w") -> Iterator[IO]:
    """一時ファイルに書き、書き終えてから `path` へ置き換える。途中で失敗したら前の中身が残る

    Windows では、ほかのプログラムが `path` か一時ファイルを開いている間は置き換えられない。
    ふつうはすぐ空くので、1秒まで待ってやり直す。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # フォルダを `*.json` などで読む側に拾われないよう、拡張子を変える
    working = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(working, mode, encoding=None if "b" in mode else "utf-8") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        for left in reversed(range(RETRIES)):
            try:
                os.replace(working, path)
                break
            except PermissionError:
                if not left:
                    raise
                time.sleep(RETRY_SEC)
    except BaseException:
        working.unlink(missing_ok=True)
        raise
