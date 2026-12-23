"""MLOps の全体像（モデル、データ、評価、配置、走行）。Control Center の概要の元"""

import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src import backup
from src.e2e.registry import lineage
from src.facts.attention import attention

MAX_AGE_SEC = 3.0


class Overview:
    """全体像を読む。続けて聞かれた時にファイルを読み直さないよう、短い間だけ覚えておく"""

    def __init__(self, base: Path = Path("."), max_age: float = MAX_AGE_SEC):
        self.base = Path(base)
        self._max_age = max_age
        self._cache: Tuple[float, Optional[Dict[str, Any]]] = (0.0, None)
        self._lock = threading.Lock()

    def read(self, fresh: bool = False) -> Dict[str, Any]:
        with self._lock:
            at, cached = self._cache
            if cached is not None and not fresh and time.monotonic() - at < self._max_age:
                return cached
            catalog = lineage.default_catalog(self.base)
            catalog["backup"] = backup.read_record(self.base)
            catalog["alerts"] = attention(catalog)
            self._cache = (time.monotonic(), catalog)
            return catalog

    def forget(self) -> None:
        """記録を変えた後に呼ぶ。次の read で読み直す"""
        self._cache = (0.0, None)
