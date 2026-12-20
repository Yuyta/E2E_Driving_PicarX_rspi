"""統合チャットの履歴。会話ごとに data/chats/<id>.json へ残す（Git に入らない、この PC の中だけ）。

ロボットとの会話の記憶 DB とは別にする。会話の AI を読み込まないよう、標準ライブラリだけを使う。
1つの回は {"at", "question", "reply"}。reply は画面へ返したものと同じ形。
"""

import json
import os
import re
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

CHAT_ID = re.compile(r"[A-Za-z0-9-]{8,64}")
TITLE_CHARS = 40


_last: Optional[datetime] = None
_clock = threading.Lock()


def now() -> str:
    """聞いた時刻。同じミリ秒に2つ聞いても、後の方を必ず後にする（並べ替えで前後しない。
    CI で一覧の順が入れ替わった）"""
    global _last
    with _clock:
        at = datetime.now().astimezone()
        at = at.replace(microsecond=at.microsecond // 1000 * 1000)
        if _last is not None and at <= _last:
            at = _last + timedelta(milliseconds=1)
        _last = at
    return at.isoformat(timespec="milliseconds")


def messages(chat: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OperatorChat.ask に渡す形の、これまでのやり取り。

    答えられなかった回と、画面を開くボタンだけの回（決まった文）は入れない。PC の中の AI が、
    前の回の「理由を書いてから、保存を押してください」を次の答えに混ぜた（2026-12-18）
    """
    result: List[Dict[str, Any]] = []
    for turn in chat["turns"] if chat else ():
        reply = turn["reply"]
        if reply["kind"] not in ("error", "proposal"):
            local_only = bool(reply.get("local_only"))
            result.append({"role": "user", "text": turn["question"], "local_only": local_only})
            result.append({"role": "assistant", "text": reply["answer"], "local_only": local_only})
    return result


class ChatHistory:
    def __init__(self, folder: Path):
        self._folder = Path(folder)
        self._lock = threading.Lock()
        self._deleted: set = set()

    def _path(self, chat_id: str) -> Path:
        if not isinstance(chat_id, str) or not CHAT_ID.fullmatch(chat_id):
            raise ValueError("チャットの id が正しくありません")
        return self._folder / f"{chat_id}.json"

    @staticmethod
    def _read(path: Path) -> Optional[Dict[str, Any]]:
        """壊れたファイルは、ないものとして扱う（ほかの履歴は見られるようにする）"""
        try:
            chat = json.loads(path.read_text(encoding="utf-8"))
            return chat if chat["turns"] and chat["turns"][-1]["reply"]["kind"] else None
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None

    def get(self, chat_id: str) -> Optional[Dict[str, Any]]:
        return self._read(self._path(chat_id))

    def list(self) -> List[Dict[str, Any]]:
        """新しい順の一覧。題は最初の質問"""
        chats = []
        for path in self._folder.glob("*.json"):
            chat = self._read(path)
            if chat and CHAT_ID.fullmatch(path.stem):
                turns = chat["turns"]
                chats.append(
                    {
                        "id": path.stem,
                        "title": turns[0]["question"][:TITLE_CHARS],
                        "updated_at": turns[-1]["at"],
                        "turns": len(turns),
                    }
                )
        return sorted(chats, key=lambda chat: chat["updated_at"], reverse=True)

    def add(self, chat_id: str, at: str, question: str, reply: Dict[str, Any]) -> None:
        """1回分を足す。答えを待つ間に次を送れるので、聞いた順に並べ直す"""
        path = self._path(chat_id)
        with self._lock:
            if chat_id in self._deleted:  # 答えを待っている間に消された
                return
            chat = self._read(path) or {"turns": []}
            chat["turns"].append({"at": at, "question": question, "reply": reply})
            chat["turns"].sort(key=lambda turn: turn["at"])
            self._folder.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(chat, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(temporary, path)

    def delete(self, chat_id: str) -> None:
        path = self._path(chat_id)
        with self._lock:
            self._deleted.add(chat_id)
            path.unlink(missing_ok=True)
