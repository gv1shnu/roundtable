"""Chats and settings kept on disk, so they are still there after a restart.

Everything is plain JSON under one folder (~/.roundtable/desktop for the app):
settings.json, and one file per chat in chats/.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_CHAT_ID = re.compile(r"[0-9a-f]{32}")
TITLE_LENGTH = 60


def _read(path: Path) -> dict[str, Any]:
    """The file's contents, or {} if it is missing or damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict[str, Any]) -> None:
    """Replace the file in one step, so quitting mid-write can't damage it."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(part, path)


def _title(turns: list[dict]) -> str:
    text = " ".join(turns[0]["content"].split()) if turns else ""
    return text if len(text) <= TITLE_LENGTH else text[: TITLE_LENGTH - 1].rstrip() + "…"


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._chats_dir = self.root / "chats"
        self._chats_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # id -> {id, title, updated}, read once so listing never rereads every chat
        self._index: dict[str, dict] = {}
        for path in self._chats_dir.glob("*.json"):
            chat = self.load_chat(path.stem)
            if chat:
                self._index[path.stem] = self._summary(chat)

    @staticmethod
    def _summary(chat: dict) -> dict:
        return {"id": chat["id"], "title": chat["title"], "updated": chat["updated"]}

    def settings(self) -> dict[str, Any]:
        with self._lock:
            return _read(self.root / "settings.json")

    def save_settings(self, settings: dict[str, Any]) -> None:
        with self._lock:
            _write(self.root / "settings.json", settings)

    def chats(self) -> list[dict]:
        """Newest first."""
        with self._lock:
            return sorted(self._index.values(), key=lambda c: c["updated"], reverse=True)

    def load_chat(self, chat_id: str) -> dict[str, Any] | None:
        # The id comes from a URL: never let it name a file outside the folder.
        if not _CHAT_ID.fullmatch(chat_id):
            return None
        chat = _read(self._chats_dir / f"{chat_id}.json")
        turns = chat.get("turns")
        if not isinstance(turns, list) or not all(
            isinstance(t, dict) and isinstance(t.get("speaker"), str) and isinstance(t.get("content"), str)
            for t in turns
        ):
            return None
        return {"id": chat_id, "title": str(chat.get("title", "")),
                "updated": float(chat.get("updated") or 0), "turns": turns}

    def save_chat(self, chat_id: str | None, turns: list[dict]) -> str:
        """Write the chat and return its id (a new one if `chat_id` is None)."""
        with self._lock:
            chat_id = chat_id or uuid.uuid4().hex
            old = self.load_chat(chat_id)
            if old and old["turns"] == turns:
                return chat_id  # nothing new, so keep its place in the list
            chat = {"id": chat_id, "title": _title(turns), "updated": time.time(), "turns": turns}
            _write(self._chats_dir / f"{chat_id}.json", chat)
            self._index[chat_id] = self._summary(chat)
            return chat_id

    def delete_chat(self, chat_id: str) -> bool:
        with self._lock:
            if chat_id not in self._index:
                return False
            (self._chats_dir / f"{chat_id}.json").unlink(missing_ok=True)
            del self._index[chat_id]
            return True
