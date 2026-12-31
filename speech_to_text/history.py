"""Saved transcripts, in a SQLite file on this computer."""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from speech_to_text.engines import Segment

_TABLE = """
CREATE TABLE IF NOT EXISTS transcripts (
    id INTEGER PRIMARY KEY,
    created TEXT NOT NULL,
    title TEXT NOT NULL,
    language TEXT NOT NULL,
    segments TEXT NOT NULL
)
"""


@dataclass(frozen=True)
class Entry:
    id: int
    created: datetime
    title: str
    language: str


class History:
    def __init__(self, path: Path) -> None:
        self._path = path

    def save(self, segments: Iterable[Segment], language: str, title: str = "") -> int:
        segments = list(segments)
        title = title.strip() or _title(segments)
        data = json.dumps([asdict(segment) for segment in segments], ensure_ascii=False)
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO transcripts (created, title, language, segments) VALUES (?, ?, ?, ?)",
                (now, title, language, data),
            )
            return cursor.lastrowid

    def entries(self) -> list[Entry]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, created, title, language FROM transcripts ORDER BY id DESC"
            ).fetchall()
        return [Entry(id, datetime.fromisoformat(when), *rest) for id, when, *rest in rows]

    def load(self, id: int) -> list[Segment]:
        with self._connect() as db:
            row = db.execute("SELECT segments FROM transcripts WHERE id = ?", (id,)).fetchone()
        return [Segment(**segment) for segment in json.loads(row[0])] if row else []

    def delete(self, id: int) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM transcripts WHERE id = ?", (id,))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self._path)
        try:
            with db:  # Commits, or rolls back on an error.
                db.execute(_TABLE)
                yield db
        finally:
            db.close()


def _title(segments: list[Segment]) -> str:
    words = " ".join(segment.text for segment in segments).split()
    return " ".join(words[:8]) + (" …" if len(words) > 8 else "")
