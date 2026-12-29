from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone

import numpy as np

from .engine import EMBEDDING_SIZE

_SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    consent_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    vector BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS embeddings_person ON embeddings(person_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    """Keeps people and their embeddings. Photos are never stored, only the 128-number vectors."""

    def __init__(self, path: str):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def add_person(self, name: str, vector: np.ndarray) -> str:
        person_id = str(uuid.uuid4())
        with self._lock, self._db:
            self._db.execute("INSERT INTO people VALUES (?, ?, ?, ?)", (person_id, name, _now(), _now()))
            self._insert_vector(person_id, vector)
        return person_id

    def add_photo(self, person_id: str, vector: np.ndarray) -> None:
        with self._lock, self._db:
            self._insert_vector(person_id, vector)

    def _insert_vector(self, person_id: str, vector: np.ndarray) -> None:
        self._db.execute("INSERT INTO embeddings (person_id, vector, created_at) VALUES (?, ?, ?)",
                         (person_id, vector.astype(np.float32).tobytes(), _now()))

    def person(self, person_id: str) -> dict | None:
        row = self._db.execute(
            "SELECT p.id, p.name, p.consent_at, (SELECT count(*) FROM embeddings e WHERE e.person_id = p.id) "
            "FROM people p WHERE p.id = ?", (person_id,)).fetchone()
        return None if row is None else {"id": row[0], "name": row[1], "consentAt": row[2], "photos": row[3]}

    def people(self) -> list[dict]:
        rows = self._db.execute(
            "SELECT p.id, p.name, p.consent_at, (SELECT count(*) FROM embeddings e WHERE e.person_id = p.id) "
            "FROM people p ORDER BY p.created_at").fetchall()
        return [{"id": r[0], "name": r[1], "consentAt": r[2], "photos": r[3]} for r in rows]

    def vectors(self, person_id: str | None = None) -> list[tuple[str, str, np.ndarray]]:
        sql = "SELECT p.id, p.name, e.vector FROM embeddings e JOIN people p ON p.id = e.person_id"
        args: tuple = ()
        if person_id is not None:
            sql += " WHERE p.id = ?"
            args = (person_id,)
        out = []
        for pid, name, blob in self._db.execute(sql, args).fetchall():
            vector = np.frombuffer(blob, dtype=np.float32)
            if vector.shape == (EMBEDDING_SIZE,):
                out.append((pid, name, vector))
        return out

    def delete_person(self, person_id: str) -> bool:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM people WHERE id = ?", (person_id,)).rowcount > 0

    def close(self) -> None:
        self._db.close()
