"""Vector store: chunks and vectors in one SQLite file, similarity with numpy."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from assistant.search.base import Passage
from assistant.search.filters import EMPLOYEE, PUBLIC, DocumentMetadata, Filters

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    path TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    language TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    role TEXT NOT NULL,
    year_start INTEGER,
    year_end INTEGER
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL REFERENCES documents (path) ON DELETE CASCADE,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
"""


@dataclass(frozen=True)
class NewChunk:
    section: str
    text: str
    vector: list[float]


@dataclass(frozen=True)
class IndexedDocument:
    path: str
    title: str
    language: str
    embedding_model: str
    fingerprint: str  # changes when the document must be embedded again
    chunks: list[NewChunk]
    metadata: DocumentMetadata = PUBLIC


class VectorStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One connection for each operation, because requests run in different threads."""
        connection = sqlite3.connect(self._path)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:  # commit, or roll back after an error
                yield connection
        finally:
            connection.close()

    def fingerprints(self) -> dict[str, str]:
        with self._connect() as connection:
            return dict(connection.execute("SELECT path, fingerprint FROM documents"))

    def count_chunks(self, embedding_model: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM chunks JOIN documents USING (path) WHERE embedding_model = ?",
                (embedding_model,),
            ).fetchone()
        return row[0]

    def replace_document(self, document: IndexedDocument) -> None:
        metadata = document.metadata
        with self._connect() as connection:
            connection.execute("DELETE FROM documents WHERE path = ?", (document.path,))
            connection.execute(
                "INSERT INTO documents (path, title, language, embedding_model, fingerprint,"
                " role, year_start, year_end) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    document.path,
                    document.title,
                    document.language,
                    document.embedding_model,
                    document.fingerprint,
                    metadata.role,
                    metadata.year_start,
                    metadata.year_end,
                ),
            )
            connection.executemany(
                "INSERT INTO chunks (path, section, text, embedding) VALUES (?, ?, ?, ?)",
                [
                    (
                        document.path,
                        chunk.section,
                        chunk.text,
                        np.asarray(chunk.vector, dtype=np.float32).tobytes(),
                    )
                    for chunk in document.chunks
                ],
            )

    def delete_document(self, path: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM documents WHERE path = ?", (path,))

    def search(
        self,
        vector: list[float],
        embedding_model: str,
        limit: int,
        min_score: float,
        language: str | None = None,
        filters: Filters = EMPLOYEE,
    ) -> list[Passage]:
        """Return the most similar chunks that the role may read, in one language or in all of them."""
        # shortcut: reads all vectors for each search, use a vector index above about 50,000 chunks
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, path, title, section, language, text, embedding"
                " FROM chunks JOIN documents USING (path)"
                " WHERE embedding_model = :model AND (:language IS NULL OR language = :language)"
                " AND (:role = 'manager' OR role = 'employee')"
                # A document without years matches every year.
                " AND (:year_start IS NULL OR year_end IS NULL OR year_end >= :year_start)"
                " AND (:year_end IS NULL OR year_start IS NULL OR year_start <= :year_end)"
                " ORDER BY id",
                {
                    "model": embedding_model,
                    "language": language,
                    "role": filters.role,
                    "year_start": filters.year_start,
                    "year_end": filters.year_end,
                },
            ).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(row[-1] for row in rows), dtype=np.float32).reshape(len(rows), -1)
        scores = matrix @ np.asarray(vector, dtype=np.float32)
        best = np.argsort(-scores, kind="stable")[:limit]
        return [Passage(*rows[i][:-1], score=float(scores[i])) for i in best if scores[i] >= min_score]
