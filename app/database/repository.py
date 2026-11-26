import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from app.core.models import DocumentDetail, DocumentFragment, DocumentSummary, IngestResult
from app.embeddings import schema as embedding_schema
from app.documents.parser import extract_fragments
from app.search import index as search_index

PARSER_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    directorate TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    fragment_count INTEGER NOT NULL CHECK (fragment_count > 0),
    parser_version INTEGER NOT NULL,
    UNIQUE (directorate, filename)
);
CREATE TABLE IF NOT EXISTS fragments (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    sections TEXT NOT NULL,
    clause_number TEXT,
    heading TEXT,
    location TEXT NOT NULL,
    list_level INTEGER,
    marker TEXT,
    UNIQUE (document_id, ordinal)
);
CREATE TABLE IF NOT EXISTS indexing_runs (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    sha256 TEXT NOT NULL,
    parser_version INTEGER NOT NULL,
    fragment_count INTEGER NOT NULL,
    result TEXT NOT NULL CHECK (result IN ('indexed', 'unchanged')),
    indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS indexing_runs_document_id ON indexing_runs(document_id);
"""


def stable_id(*parts: str) -> str:
    return str(uuid5(NAMESPACE_URL, json.dumps(parts, ensure_ascii=False)))


def fragment_values(document_id, ordinal, fragment):
    return (
        stable_id(document_id, fragment.anchor), document_id, ordinal, fragment.kind,
        fragment.text, json.dumps([section.model_dump() for section in fragment.sections], ensure_ascii=False),
        fragment.clause_number, fragment.heading, fragment.location, fragment.list_level, fragment.marker,
    )


class Repository:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self, *, existing: bool = False):
        if existing:
            connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=rw", uri=True)
        else:
            connection = sqlite3.connect(self.path)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            search_index.configure(connection)
            connection.create_function("embedding_text_hash", 1, embedding_schema.text_hash, deterministic=True)
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            connection.executescript(SCHEMA)
            search_index.initialize(connection)
            connection.executescript(embedding_schema.SCHEMA)

    def check(self):
        with self.connection() as connection:
            connection.execute("SELECT 1 FROM documents LIMIT 1").fetchone()

    def list_documents(self):
        with self.connection() as connection:
            rows = connection.execute("SELECT * FROM documents ORDER BY directorate, filename").fetchall()
        return [DocumentSummary.model_validate(dict(row)) for row in rows]

    def get_document(self, document_id):
        with self.connection() as connection:
            connection.execute("BEGIN")
            row = connection.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
            if row is None:
                return None
            fragments = connection.execute(
                "SELECT * FROM fragments WHERE document_id = ? ORDER BY ordinal", (document_id,)
            ).fetchall()
        return DocumentDetail(
            **dict(row),
            fragments=[
                DocumentFragment(**{
                    **dict(fragment), "sections": json.loads(fragment["sections"]),
                    "source_url": f"/api/documents/{document_id}",
                })
                for fragment in fragments
            ],
        )

    def ingest(self, filename: str, directorate: str, content: bytes) -> IngestResult:
        sha256 = hashlib.sha256(content).hexdigest()
        document_id = stable_id("corporate-document", directorate, filename)
        fragments = extract_fragments(content)
        count = len(fragments)
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT id, sha256, parser_version FROM documents WHERE directorate = ? AND filename = ?",
                (directorate, filename),
            ).fetchone()
            if existing is not None:
                document_id = existing["id"]
            elif connection.execute("SELECT 1 FROM documents WHERE id = ?", (document_id,)).fetchone():
                # A metadata correction can leave the original deterministic ID occupied.
                document_id = str(uuid4())
            result = "indexed"
            if existing is not None and (existing["sha256"], existing["parser_version"]) == (sha256, PARSER_VERSION):
                result = "unchanged"
            else:
                connection.execute(
                    """
                    INSERT INTO documents (id, filename, directorate, sha256, fragment_count, parser_version)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        sha256 = excluded.sha256, fragment_count = excluded.fragment_count,
                        parser_version = excluded.parser_version
                    """,
                    (document_id, filename, directorate, sha256, count, PARSER_VERSION),
                )
                if existing is not None:
                    embedding_schema.preserve_current(connection, document_id)
                connection.execute("DELETE FROM fragments WHERE document_id = ?", (document_id,))
                connection.executemany(
                    """
                    INSERT INTO fragments (id, document_id, ordinal, kind, text, sections, clause_number,
                                           heading, location, list_level, marker)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (fragment_values(document_id, ordinal, fragment) for ordinal, fragment in enumerate(fragments)),
                )
                if existing is not None:
                    embedding_schema.restore_current(connection)
            cursor = connection.execute(
                """
                INSERT INTO indexing_runs (document_id, sha256, parser_version, fragment_count, result)
                VALUES (?, ?, ?, ?, ?)
                """,
                (document_id, sha256, PARSER_VERSION, count, result),
            )
        return IngestResult(
            id=document_id, filename=filename, directorate=directorate, sha256=sha256,
            fragment_count=count, result=result, indexing_run_id=cursor.lastrowid,
        )
