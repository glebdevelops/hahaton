"""Correct the directorate of one existing document without reimporting it."""

import argparse
import hashlib
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings
from app.database.repository import Repository

FILENAME = "Проектная деятельность Дирекции ИБ.docx"
CURRENT_DIRECTORATE = "string"
CORRECT_DIRECTORATE = "Дирекция ИБ"


class CorrectionError(Exception):
    pass


@dataclass(frozen=True)
class TableSnapshot:
    count: int
    sha256: str


@dataclass(frozen=True)
class DocumentSnapshot:
    fragments: TableSnapshot
    embeddings: TableSnapshot
    indexing_runs: TableSnapshot


def snapshot_rows(rows: sqlite3.Cursor) -> TableSnapshot:
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        encoded = json.dumps(
            tuple(row), ensure_ascii=False, separators=(",", ":"), default=bytes.hex,
        ).encode("utf-8")
        digest.update(encoded + b"\n")
        count += 1
    return TableSnapshot(count, digest.hexdigest())


def snapshot(connection: sqlite3.Connection, document_id: str) -> DocumentSnapshot:
    return DocumentSnapshot(
        fragments=snapshot_rows(connection.execute(
            "SELECT rowid, * FROM fragments WHERE document_id = ? ORDER BY id", (document_id,),
        )),
        embeddings=snapshot_rows(connection.execute(
            """SELECT rowid, * FROM fragment_embeddings
               WHERE document_id = ? ORDER BY fragment_id, model""", (document_id,),
        )),
        indexing_runs=snapshot_rows(connection.execute(
            "SELECT * FROM indexing_runs WHERE document_id = ? ORDER BY id", (document_id,),
        )),
    )


def authorize_correction(action, table, column, database, source):
    if action in {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE}:
        if table in {"fragments", "fragment_embeddings", "indexing_runs"}:
            return sqlite3.SQLITE_DENY
        if table == "documents" and (action, column, source) != (sqlite3.SQLITE_UPDATE, "directorate", None):
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def correct_directorate(repository: Repository) -> dict:
    with repository.connection(existing=True) as connection:
        connection.execute("BEGIN IMMEDIATE")
        matches = connection.execute(
            "SELECT * FROM documents WHERE filename = ? AND directorate = ? LIMIT 2",
            (FILENAME, CURRENT_DIRECTORATE),
        ).fetchall()
        if len(matches) != 1:
            count = "at least 2" if matches else "0"
            raise CorrectionError(f"Expected exactly one document with the original directorate; found {count}.")
        before_document = dict(matches[0])
        document_id = before_document["id"]
        if connection.execute(
            "SELECT 1 FROM documents WHERE filename = ? AND directorate = ? LIMIT 1",
            (FILENAME, CORRECT_DIRECTORATE),
        ).fetchone():
            raise CorrectionError("A document with this filename already exists in the destination directorate.")

        before = snapshot(connection, document_id)
        connection.set_authorizer(authorize_correction)
        updated = connection.execute(
            "UPDATE documents SET directorate = ? WHERE id = ? AND filename = ? AND directorate = ?",
            (CORRECT_DIRECTORATE, document_id, FILENAME, CURRENT_DIRECTORATE),
        )
        after_document = connection.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        expected = before_document | {"directorate": CORRECT_DIRECTORATE}
        if updated.rowcount != 1 or after_document is None or dict(after_document) != expected:
            raise CorrectionError("Document verification failed. The correction was rolled back.")
        after = snapshot(connection, document_id)
        if after != before:
            raise CorrectionError("Fragments, embeddings or indexing runs changed. The correction was rolled back.")

    return {
        "document_id": document_id,
        "filename": FILENAME,
        "directorate_before": CURRENT_DIRECTORATE,
        "directorate_after": CORRECT_DIRECTORATE,
        "document_sha256": before_document["sha256"],
        "fragment_count": after.fragments.count,
        "embedding_count": after.embeddings.count,
        "embeddings_sha256_before": before.embeddings.sha256,
        "embeddings_sha256_after": after.embeddings.sha256,
        "verified_unchanged": ["fragments", "fragment_embeddings", "indexing_runs"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, help="Existing SQLite file (default: AGENT_DATABASE_PATH)")
    args = parser.parse_args()
    database = args.database if args.database is not None else Settings().database_path
    try:
        report = correct_directorate(Repository(database))
    except (CorrectionError, sqlite3.Error) as exc:
        print(f"Correction failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
