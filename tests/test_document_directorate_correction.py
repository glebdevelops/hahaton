import sqlite3

import pytest

from app.database.fix_document_directorate import (
    CORRECT_DIRECTORATE,
    CURRENT_DIRECTORATE,
    FILENAME,
    CorrectionError,
    correct_directorate,
)
from app.database.repository import Repository
from app.embeddings.schema import text_hash
from app.embeddings.vectors import pack
from app.search.models import SearchRequest
from app.search.service import FullTextSearch

OTHER_FILENAME = "Вымышленный учебный регламент.docx"


@pytest.fixture
def repository(tmp_path):
    result = Repository(tmp_path / "synthetic.sqlite3")
    result.initialize()
    return result


def rows(repository, table):
    with repository.connection() as connection:
        return [tuple(row) for row in connection.execute(f"SELECT rowid, * FROM {table} ORDER BY rowid")]


def test_changes_only_directorate_and_keeps_search_consistent(repository, synthetic_docx):
    content = synthetic_docx().read_bytes()
    target = repository.ingest(FILENAME, CURRENT_DIRECTORATE, content)
    other = repository.ingest(OTHER_FILENAME, CURRENT_DIRECTORATE, content)
    fragments = rows(repository, "fragments")
    runs = rows(repository, "indexing_runs")
    keys = rows(repository, "search_fragment_keys")
    search = FullTextSearch(repository)
    assert search.search(SearchRequest(query='"string"', document_id=target.id))

    report = correct_directorate(repository)

    before = target.model_dump(include={"id", "filename", "directorate", "sha256", "fragment_count"})
    after = repository.get_document(target.id).model_dump(include=set(before))
    assert after == before | {"directorate": CORRECT_DIRECTORATE}
    assert repository.get_document(other.id).directorate == CURRENT_DIRECTORATE
    assert report["fragment_count"] == target.fragment_count
    assert report["embedding_count"] == 0
    assert rows(repository, "fragments") == fragments
    assert rows(repository, "indexing_runs") == runs
    assert rows(repository, "search_fragment_keys") == keys
    assert not search.search(SearchRequest(query='"string"', document_id=target.id))
    assert search.search(SearchRequest(query='"дирекция иб"', document_id=target.id))
    assert not search.search(SearchRequest(query="подпункт", directorate=CURRENT_DIRECTORATE, document_id=target.id))


def test_rejects_missing_exact_match(repository, synthetic_docx):
    repository.ingest(FILENAME, CORRECT_DIRECTORATE, synthetic_docx().read_bytes())
    repository.ingest(OTHER_FILENAME, CURRENT_DIRECTORATE, synthetic_docx().read_bytes())
    documents = rows(repository, "documents")
    with pytest.raises(CorrectionError, match="found 0"):
        correct_directorate(repository)
    assert rows(repository, "documents") == documents


def test_rejects_ambiguous_match_in_legacy_schema(tmp_path):
    repository = Repository(tmp_path / "legacy.sqlite3")
    with repository.connection() as connection:
        connection.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, filename TEXT, directorate TEXT)")
        connection.executemany("INSERT INTO documents VALUES (?, ?, ?)", [
            ("first", FILENAME, CURRENT_DIRECTORATE), ("second", FILENAME, CURRENT_DIRECTORATE),
        ])
    with pytest.raises(CorrectionError, match="found at least 2"):
        correct_directorate(repository)
    assert [row[-1] for row in rows(repository, "documents")] == [CURRENT_DIRECTORATE] * 2


def test_rejects_destination_collision(repository, synthetic_docx):
    for directorate in (CURRENT_DIRECTORATE, CORRECT_DIRECTORATE):
        repository.ingest(FILENAME, directorate, synthetic_docx().read_bytes())
    documents = rows(repository, "documents")
    with pytest.raises(CorrectionError, match="destination"):
        correct_directorate(repository)
    assert rows(repository, "documents") == documents


def test_nonexistent_database_is_not_created(tmp_path):
    repository = Repository(tmp_path / "missing.sqlite3")
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        correct_directorate(repository)
    assert not repository.path.exists()


def add_vectors(repository, target):
    with repository.connection() as connection:
        fragment = connection.execute(
            "SELECT id, text FROM fragments WHERE document_id = ? ORDER BY ordinal LIMIT 1", (target.id,),
        ).fetchone()
        connection.executemany("""
            INSERT INTO fragment_embeddings
            (fragment_id, document_id, model, dimension, vector, text_hash, created_at)
            VALUES (?, ?, ?, 2, ?, ?, '2025-01-01 00:00:00')
        """, [(fragment["id"], target.id, model, pack(vector, 2), text_hash(fragment["text"]))
              for model, vector in (("test-a", [1, 0]), ("test-b", [0, 1]))])


def test_preserves_embedding_identity_bytes_and_creation_date(repository, synthetic_docx):
    target = repository.ingest(FILENAME, CURRENT_DIRECTORATE, synthetic_docx().read_bytes())
    add_vectors(repository, target)
    before = rows(repository, "fragment_embeddings")
    report = correct_directorate(repository)
    assert report["embedding_count"] == len(before) == 2
    assert report["embeddings_sha256_before"] == report["embeddings_sha256_after"]
    assert rows(repository, "fragment_embeddings") == before


def test_rolls_back_if_trigger_attempts_to_touch_embeddings(repository, synthetic_docx):
    target = repository.ingest(FILENAME, CURRENT_DIRECTORATE, synthetic_docx().read_bytes())
    add_vectors(repository, target)
    before = rows(repository, "fragment_embeddings")
    with repository.connection() as connection:
        connection.executescript("""
            CREATE TRIGGER forbidden_change AFTER UPDATE OF directorate ON documents BEGIN
                UPDATE fragment_embeddings SET vector = vector WHERE document_id = NEW.id;
            END;
        """)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        correct_directorate(repository)
    assert repository.get_document(target.id).directorate == CURRENT_DIRECTORATE
    assert rows(repository, "fragment_embeddings") == before


def test_later_import_resolves_the_corrected_document_by_filename_and_directorate(repository, synthetic_docx):
    content = synthetic_docx().read_bytes()
    target = repository.ingest(FILENAME, CURRENT_DIRECTORATE, content)
    correct_directorate(repository)

    same = repository.ingest(FILENAME, CORRECT_DIRECTORATE, content)
    assert same.id == target.id and same.result == "unchanged"

    separate = repository.ingest(FILENAME, CURRENT_DIRECTORATE, content)
    assert separate.id != target.id
    assert repository.ingest(FILENAME, CURRENT_DIRECTORATE, content).id == separate.id
    assert repository.get_document(target.id).directorate == CORRECT_DIRECTORATE
