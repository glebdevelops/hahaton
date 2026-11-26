import sqlite3
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.database.repository import SCHEMA, Repository
from app.main import create_app
from search_demo import CHECKLIST, CLAUSE, LOGISTICS, REGULATION, WAREHOUSE, corpus, make_document


def upload(client, directorate, filename, content):
    response = client.post("/api/documents/ingest", data={"directorate": directorate},
                           files={"file": (filename, content)})
    return response.raise_for_status().json()


@pytest.fixture
def searchable(client):
    return client, {(directorate, filename): upload(client, directorate, filename, content)
                    for directorate, filename, content in corpus()}


def search(client, query, **filters):
    return client.post("/api/search", json={"query": query, **filters}).raise_for_status().json()


def test_exact_word_and_citation(searchable):
    client, documents = searchable
    row = search(client, "  ИНСПЕКТОР  ", directorate=WAREHOUSE)[0]
    source = documents[WAREHOUSE, REGULATION]
    assert row["document_name"] == REGULATION
    assert row["document_id"] == source["id"]
    assert row["sha256"] == source["sha256"]
    assert row["text"] == CLAUSE
    detail = client.get(row["source_url"]).json()
    fragment = next(f for f in detail["fragments"] if f["id"] == row["fragment_id"])
    assert fragment["text"] == row["text"]
    assert fragment["location"] == row["location"]
    assert row["sections"][0]["number"] == "2"


def test_exact_phrase(searchable):
    client, _ = searchable
    assert [r["text"] for r in search(client, '«акт   приемки»', directorate=WAREHOUSE)] == [CLAUSE]
    assert search(client, '"приемки акт"') == []


def test_russian_word_forms_and_rephrasing(searchable):
    client, _ = searchable
    rows = search(client, "Кто подписывает акты приёмки?", directorate=WAREHOUSE)
    assert rows[0]["text"] == CLAUSE
    assert any(r["text"] == CLAUSE for r in search(client, "упаковкой"))


def test_clause_number_is_atomic(searchable):
    client, _ = searchable
    rows = search(client, "2.1", directorate=WAREHOUSE)
    assert [(r["section_number"], r["text"]) for r in rows] == [("2.1", CLAUSE)]


def test_heading_and_filename(searchable):
    client, _ = searchable
    rows = search(client, '"контроль поставок"')
    assert any(r["text"] == CLAUSE and r["heading"] == "2. Контроль поставок" for r in rows)
    assert {r["document_name"] for r in search(client, '"памятка инспектора"')} == {CHECKLIST}


def test_directorate_isolation_with_same_filename_and_clause(searchable):
    client, _ = searchable
    assert {r["directorate"] for r in search(client, '"акт приёмки"')} == {WAREHOUSE, LOGISTICS}
    for directorate in (WAREHOUSE, LOGISTICS):
        rows = search(client, '"акт приёмки"', directorate=directorate, limit=1)
        assert len(rows) == 1 and rows[0]["directorate"] == directorate
    assert search(client, "акт", directorate="Другая дирекция") == []


def test_document_filter_combines_with_directorate(searchable):
    client, documents = searchable
    selected = documents[WAREHOUSE, CHECKLIST]["id"]
    rows = search(client, "упаковка", document_id=selected)
    assert {r["document_id"] for r in rows} == {selected}
    assert search(client, "упаковка", document_id=selected, directorate=LOGISTICS) == []
    assert search(client, "упаковка", document_id=str(uuid4())) == []


def test_section_filter(searchable):
    client, _ = searchable
    assert [r["section_number"] for r in search(client, "акт", section="3")] == ["3.1"]
    assert [r["section_number"] for r in search(client, "акт", section="2.1", directorate=WAREHOUSE)] == ["2.1"]
    assert search(client, "акт", section="22") == []


@pytest.mark.parametrize("query", ["марсианский", "*** ( ) : «»", "body: (NEAR(\"абракадабра*", "99"])
def test_unmatched_and_special_characters(searchable, query):
    client, _ = searchable
    assert search(client, query) == []


@pytest.mark.parametrize("body", [
    {"query": ""}, {"query": " \n "}, {"query": "!" * 501}, {"query": "акт", "limit": 0},
    {"query": "акт", "limit": 51}, {"query": "акт", "document_id": "bad"},
    {"query": "акт", "directorate": " "}, {"query": "акт", "section": " "},
])
def test_validation(client, body):
    assert client.post("/api/search", json=body).status_code == 422


def test_ranking_and_ties(client):
    upload(client, WAREHOUSE, "Учебный порядок.docx", make_document(("Порядок", [
        "Отчёт зарегистрирован.", "Допуск выдан после получения отчёта.",
        "Отчёт о допуске отправлен.", "Отчёт о допуске отправлен.",
    ])))
    rows = search(client, "отчёт о допуске")
    assert [r["location"] for r in rows][:2] == ["body/4", "body/5"]
    assert rows[0]["score"] == rows[1]["score"] > rows[2]["score"] > rows[3]["score"]
    assert search(client, "отчёт о допуске", limit=1) == rows[:1]


def test_reindex_replaces_index_and_preserves_other_directorate(searchable):
    client, documents = searchable
    previous = documents[WAREHOUSE, REGULATION]
    updated = upload(client, WAREHOUSE, REGULATION, make_document(
        ("2. Контроль", ["2.1. Сертификат проверяет лаборант."]),
    ))
    assert updated["id"] == previous["id"]
    assert search(client, "пломбы") == []
    assert search(client, '"акт приёмки"', directorate=WAREHOUSE) == []
    assert len(search(client, '"акт приёмки"', directorate=LOGISTICS)) == 1
    rows = search(client, "сертификатом")
    assert len(rows) == 1 and rows[0]["sha256"] == updated["sha256"] != previous["sha256"]


def test_startup_backfills_stage_one_database_and_is_idempotent(tmp_path):
    path = tmp_path / "stage-one.sqlite3"
    directorate, filename, content = corpus()[0]
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA)
    document = Repository(path).ingest(filename, directorate, content)
    settings = Settings(database_path=path)
    for _ in range(2):
        with TestClient(create_app(settings)) as client:
            rows = search(client, "2.1")
            assert len(rows) == 1 and rows[0]["document_id"] == document.id
            assert client.get("/health").status_code == 200


def test_index_removes_deleted_document_and_survives_vacuum(tmp_path):
    repository = Repository(tmp_path / "vacuum.sqlite3")
    with TestClient(create_app(Settings(database_path=repository.path))) as client:
        documents = [upload(client, *item) for item in corpus()]
        with repository.connection() as connection:
            connection.execute("DELETE FROM documents WHERE id = ?", (documents[0]["id"],))
            assert connection.execute("SELECT count(*) FROM fragment_fts").fetchone()[0] == 4
        with repository.connection() as connection:
            connection.execute("VACUUM")
        assert search(client, "пломбы") == []
        assert search(client, "диспетчер")[0]["document_id"] == documents[2]["id"]
        assert {r["section_number"] for r in search(client, "1")} == {"1", "1.1"}
