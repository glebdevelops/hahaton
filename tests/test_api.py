import sqlite3
from uuid import uuid4

import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def upload(client, content, filename="sample.docx", directorate="Учебная дирекция"):
    return client.post("/api/documents/ingest", data={"directorate": directorate},
                       files={"file": (filename, content)})


def test_health_and_empty_database(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/documents").json() == []
    assert client.get(f"/api/documents/{uuid4()}").status_code == 404
    assert client.get("/api/documents/bad-id").status_code == 422


def test_import_and_repeat(client, synthetic_docx):
    content = synthetic_docx().read_bytes()
    response = upload(client, content)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["result"] == "indexed"
    url = f"/api/documents/{result['id']}"
    detail = client.get(url).json()
    assert len(detail["fragments"]) == result["fragment_count"] == 11
    assert detail["fragments"][3]["source_url"] == url
    assert detail["fragments"][3]["location"] == "body/4"
    assert detail["fragments"][3]["clause_number"] == "3.1"
    repeat = upload(client, content).json()
    assert repeat["result"] == "unchanged"
    assert repeat["id"] == result["id"]
    assert repeat["indexing_run_id"] != result["indexing_run_id"]
    assert client.get(url).json() == detail
    assert len(client.get("/api/documents").json()) == 1


def test_reindex_persists_and_keeps_directorates_separate(tmp_path, synthetic_docx):
    settings = Settings(database_path=tmp_path / "persistent.sqlite3")
    content = synthetic_docx().read_bytes()
    with TestClient(create_app(settings)) as client:
        first = upload(client, content).json()
        second = upload(client, content, directorate="Другая учебная дирекция").json()
        assert first["id"] != second["id"]
        url = f"/api/documents/{first['id']}"
        before = client.get(url).json()
        changed = upload(client, synthetic_docx("Новая редакция").read_bytes()).json()
        assert changed["result"] == "indexed"
        assert first["sha256"] != changed["sha256"]
        assert first["id"] == changed["id"]
        assert upload(client, b"broken").status_code == 422

    with TestClient(create_app(settings)) as client:
        after = client.get(url).json()
        assert [f["id"] for f in before["fragments"]] == [f["id"] for f in after["fragments"]]
        assert after["fragments"][-1]["text"] == "Новая редакция"
        other = client.get(f"/api/documents/{second['id']}").json()
        assert other["fragments"][-1]["text"] == "Первая редакция"
        assert after["fragments"][0]["id"] != other["fragments"][0]["id"]

    with sqlite3.connect(settings.database_path) as database:
        assert database.execute("SELECT COUNT(*) FROM fragments").fetchone() == (22,)
        assert database.execute("SELECT COUNT(*) FROM indexing_runs").fetchone() == (3,)


@pytest.mark.parametrize(("filename", "directorate"), [
    ("text.txt", "Учебная дирекция"), ("../test.docx", "Учебная дирекция"),
    ("test.docx", "  "), ("test.docx", ""),
])
def test_invalid_metadata(client, filename, directorate):
    response = upload(client, b"invalid", filename=filename, directorate=directorate)
    assert response.status_code == 422


def test_rejects_empty_docx(client, tmp_path):
    path = tmp_path / "empty.docx"
    Document().save(path)
    response = upload(client, path.read_bytes())
    assert response.status_code == 422
    assert "no supported text" in response.json()["detail"]


def test_size_limit(tmp_path):
    settings = Settings(database_path=tmp_path / "size.sqlite3", max_upload_bytes=8)
    with TestClient(create_app(settings)) as client:
        assert upload(client, b"x" * 9).status_code == 413
        assert client.get("/api/documents").json() == []


def test_numbered_fragment_id_survives_unrelated_insertion(client, synthetic_docx):
    path = synthetic_docx()
    first = upload(client, path.read_bytes()).json()
    url = f"/api/documents/{first['id']}"
    before = client.get(url).json()["fragments"][3]

    doc = Document(path)
    doc.paragraphs[0].insert_paragraph_before("Вводный текст")
    doc.save(path)
    assert upload(client, path.read_bytes()).json()["result"] == "indexed"
    after = client.get(url).json()["fragments"][4]
    assert after["text"] == before["text"]
    assert after["location"] != before["location"]
    assert after["id"] == before["id"]
