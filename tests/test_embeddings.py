import io
import json
import socket
import sqlite3
from urllib.error import HTTPError, URLError

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.database.repository import SCHEMA, Repository
from app.embeddings.indexer import EmbeddingIndexer
from app.embeddings.provider import EmbeddingError, OllamaEmbeddingProvider
from app.embeddings.schema import text_hash
from app.embeddings.vectors import cosine, pack, unpack
from app.main import create_app
from app.search import index as fts
from search_demo import CLAUSE, LOGISTICS, REGULATION, WAREHOUSE, corpus, make_document

SEMANTIC_QUERY = "Кто визирует бумаги?"
HYBRID_QUERY = "акт приёмки"


class TestProvider:
    __test__ = False
    model = "deterministic-test"
    dimension = 3

    def __init__(self):
        self.calls = []
        self.failed_calls = set()
        self.fail = False
        self.before_response = None

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.fail or len(self.calls) in self.failed_calls:
            raise EmbeddingError("ollama_unavailable", "Test provider unavailable")
        if self.before_response:
            self.before_response()
        vectors = []
        for text in texts:
            if text in {SEMANTIC_QUERY, HYBRID_QUERY, CLAUSE}:
                vectors.append([1.0, 0.0, 0.0])
            elif "диспетчер" in text:
                vectors.append([0.8, 0.6, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


@pytest.fixture
def setup_library(tmp_path):
    provider = TestProvider()
    settings = Settings(database_path=tmp_path / "search.sqlite3", embedding_batch_size=3)
    with TestClient(create_app(settings, embedding_provider=provider)) as client:
        repository = Repository(settings.database_path)
        documents = {
            (directorate, filename): repository.ingest(filename, directorate, content)
            for directorate, filename, content in corpus()
        }
        yield client, repository, provider, documents


def test_vector_round_trip_and_cosine():
    vector = unpack(pack([3, 4], 2), 2)
    assert vector == pytest.approx([0.6, 0.8])
    assert cosine([3, 4], [1, 0]) == pytest.approx(0.6)
    assert cosine([1, 0], [0, 1]) == 0
    assert cosine([1, 0], [-1, 0]) == -1
    with pytest.raises(ValueError):
        pack([1, 0], 3)
    with pytest.raises(ValueError):
        pack([0, 0], 2)
    with pytest.raises(ValueError):
        pack([float("nan"), 1], 2)


def test_ollama_batch_protocol(monkeypatch):
    provider = OllamaEmbeddingProvider("http://localhost:1234/", "test:model", 2, 4)

    def open_response(request, timeout):
        assert request.full_url == "http://localhost:1234/api/embed"
        assert request.get_method() == "POST"
        assert timeout == 4
        assert json.loads(request.data) == {"model": "test:model", "input": ["текст", "ещё"], "truncate": True}
        return io.BytesIO(b'{"model":"test:model","embeddings":[[3,4],[0,2]]}')

    monkeypatch.setattr(provider.opener, "open", open_response)
    assert provider.embed(["текст", "ещё"]) == [[3, 4], [0, 2]]


@pytest.mark.parametrize("payload", [
    b"bad json", b"[]", b'{"model":"test","embeddings":[]}',
    b'{"model":"test","embeddings":[[1]]}', b'{"model":"test","embeddings":[[true,1]]}',
    b'{"model":"test","embeddings":[[NaN,1]]}', b'{"model":"test","embeddings":[[0,0]]}', b'{"model":"other","embeddings":[[1,0]]}',
])
def test_invalid_ollama_response(monkeypatch, payload):
    provider = OllamaEmbeddingProvider("http://localhost:11434", "test", 2, 1)
    monkeypatch.setattr(provider.opener, "open", lambda *args, **kwargs: io.BytesIO(payload))
    with pytest.raises(EmbeddingError, match="Ollama returned") as error:
        provider.embed(["text"])
    assert error.value.code == "invalid_embedding"


@pytest.mark.parametrize("exception", [URLError("refused"), socket.timeout()])
def test_ollama_connection_errors(monkeypatch, exception):
    provider = OllamaEmbeddingProvider("http://localhost:11434", "test", 2, 1)

    def fail(*args, **kwargs):
        raise exception

    monkeypatch.setattr(provider.opener, "open", fail)
    with pytest.raises(EmbeddingError) as error:
        provider.embed(["text"])
    assert error.value.code == "ollama_unavailable"


def test_batch_index_storage_repeat_and_force(setup_library):
    client, repository, provider, _ = setup_library
    status = client.get("/api/embeddings/status").json()
    assert (status["state"], status["pending_fragments"], status["total_embeddings"]) == ("pending", 10, 0)
    report = client.post("/api/embeddings/index").raise_for_status().json()
    assert (report["indexed"], report["failed"], report["status"]["state"]) == (10, 0, "ready")
    assert [len(batch) for batch in provider.calls] == [3, 3, 3, 1]
    with repository.connection() as connection:
        row = connection.execute("""
            SELECT e.*, f.text FROM fragment_embeddings e JOIN fragments f ON f.id = e.fragment_id
            WHERE f.text = ?
            """, (CLAUSE,)).fetchone()
        assert row["created_at"] and row["document_id"]
        assert row["text_hash"] == text_hash(CLAUSE)
        assert unpack(row["vector"], row["dimension"]) == (1.0, 0.0, 0.0)
    report = client.post("/api/embeddings/index").json()
    assert report["skipped"] == 10 and len(provider.calls) == 4
    report = client.post("/api/embeddings/index", json={"force": True}).json()
    assert report["indexed"] == 10 and report["status"]["total_embeddings"] == 10
    assert len(provider.calls) == 8


def test_partial_failure_is_reported_and_retry_resumes(setup_library):
    client, _, provider, _ = setup_library
    provider.failed_calls.add(2)
    report = client.post("/api/embeddings/index").json()
    assert report["failed"] == 3 and report["indexed"] == 7
    assert report["status"]["state"] == "partial"
    assert report["errors"][0]["code"] == "ollama_unavailable"
    retry = client.post("/api/embeddings/index").json()
    assert (retry["indexed"], retry["skipped"], retry["status"]["state"]) == (3, 7, "ready")


def test_update_reuses_identical_vectors_and_removes_obsolete_ones(setup_library):
    client, repository, provider, documents = setup_library
    client.post("/api/embeddings/index").raise_for_status()
    content = make_document(("2. Контроль поставок", [CLAUSE, "2.2. Пломба заменена."]))
    updated = repository.ingest(REGULATION, WAREHOUSE, content)
    assert updated.id == documents[WAREHOUSE, REGULATION].id
    status = client.get("/api/embeddings/status").json()
    assert (status["state"], status["indexed_fragments"], status["pending_fragments"]) == ("partial", 6, 1)
    provider.calls.clear()
    report = client.post("/api/embeddings/index").json()
    assert provider.calls == [["2.2. Пломба заменена."]]
    assert report["status"]["total_embeddings"] == 7
    with repository.connection() as connection:
        connection.execute("DELETE FROM documents WHERE id = ?", (updated.id,))
    assert client.get("/api/embeddings/status").json()["total_embeddings"] == 4


def test_concurrent_revision_cannot_save_a_stale_vector(setup_library):
    client, repository, provider, _ = setup_library
    assert client.post("/api/embeddings/index").json()["indexed"] == 10
    revised = make_document(("2. Проверка", ["2.1. Новые данные."]))
    provider.before_response = lambda: repository.ingest(REGULATION, WAREHOUSE, revised)
    report = client.post("/api/embeddings/index", json={"force": True}).json()
    assert report["changed_during_index"] > 0
    with repository.connection() as connection:
        assert connection.execute("""
            SELECT count(*) FROM fragment_embeddings e JOIN fragments f ON f.id = e.fragment_id
            WHERE e.text_hash <> embedding_text_hash(f.text)
            """).fetchone()[0] == 0


def test_models_coexist_and_wrong_dimensions_are_excluded(setup_library):
    client, repository, provider, _ = setup_library
    client.post("/api/embeddings/index").raise_for_status()
    other = TestProvider()
    other.model = "other-model"
    assert EmbeddingIndexer(repository, other, 4).index().status.total_embeddings == 20
    provider.dimension = 2
    status = client.get("/api/embeddings/status").json()
    assert (status["indexed_fragments"], status["total_embeddings"]) == (0, 20)
    response = client.post("/api/search", json={"mode": "semantic", "query": SEMANTIC_QUERY})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "embeddings_not_indexed"
    report = client.post("/api/embeddings/index").json()
    assert report["failed"] == 10 and report["errors"][0]["code"] == "invalid_embedding"
    assert report["status"]["total_embeddings"] == 20


def query(client, mode, text=HYBRID_QUERY, **filters):
    return client.post("/api/search", json={"mode": mode, "query": text, **filters}).raise_for_status().json()


def test_semantic_ranking_and_filters(setup_library):
    client, _, _, documents = setup_library
    client.post("/api/embeddings/index").raise_for_status()
    assert query(client, "keyword", SEMANTIC_QUERY)["results"] == []
    rows = query(client, "semantic", SEMANTIC_QUERY, limit=2)["results"]
    assert [r["semantic_score"] for r in rows] == pytest.approx([1, 0.8])
    assert rows[0]["text"] == CLAUSE and rows[0]["keyword_score"] is None
    narrowed = query(client, "semantic", SEMANTIC_QUERY, directorate=LOGISTICS, section="2.1")["results"]
    assert len(narrowed) == 1 and narrowed[0]["directorate"] == LOGISTICS
    warehouse_doc = documents[WAREHOUSE, REGULATION].id
    rows = query(client, "semantic", SEMANTIC_QUERY, document_id=warehouse_doc, section="3")["results"]
    assert rows and all(r["document_id"] == warehouse_doc for r in rows)
    assert {r["section_number"] for r in rows} == {"3", "3.1"}
    assert query(client, "semantic", SEMANTIC_QUERY, document_id=warehouse_doc, directorate=LOGISTICS)["results"] == []


def test_hybrid_rrf_deduplication_and_legacy_response(setup_library):
    client, _, _, _ = setup_library
    client.post("/api/embeddings/index").raise_for_status()
    keyword = query(client, "keyword", directorate=WAREHOUSE, limit=50)["results"]
    semantic = query(client, "semantic", directorate=WAREHOUSE, limit=50)["results"]
    response = query(client, "hybrid", directorate=WAREHOUSE, limit=50)
    assert response["used_mode"] == "hybrid" and not response["fallback"]
    rows = response["results"]
    expected = {}
    for source in (keyword, semantic):
        for rank, row in enumerate(source, 1):
            fid = row["fragment_id"]
            expected[fid] = expected.get(fid, 0) + 1 / (60 + rank)
    assert len(rows) == len(expected)
    assert all(r["directorate"] == WAREHOUSE for r in rows)
    for row in rows:
        assert row["fusion_score"] == row["score"] == pytest.approx(expected[row["fragment_id"]])
    assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)
    assert rows[0]["keyword_score"] is not None and rows[0]["semantic_score"] is not None
    legacy = client.post("/api/search", json={"query": HYBRID_QUERY, "directorate": WAREHOUSE})
    assert legacy.headers["X-Search-Used-Mode"] == "hybrid"
    assert legacy.json() == rows


def test_fallback_explicit_error_and_keyword_without_ollama(setup_library):
    client, _, provider, _ = setup_library
    legacy = client.post("/api/search", json={"query": HYBRID_QUERY})
    assert isinstance(legacy.json(), list)
    assert legacy.headers["X-Search-Fallback-Reason"] == "embeddings_not_indexed"
    assert provider.calls == []
    client.post("/api/embeddings/index").raise_for_status()
    provider.fail = True
    calls = len(provider.calls)
    keyword = query(client, "keyword")
    assert len(provider.calls) == calls
    fallback = query(client, "hybrid")
    assert fallback["fallback"] and fallback["used_mode"] == "keyword"
    assert fallback["fallback_reason"] == "ollama_unavailable"
    assert fallback["results"] == keyword["results"]
    response = client.post("/api/search", json={"mode": "semantic", "query": HYBRID_QUERY})
    assert response.status_code == 503 and response.json()["detail"]["code"] == "ollama_unavailable"


def test_migrates_stage_two_database_with_existing_fts(tmp_path):
    settings = Settings(database_path=tmp_path / "stage-two.sqlite3")
    with sqlite3.connect(settings.database_path) as connection:
        connection.executescript(SCHEMA)
        fts.configure(connection)
        fts.initialize(connection)
    repository = Repository(settings.database_path)
    directorate, name, content = corpus()[0]
    record = repository.ingest(name, directorate, content)
    with TestClient(create_app(settings, embedding_provider=TestProvider())) as client:
        results = query(client, "keyword", "2.1")["results"]
        assert results[0]["document_id"] == record.id
        assert client.get("/api/embeddings/status").json()["state"] == "pending"
        assert client.post("/api/embeddings/index").json()["indexed"] == record.fragment_count
        assert query(client, "keyword", "2.1")["results"] == results


def test_missing_ollama_model(monkeypatch):
    provider = OllamaEmbeddingProvider("http://localhost:11434", "test", 2, 1)

    def missing(request, **kwargs):
        raise HTTPError(request.full_url, 404, "not found", None, io.BytesIO())

    monkeypatch.setattr(provider.opener, "open", missing)
    with pytest.raises(EmbeddingError) as error:
        provider.embed(["text"])
    assert error.value.code == "ollama_model_missing"
