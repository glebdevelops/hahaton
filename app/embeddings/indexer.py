from threading import Lock
from typing import Literal

from pydantic import BaseModel

from app.database.repository import Repository
from app.embeddings.provider import EmbeddingError, EmbeddingProvider
from app.embeddings.schema import text_hash
from app.embeddings.vectors import pack


class IndexStatus(BaseModel):
    model: str
    dimension: int
    total_fragments: int
    indexed_fragments: int
    pending_fragments: int
    total_embeddings: int
    state: Literal["empty", "pending", "partial", "ready"]
    running: bool


class IndexFailure(BaseModel):
    code: str
    message: str
    fragments: int


class IndexReport(BaseModel):
    status: IndexStatus
    indexed: int
    skipped: int
    changed_during_index: int
    failed: int
    errors: list[IndexFailure]


class EmbeddingIndexer:
    def __init__(self, repository: Repository, provider: EmbeddingProvider, batch_size: int):
        self.repository = repository
        self.provider = provider
        self.batch_size = batch_size
        self.lock = Lock()

    def status(self) -> IndexStatus:
        with self.repository.connection() as connection:
            total, indexed, all_models = connection.execute("""
                SELECT (SELECT count(*) FROM fragments),
                       (SELECT count(*) FROM fragment_embeddings e WHERE e.model = ? AND e.dimension = ?),
                       (SELECT count(*) FROM fragment_embeddings)
                """, (self.provider.model, self.provider.dimension)).fetchone()
        pending = total - indexed
        if total == 0:
            state = "empty"
        elif indexed == 0:
            state = "pending"
        elif pending:
            state = "partial"
        else:
            state = "ready"
        return IndexStatus(
            model=self.provider.model, dimension=self.provider.dimension,
            total_fragments=total, indexed_fragments=indexed, pending_fragments=pending,
            total_embeddings=all_models, state=state, running=self.lock.locked(),
        )

    def index(self, force: bool = False) -> IndexReport:
        if not self.lock.acquire(blocking=False):
            raise EmbeddingError("index_running", "An embedding indexing run is already in progress")
        try:
            indexed, skipped, changed, errors = self._index(force)
        finally:
            self.lock.release()
        return IndexReport(
            status=self.status(), indexed=indexed, skipped=skipped, changed_during_index=changed,
            failed=sum(error.fragments for error in errors.values()), errors=list(errors.values()),
        )

    def _index(self, force: bool):
        indexed = skipped = changed = 0
        errors: dict[str, IndexFailure] = {}
        after = ""
        while True:
            with self.repository.connection() as connection:
                rows = connection.execute("""
                    SELECT f.id, f.document_id, f.text, e.text_hash, e.dimension
                      FROM fragments f
                      LEFT JOIN fragment_embeddings e ON e.fragment_id = f.id AND e.model = ?
                     WHERE f.id > ? ORDER BY f.id LIMIT ?
                    """, (self.provider.model, after, self.batch_size)).fetchall()
            if not rows:
                return indexed, skipped, changed, errors
            after = rows[-1]["id"]
            batch = []
            for row in rows:
                digest = text_hash(row["text"])
                if not force and row["dimension"] == self.provider.dimension and row["text_hash"] == digest:
                    skipped += 1
                else:
                    batch.append((row, digest))
            if not batch:
                continue
            try:
                vectors = self._vectors([row["text"] for row, _ in batch])
            except EmbeddingError as exc:
                if exc.code not in errors:
                    errors[exc.code] = IndexFailure(code=exc.code, message=str(exc), fragments=0)
                errors[exc.code].fragments += len(batch)
                continue
            with self.repository.connection() as connection:
                for (row, digest), vector in zip(batch, vectors, strict=True):
                    result = connection.execute("""
                        INSERT INTO fragment_embeddings (fragment_id, document_id, model, dimension, vector, text_hash)
                        SELECT id, document_id, ?, ?, ?, ? FROM fragments
                         WHERE id = ? AND document_id = ? AND text = ?
                        ON CONFLICT(fragment_id, model) DO UPDATE SET
                            dimension = excluded.dimension, vector = excluded.vector,
                            text_hash = excluded.text_hash, created_at = CURRENT_TIMESTAMP
                        """, (self.provider.model, self.provider.dimension, vector, digest,
                              row["id"], row["document_id"], row["text"]))
                    indexed += result.rowcount
                    changed += 1 - result.rowcount

    def _vectors(self, texts: list[str]) -> list[bytes]:
        vectors = self.provider.embed(texts)
        try:
            if len(vectors) != len(texts):
                raise ValueError("Wrong number of vectors")
            return [pack(vector, self.provider.dimension) for vector in vectors]
        except (ValueError, TypeError, OverflowError) as exc:
            raise EmbeddingError("invalid_embedding", "Embedding provider returned incompatible vectors") from exc
