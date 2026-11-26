import heapq
import struct

from app.database.repository import Repository
from app.embeddings.provider import EmbeddingError, EmbeddingProvider
from app.embeddings.vectors import normalized, unit_dot, unpack
from app.search.models import SearchRequest, SearchResult
from app.search.service import SCOPE, result_from_row, scope_params


JOIN = f"""
  FROM fragment_embeddings e
  JOIN fragments f ON f.id = e.fragment_id AND f.document_id = e.document_id
  JOIN documents d ON d.id = f.document_id
 WHERE e.model = :model AND e.dimension = :dimension
   AND e.text_hash = embedding_text_hash(f.text)
   {SCOPE}
"""

SELECT = """
SELECT f.id AS fragment_id, d.id AS document_id, d.filename AS document_name, d.directorate,
       f.clause_number AS section_number, f.heading, f.text, f.sections, f.location, d.sha256, e.vector
""" + JOIN


class SemanticSearch:
    def __init__(self, repository: Repository, provider: EmbeddingProvider):
        self.repository = repository
        self.provider = provider

    def search(self, request: SearchRequest) -> list[SearchResult]:
        model = {"model": self.provider.model, "dimension": self.provider.dimension}
        params = {**model, **scope_params(request)}
        with self.repository.connection() as connection:
            if connection.execute("SELECT 1 " + JOIN + " LIMIT 1", params).fetchone() is None:
                if connection.execute("""
                    SELECT 1 FROM fragment_embeddings WHERE model = :model AND dimension = :dimension LIMIT 1
                    """, model).fetchone():
                    return []
                raise EmbeddingError("embeddings_not_indexed", "Run embedding indexing for the configured model first")

        vectors = self.provider.embed([request.query])
        try:
            if len(vectors) != 1:
                raise ValueError("Expected one embedding")
            query = normalized(vectors[0], self.provider.dimension)
            with self.repository.connection() as connection:
                candidates = (
                    (unit_dot(query, unpack(row["vector"], self.provider.dimension)), row)
                    for row in connection.execute(SELECT, params)
                )
                best = heapq.nsmallest(
                    request.limit, candidates,
                    key=lambda item: (-item[0], item[1]["document_id"], item[1]["fragment_id"]),
                )
        except (ValueError, TypeError, OverflowError, struct.error) as exc:
            raise EmbeddingError("invalid_embedding", "Cannot rank incompatible embeddings") from exc
        return [result_from_row(row, score=score) for score, row in best]
