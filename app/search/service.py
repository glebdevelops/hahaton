import json
from typing import Protocol

from app.database.repository import Repository
from app.search.models import ScopedSearchRequest, SearchRequest, SearchResult
from app.search.terms import expressions


class SearchBackend(Protocol):
    """Return ranked, scope-filtered fragments for a search request."""

    def search(self, request: SearchRequest) -> list[SearchResult]: ...


SCOPE = """
       AND (:directorate IS NULL OR d.directorate = :directorate)
       AND (:document_id IS NULL OR d.id = :document_id)
       AND (:heading IS NULL OR f.heading = :heading OR EXISTS (
           SELECT 1 FROM json_each(f.sections) s WHERE json_extract(s.value, '$.title') = :heading
       ))
       AND (:section IS NULL OR f.clause_number = :section OR EXISTS (
           SELECT 1 FROM json_each(f.sections) s WHERE json_extract(s.value, '$.number') = :section
       ))
"""


SQL = f"""
WITH matches AS MATERIALIZED (
    SELECT fragment_fts.rowid,
           -bm25(fragment_fts, 8, 4, 3, 1, 10, 8, 4, 3, 1) AS lexical
      FROM fragment_fts
      JOIN search_fragment_keys k ON k.id = fragment_fts.rowid
      JOIN fragments f ON f.id = k.fragment_id
      JOIN documents d ON d.id = f.document_id
     WHERE fragment_fts MATCH :candidates
{SCOPE}
)
SELECT f.id AS fragment_id, d.id AS document_id, d.filename AS document_name, d.directorate,
       f.clause_number AS section_number, f.heading, f.text, f.sections, f.location, d.sha256,
       (CASE WHEN matches.rowid IN (SELECT rowid FROM fragment_fts WHERE fragment_fts MATCH :exact)
             THEN 2.0 ELSE 0.0 END) +
       (CASE WHEN matches.rowid IN (SELECT rowid FROM fragment_fts WHERE fragment_fts MATCH :all_terms)
             THEN 1.0 ELSE 0.0 END) + lexical / (1.0 + lexical) AS score
  FROM matches
  JOIN search_fragment_keys k ON k.id = matches.rowid
  JOIN fragments f ON f.id = k.fragment_id
  JOIN documents d ON d.id = f.document_id
 ORDER BY score DESC, d.id, f.ordinal
 LIMIT :limit
"""


class FullTextSearch:
    def __init__(self, repository: Repository):
        self.repository = repository

    def search(self, request: SearchRequest) -> list[SearchResult]:
        terms = expressions(request.query)
        if terms is None:
            return []
        candidates, all_terms, exact = terms
        with self.repository.connection() as connection:
            rows = connection.execute(SQL, {
                "candidates": candidates, "all_terms": all_terms, "exact": exact,
                **scope_params(request), "limit": request.limit,
            }).fetchall()
        return [result_from_row(row) for row in rows]


def scope_params(request: SearchRequest) -> dict[str, str | None]:
    return {
        "directorate": request.directorate,
        "section": request.section,
        "heading": request.heading if isinstance(request, ScopedSearchRequest) else None,
        "document_id": str(request.document_id) if request.document_id else None,
    }


def result_from_row(row, **updates) -> SearchResult:
    return SearchResult(**{
        **dict(row),
        "sections": json.loads(row["sections"]),
        "source_url": f"/api/documents/{row['document_id']}",
        **updates,
    })
