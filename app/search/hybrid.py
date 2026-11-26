from app.embeddings.provider import EmbeddingError
from app.search.models import RankedResult, SearchRequest, SearchResponse, SearchResult
from app.search.service import SearchBackend

RRF_CONSTANT = 60
MIN_CANDIDATES = 50


def fuse(keyword: list[SearchResult], semantic: list[SearchResult], limit: int) -> list[RankedResult]:
    scores = {}
    for name, rows in (("keyword_score", keyword), ("semantic_score", semantic)):
        for rank, row in enumerate(rows, start=1):
            # A concurrent import can change a fragment between the two reads.
            # Keep the edition from the later (semantic) read in that case.
            previous = scores.get(row.fragment_id)
            if previous is None or previous[0].sha256 != row.sha256:
                scores[row.fragment_id] = (row, {}, 0.0)
            selected, method_scores, total = scores[row.fragment_id]
            method_scores[name] = row.score
            scores[row.fragment_id] = (selected, method_scores, total + 1 / (RRF_CONSTANT + rank))
    ordered = sorted(scores.values(), key=lambda entry: (-entry[2], entry[0].document_id, entry[0].fragment_id))
    return [
        RankedResult(**(row.model_dump() | method_scores | {"score": total, "fusion_score": total}))
        for row, method_scores, total in ordered[:limit]
    ]


def single(rows: list[SearchResult], method: str) -> list[RankedResult]:
    return [RankedResult(**row.model_dump(), **{f"{method}_score": row.score}) for row in rows]


class HybridSearch:
    def __init__(self, keyword: SearchBackend, semantic: SearchBackend):
        self.keyword = keyword
        self.semantic = semantic

    def search(self, request: SearchRequest) -> SearchResponse:
        mode = request.mode
        if mode == "keyword":
            return SearchResponse(requested_mode=mode, used_mode=mode, results=single(self.keyword.search(request), mode))
        if mode == "semantic":
            return SearchResponse(requested_mode=mode, used_mode=mode, results=single(self.semantic.search(request), mode))

        expanded = request.model_copy(update={"limit": max(MIN_CANDIDATES, request.limit)})
        keyword = self.keyword.search(expanded)
        try:
            semantic = self.semantic.search(expanded)
        except EmbeddingError as exc:
            return SearchResponse(
                requested_mode=mode, used_mode="keyword", fallback=True, fallback_reason=exc.code,
                fallback_message=str(exc), results=single(keyword[:request.limit], "keyword"),
            )
        if not semantic:
            return SearchResponse(
                requested_mode=mode, used_mode="keyword", fallback=True, fallback_reason="no_vectors_in_scope",
                fallback_message="No indexed vectors match the search filters",
                results=single(keyword[:request.limit], "keyword"),
            )
        return SearchResponse(requested_mode=mode, used_mode=mode, results=fuse(keyword, semantic, request.limit))
