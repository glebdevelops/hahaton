from fastapi import APIRouter, HTTPException, Request, Response

from app.embeddings.provider import EmbeddingError
from app.search.models import RankedResult, SearchRequest, SearchResponse

router = APIRouter(prefix="/api", tags=["search"])


@router.post("/search", response_model=SearchResponse | list[RankedResult])
def search(body: SearchRequest, request: Request, response: Response):
    try:
        result = request.app.state.search.search(body)
    except EmbeddingError as exc:
        raise HTTPException(503, detail={"code": exc.code, "message": str(exc)}) from exc
    if "mode" in body.model_fields_set:
        return result

    response.headers["X-Search-Requested-Mode"] = result.requested_mode
    response.headers["X-Search-Used-Mode"] = result.used_mode
    response.headers["X-Search-Fallback"] = str(result.fallback).lower()
    if result.fallback_reason:
        response.headers["X-Search-Fallback-Reason"] = result.fallback_reason
    return result.results
