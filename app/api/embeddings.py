from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.embeddings.indexer import IndexReport, IndexStatus
from app.embeddings.provider import EmbeddingError

router = APIRouter(prefix="/api/embeddings", tags=["embeddings"])


class IndexRequest(BaseModel):
    force: bool = False


@router.get("/status", response_model=IndexStatus)
def status(request: Request):
    return request.app.state.embedding_indexer.status()


@router.post("/index", response_model=IndexReport)
def index(request: Request, body: IndexRequest | None = None):
    try:
        return request.app.state.embedding_indexer.index(force=body.force if body is not None else False)
    except EmbeddingError as exc:
        raise HTTPException(409, detail={"code": exc.code, "message": str(exc)}) from exc
