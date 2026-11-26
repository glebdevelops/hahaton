from fastapi import APIRouter, HTTPException, Request

from app.answers.models import AnswerRequest, AnswerResponse
from app.core.llm import ChatError
from app.embeddings.provider import EmbeddingError

router = APIRouter(prefix="/api/answers", tags=["answers"])


@router.post("", response_model=AnswerResponse)
def answer(body: AnswerRequest, request: Request):
    try:
        return request.app.state.answers.answer(body)
    except ChatError as exc:
        raise HTTPException(exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc
    except EmbeddingError as exc:
        raise HTTPException(503, detail={"code": exc.code, "message": str(exc)}) from exc
