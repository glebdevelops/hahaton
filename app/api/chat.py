from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Request, Response

from app.core.llm import ChatError
from app.dialog.models import ChatHistory, ChatRequest, ChatResponse
from app.dialog.store import SessionChanged, SessionNotFound
from app.embeddings.provider import EmbeddingError

router = APIRouter(prefix="/api/chat", tags=["chat"])
ChatToken = Annotated[str | None, Header(alias="X-Chat-Token")]


@router.post("", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request, response: Response, token: ChatToken = None):
    response.headers["Cache-Control"] = "no-store"
    try:
        return request.app.state.dialog.chat(body, token)
    except SessionNotFound as exc:
        raise HTTPException(404, detail="Сессия не найдена.") from exc
    except SessionChanged as exc:
        raise HTTPException(409, detail="Сессия изменилась. Получите её состояние и повторите запрос.") from exc
    except ChatError as exc:
        raise HTTPException(exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc
    except EmbeddingError as exc:
        raise HTTPException(503, detail={"code": exc.code, "message": str(exc)}) from exc


@router.get("/{session_id}", response_model=ChatHistory)
def history(session_id: UUID, request: Request, response: Response, token: ChatToken = None):
    response.headers["Cache-Control"] = "no-store"
    try:
        return request.app.state.dialog.store.history(session_id, token)
    except SessionNotFound as exc:
        raise HTTPException(404, detail="Сессия не найдена.") from exc
