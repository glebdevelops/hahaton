from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.answers.models import Citation, SearchMetadata
from app.search.models import normalize_search_text, validate_search_filter

DialogStatus = Literal[
    "awaiting_user", "awaiting_clarification", "answered", "insufficient_evidence", "conflicting_evidence",
]
DialogAction = Literal["ANSWER", "CLARIFY", "ESCALATE"]
ClarificationField = Literal["directorate", "process", "intent"]


class ChatRequest(BaseModel):
    session_id: UUID | None = None
    message: str = Field(min_length=1, max_length=500)
    directorate: str | None = Field(default=None, min_length=1, max_length=150)
    document_id: UUID | None = None

    @field_validator("message", "directorate", mode="before")
    @classmethod
    def normalize(cls, value):
        return normalize_search_text(value)

    @field_validator("directorate")
    @classmethod
    def validate_directorate(cls, value):
        return validate_search_filter(value)


class Filters(BaseModel):
    directorate: str | None = None
    document_id: UUID | None = None
    section: str | None = None
    heading: str | None = None


class Option(BaseModel):
    label: str
    filters: Filters = Field(default_factory=Filters)
    source_urls: list[str] = Field(default_factory=list)


class Clarification(BaseModel):
    field: ClarificationField
    question: str
    options: list[Option] = Field(min_length=2, max_length=6)


class ResolvedClarification(BaseModel):
    field: ClarificationField
    option: str
    reply: str


class DialogState(BaseModel):
    status: DialogStatus = "awaiting_user"
    original_question: str | None = None
    search_query: str | None = None
    latest_question: str | None = None
    parameters: Filters = Field(default_factory=Filters)
    clarifications: list[ResolvedClarification] = Field(default_factory=list)
    pending: Clarification | None = None
    clarification_count: int = 0
    deferred_message: str | None = None
    deferred_filters: Filters | None = None
    search_metadata: SearchMetadata | None = None
    citations: list[Citation] = Field(default_factory=list)


class ChatResponse(BaseModel):
    session_id: UUID
    session_token: str | None = None
    status: DialogStatus
    action: DialogAction
    message: str
    answer: str | None = None
    clarification: Clarification | None = None
    citations: list[Citation] = Field(default_factory=list)
    search_metadata: SearchMetadata | None = None
    state: DialogState


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    message: str
    created_at: datetime
    response: ChatResponse | None = None


class ChatHistory(BaseModel):
    session_id: UUID
    created_at: datetime
    last_message_at: datetime
    state: DialogState
    messages: list[HistoryMessage]
