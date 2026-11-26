from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.search.models import SearchMode, normalize_search_text, validate_search_filter

AnswerStatus = Literal["answered", "insufficient_evidence", "conflicting_evidence"]
MAX_SOURCES = 10

ClaimText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=700)]
QuoteText = Annotated[str, StringConstraints(min_length=1, max_length=1000)]
SourceLabel = Annotated[str, StringConstraints(pattern=r"^S(?:[1-9]|10)$")]


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    directorate: str | None = Field(default=None, min_length=1, max_length=150)
    document_id: UUID | None = None
    search_mode: SearchMode = "hybrid"
    limit: int = Field(default=5, ge=1, le=MAX_SOURCES, strict=True)

    @field_validator("query", "directorate", mode="before")
    @classmethod
    def normalize(cls, value):
        return normalize_search_text(value)

    @field_validator("directorate")
    @classmethod
    def validate_directorate(cls, value):
        return validate_search_filter(value)



class DraftEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: SourceLabel
    exact_quote: QuoteText


class DraftClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: ClaimText
    evidence: list[DraftEvidence] = Field(min_length=1, max_length=3)


class DraftAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: AnswerStatus
    claims: list[DraftClaim] = Field(max_length=6)


class Claim(BaseModel):
    text: str
    fragment_ids: list[UUID]
    citation_numbers: list[int]


class Citation(BaseModel):
    number: int
    fragment_id: UUID
    document_id: UUID
    document_name: str
    directorate: str
    section_number: str | None
    heading: str | None
    exact_quote: str
    source_url: str
    location: str
    sha256: str


class SearchMetadata(BaseModel):
    requested_mode: SearchMode
    used_mode: SearchMode
    fallback: bool
    fallback_reason: str | None
    fallback_message: str | None
    retrieved_fragments: int
    context_fragments: int


class AnswerResponse(BaseModel):
    status: AnswerStatus
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    reason: str | None = None
    search_metadata: SearchMetadata
