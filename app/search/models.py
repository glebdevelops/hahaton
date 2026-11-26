import unicodedata
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.core.models import Section


SearchMode = Literal["keyword", "semantic", "hybrid"]


def normalize_search_text(value):
    return unicodedata.normalize("NFC", value).strip() if isinstance(value, str) else value


def validate_search_filter(value):
    if value is not None and any(ord(char) < 32 for char in value):
        raise ValueError("Control characters are not allowed in filters")
    return value


class SearchRequest(BaseModel):
    mode: SearchMode = "hybrid"
    query: str = Field(min_length=1, max_length=500)
    directorate: str | None = Field(default=None, min_length=1, max_length=150)
    document_id: UUID | None = None
    section: str | None = Field(default=None, min_length=1, max_length=100)
    limit: int = Field(default=10, ge=1, le=50, strict=True)

    @field_validator("query", "directorate", "section", mode="before")
    @classmethod
    def normalize(cls, value):
        return normalize_search_text(value)

    @field_validator("directorate", "section")
    @classmethod
    def validate_filter(cls, value):
        return validate_search_filter(value)


class ScopedSearchRequest(SearchRequest):
    heading: str | None = None


class SearchResult(BaseModel):
    fragment_id: UUID
    document_id: UUID
    document_name: str
    directorate: str
    section_number: str | None
    heading: str | None
    text: str
    score: float
    sections: list[Section]
    location: str
    source_url: str
    sha256: str


class RankedResult(SearchResult):
    keyword_score: float | None = None
    semantic_score: float | None = None
    fusion_score: float | None = None


class SearchResponse(BaseModel):
    requested_mode: SearchMode
    used_mode: SearchMode
    fallback: bool = False
    fallback_reason: str | None = None
    fallback_message: str | None = None
    results: list[RankedResult]
