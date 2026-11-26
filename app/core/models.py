from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

FragmentKind = Literal["heading", "paragraph", "list_item", "table"]


class Section(BaseModel):
    level: int
    title: str
    number: str | None = None


@dataclass(frozen=True)
class ExtractedFragment:
    kind: FragmentKind
    text: str
    sections: tuple[Section, ...]
    clause_number: str | None
    heading: str | None
    location: str
    anchor: str
    list_level: int | None = None
    marker: str | None = None


class DocumentSummary(BaseModel):
    id: str
    filename: str
    directorate: str
    sha256: str
    fragment_count: int


class DocumentFragment(BaseModel):
    id: str
    document_id: str
    kind: FragmentKind
    text: str
    sections: list[Section]
    clause_number: str | None
    heading: str | None
    location: str
    list_level: int | None
    marker: str | None
    source_url: str


class DocumentDetail(DocumentSummary):
    fragments: list[DocumentFragment] = Field(default_factory=list)


class IngestResult(DocumentSummary):
    indexing_run_id: int
    result: Literal["indexed", "unchanged"]
