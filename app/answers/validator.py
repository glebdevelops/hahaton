import re
from collections.abc import Mapping
from uuid import UUID

from pydantic import ValidationError

from app.answers.context import ContextSource, within_scope
from app.answers.models import AnswerRequest, Citation, Claim, DraftAnswer
from app.core.llm import ChatError
from app.database.repository import Repository


NUMBERED_REFERENCE = re.compile(
    r"(?:\b(?:подпункт\w*|пункт\w*|раздел\w*|пп?\.)\s*|§\s*)"
    r"(?:№\s*)?(\d+(?:\.\d+)*)(?![\d.]*\d)", re.IGNORECASE,
)
INLINE_CITATION = re.compile(r"\[\d+\]|\]\([^)]*\)|https?://", re.IGNORECASE)


def invalid_answer() -> ChatError:
    return ChatError(
        "unverified_answer", "Ответ модели не прошёл проверку структуры или источников.", 502,
    )


class AnswerValidator:
    def __init__(self, repository: Repository):
        self.repository = repository

    def validate(
        self, raw: str, context: Mapping[str, ContextSource], request: AnswerRequest,
    ) -> tuple[DraftAnswer, list[Claim], list[Citation]]:
        try:
            draft = DraftAnswer.model_validate_json(raw)
        except ValidationError as exc:
            raise invalid_answer() from exc
        if draft.status == "insufficient_evidence":
            if draft.claims:
                raise invalid_answer()
            return draft, [], []
        if not draft.claims:
            raise invalid_answer()

        labels = {item.source for claim in draft.claims for item in claim.evidence}
        if not labels.issubset(context):
            raise invalid_answer()
        sources = {label: context[label] for label in labels}
        current = self._current_fragments([source.result.fragment_id for source in sources.values()])
        for source in sources.values():
            row = source.result
            expected = (str(row.document_id), row.document_name, row.directorate,
                        row.sha256, row.section_number, row.heading, row.location, row.text)
            if not within_scope(request, row) or current.get(row.fragment_id) != expected:
                raise invalid_answer()

        citations: dict[tuple[UUID, str], Citation] = {}
        claims = []
        for claim in draft.claims:
            references: dict[UUID, None] = {}
            citation_numbers: dict[int, None] = {}
            directorates = set()
            for item in claim.evidence:
                source = sources[item.source]
                row = source.result
                quote = item.exact_quote
                if not quote.strip() or quote not in source.excerpt:
                    raise invalid_answer()
                key = row.fragment_id, quote
                if key not in citations:
                    citations[key] = Citation(
                        number=len(citations) + 1, fragment_id=row.fragment_id,
                        document_id=row.document_id, document_name=row.document_name,
                        directorate=row.directorate, section_number=row.section_number,
                        heading=row.heading, exact_quote=quote, source_url=f"/api/documents/{row.document_id}",
                        location=row.location, sha256=row.sha256,
                    )
                directorates.add(row.directorate)
                references[row.fragment_id] = None
                citation_numbers[citations[key].number] = None
            section_numbers = {sources[item.source].result.section_number for item in claim.evidence}
            if (
                len(directorates) != 1 or INLINE_CITATION.search(claim.text)
                or not set(NUMBERED_REFERENCE.findall(claim.text)).issubset(section_numbers)
            ):
                raise invalid_answer()
            claims.append(Claim(text=claim.text, fragment_ids=list(references), citation_numbers=list(citation_numbers)))

        if draft.status == "conflicting_evidence" and (
            len({claim.text for claim in claims}) < 2
            or len({citation.fragment_id for citation in citations.values()}) < 2
        ):
            raise invalid_answer()
        return draft, claims, list(citations.values())

    def _current_fragments(self, fragment_ids: list[UUID]) -> dict:
        placeholders = ", ".join("?" for _ in fragment_ids)
        with self.repository.connection() as connection:
            rows = connection.execute(f"""
                SELECT f.id, d.id, d.filename, d.directorate, d.sha256,
                       f.clause_number, f.heading, f.location, f.text
                  FROM fragments f JOIN documents d ON d.id = f.document_id
                 WHERE f.id IN ({placeholders})
                """, tuple(map(str, fragment_ids))).fetchall()
        return {UUID(row[0]): tuple(row)[1:] for row in rows}
