from pathlib import Path

from app.answers.context import build_context
from app.answers.models import AnswerRequest, AnswerResponse, DraftAnswer, SearchMetadata
from app.answers.validator import AnswerValidator
from app.core.llm import LanguageModel, Message
from app.search.hybrid import HybridSearch
from app.search.models import ScopedSearchRequest, SearchResponse

SYSTEM_PROMPT = Path(__file__).with_name("system_prompt.txt").read_text(encoding="utf-8")
INSUFFICIENT = "В доступных фрагментах недостаточно подтверждений для ответа."
CONFLICT = "Источники расходятся или не позволяют однозначно определить применимое правило."


class AnswerService:
    def __init__(
        self, search: HybridSearch, chat: LanguageModel, validator: AnswerValidator, context_budget: int,
    ):
        self.search = search
        self.chat = chat
        self.validator = validator
        self.context_budget = context_budget

    def answer(self, request: AnswerRequest) -> AnswerResponse:
        return self.answer_from_search(request, self.retrieve(request))

    def retrieve(
        self, request: AnswerRequest, *, section: str | None = None, heading: str | None = None,
    ) -> SearchResponse:
        return self.search.search(ScopedSearchRequest(
            query=request.query, mode=request.search_mode, directorate=request.directorate,
            document_id=request.document_id, limit=request.limit, section=section, heading=heading,
        ))

    def answer_from_search(
        self, request: AnswerRequest, search: SearchResponse, *, latest_question: str | None = None,
    ) -> AnswerResponse:
        payload, context = build_context(request, search.results, self.context_budget, latest_question=latest_question)
        metadata = SearchMetadata(
            requested_mode=search.requested_mode, used_mode=search.used_mode, fallback=search.fallback,
            fallback_reason=search.fallback_reason, fallback_message=search.fallback_message,
            retrieved_fragments=len(search.results), context_fragments=len(context),
        )
        if not context:
            return AnswerResponse(
                status="insufficient_evidence", answer=INSUFFICIENT,
                reason="Поиск не вернул доступных фрагментов.", search_metadata=metadata,
            )

        raw = self.chat.generate(
            [Message(role="system", content=SYSTEM_PROMPT), Message(role="user", content=payload)],
            DraftAnswer.model_json_schema(),
        )
        draft, claims, citations = self.validator.validate(raw, context, request)
        if draft.status == "insufficient_evidence":
            return AnswerResponse(
                status=draft.status, answer=INSUFFICIENT,
                reason="В найденных фрагментах нет прямого подтверждения.", search_metadata=metadata,
            )

        lines = [CONFLICT] if draft.status == "conflicting_evidence" else []
        show_scope = len({source.result.directorate for source in context.values()}) > 1
        for claim in claims:
            scope = citations[claim.citation_numbers[0] - 1].directorate
            prefix = f"{scope} — " if show_scope else ""
            refs = " ".join(f"[{number}]" for number in claim.citation_numbers)
            lines.append(f"{prefix}{claim.text} {refs}")
        return AnswerResponse(
            status=draft.status, answer="\n".join(lines), claims=claims, citations=citations,
            reason=CONFLICT if draft.status == "conflicting_evidence" else None,
            search_metadata=metadata,
        )
