from datetime import UTC, datetime

from app.answers.models import AnswerRequest, SearchMetadata
from app.answers.service import AnswerService, INSUFFICIENT
from app.dialog.intent import classify
from app.dialog.models import (
    ChatRequest, ChatResponse, Clarification, DialogState, Filters, Option, ResolvedClarification,
)
from app.dialog.planner import ClarificationPlanner, choose, stated_option
from app.dialog.store import DialogStore, Session

MAX_CLARIFICATIONS = 3
INTENT_OPTIONS = [Option(label="Новый вопрос"), Option(label="Продолжение текущего вопроса")]


class DialogService:
    def __init__(self, store: DialogStore, answers: AnswerService, planner: ClarificationPlanner):
        self.store = store
        self.answers = answers
        self.planner = planner

    def chat(self, request: ChatRequest, token: str | None) -> ChatResponse:
        received_at = datetime.now(UTC)
        session = self.store.open(request.session_id, token)
        result = self._handle(session, request)
        self.store.save(session, request.message, result, received_at)
        return result

    def _handle(self, session: Session, request: ChatRequest) -> ChatResponse:
        state = session.state
        filters = Filters(directorate=request.directorate, document_id=request.document_id)
        intent, message = classify(request.message)
        if not state.original_question or intent == "new":
            return self._new_topic(session, message, filters)

        if state.pending:
            pending = state.pending
            selection = choose(pending, message, filters)
            if selection is not None:
                state.clarifications.append(ResolvedClarification(
                    field=pending.field, option=selection.label, reply=request.message,
                ))
                state.pending = None
                if pending.field == "intent":
                    deferred = state.deferred_message or message
                    deferred_filters = state.deferred_filters or filters
                    if selection.label == INTENT_OPTIONS[0].label:
                        return self._new_topic(session, deferred, deferred_filters)
                    return self._followup(session, state, deferred, deferred_filters, reset_count=False)
                state.parameters = self._merge_filters(state.parameters, selection.filters)
                state.parameters = self._merge_filters(state.parameters, filters)
                return self._search(session, state)

            if intent == "followup" and pending.field != "intent":
                # Re-evaluate using the continued question without inheriting a pending choice.
                return self._followup(session, state, message, filters, reset_count=False)
            return self._clarify(
                session, state, pending, message=f"Не удалось однозначно выбрать вариант. {pending.question}",
            )

        if intent == "followup":
            return self._followup(session, state, message, filters, reset_count=True)
        if state.status == "insufficient_evidence" and state.clarification_count >= MAX_CLARIFICATIONS:
            return self._response(session, state, INSUFFICIENT + " Если тема изменилась, начните с «Новый вопрос:».")

        state.deferred_message = message
        state.deferred_filters = filters
        state.clarification_count = 0
        state.search_metadata = None
        state.citations = []
        return self._clarify(session, state, Clarification(
            field="intent", question="Это новый вопрос или продолжение текущего?", options=INTENT_OPTIONS,
        ))

    def _new_topic(self, session: Session, message: str, filters: Filters) -> ChatResponse:
        state = DialogState(original_question=message, search_query=message, parameters=filters)
        return self._search(session, state)

    def _followup(
        self, session: Session, state: DialogState, message: str, filters: Filters, *, reset_count: bool,
    ) -> ChatResponse:
        previous = state.search_query or ""
        # Keep the immediate question intact and retain a bounded amount of prior user wording.
        state.search_query = f"{previous[:max(0, 499 - len(message))].rstrip()} {message}".strip()
        state.latest_question = message
        state.parameters = self._merge_filters(state.parameters, filters)
        if reset_count:
            state.clarification_count = 0
        state.pending = None
        state.deferred_message = None
        state.deferred_filters = None
        return self._search(session, state)

    def _search(self, session: Session, state: DialogState) -> ChatResponse:
        params = state.parameters
        request = AnswerRequest(
            query=state.search_query, directorate=params.directorate, document_id=params.document_id,
            search_mode="hybrid", limit=10,
        )
        search = self.answers.retrieve(request, section=params.section, heading=params.heading)
        state.search_metadata = SearchMetadata(
            **search.model_dump(exclude={"results"}), retrieved_fragments=len(search.results), context_fragments=0,
        )
        state.citations = []
        clarification = self.planner.plan(request.query, search.results, state)
        if clarification:
            stated = stated_option(clarification, request.query)
            if stated:
                state.parameters = self._merge_filters(params, stated.filters)
                return self._search(session, state)
            return self._clarify(session, state, clarification)

        result = self.answers.answer_from_search(request, search, latest_question=state.latest_question)
        state.status = result.status
        state.search_metadata = result.search_metadata
        state.citations = result.citations
        message = result.answer
        return self._response(
            session, state, message,
            answer=message if result.status in {"answered", "conflicting_evidence"} else None,
        )

    def _clarify(
        self, session: Session, state: DialogState, clarification: Clarification, *, message: str | None = None,
    ) -> ChatResponse:
        if state.clarification_count >= MAX_CLARIFICATIONS:
            state.status = "insufficient_evidence"
            state.pending = None
            state.deferred_message = None
            state.deferred_filters = None
            return self._response(session, state, INSUFFICIENT + " Не удалось однозначно уточнить запрос.")
        state.clarification_count += 1
        state.status = "awaiting_clarification"
        state.pending = clarification
        return self._response(session, state, message or clarification.question)

    @staticmethod
    def _merge_filters(previous: Filters, changes: Filters) -> Filters:
        if changes.directorate and previous.directorate != changes.directorate:
            previous = Filters()
        if changes.document_id and previous.document_id != changes.document_id:
            previous = Filters(directorate=previous.directorate)
        return previous.model_copy(update=changes.model_dump(exclude_none=True))

    @staticmethod
    def _response(session: Session, state: DialogState, message: str, answer: str | None = None) -> ChatResponse:
        return ChatResponse(
            session_id=session.id, session_token=session.new_token,
            status=state.status, action="CLARIFY" if state.pending else "ANSWER", message=message,
            answer=answer, clarification=state.pending, citations=state.citations,
            search_metadata=state.search_metadata, state=state,
        )
