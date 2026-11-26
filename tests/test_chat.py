import sqlite3
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.llm import ChatError
from app.database.repository import Repository
from app.dialog.store import SessionChanged
from app.main import create_app
from search_demo import make_document
from test_answers import MockChatProvider, claim, draft

DIGITAL = "Дирекция бизнес-решений цифровых технологий"
SECURITY = "Дирекция информационной безопасности"
PRESALE = "Каков срок подачи заявки на пресейл?"
CLOSE = "Как проходит закрытие проекта?"
MISSING = "Как перенести лицензию между юридическими лицами?"

DAYS = "Срок подачи заявки на пресейл — пять рабочих дней."
SECURITY_DAYS = "Срок подачи заявки на пресейл — два рабочих дня."
PRELIMINARY = "На предварительном этапе закрытие проекта начинается со сверки материалов."
FINAL = "На итоговом этапе закрытие проекта подтверждается учебным актом."
ARCHIVE = "Договор хранится в учебном архиве."
PROCEDURE = "Формуляр заявки хранится у учебного координатора."


def seed(repository):
    cases = [
        (DIGITAL, "Учебный пресейл.docx", [("1. Подача заявки", ["1.1. " + DAYS, "1.2. " + PROCEDURE])]),
        (SECURITY, "Учебный пресейл.docx", [("1. Подача заявки", ["1.1. " + SECURITY_DAYS])]),
        (DIGITAL, "Учебное закрытие.docx", [
            ("2. Предварительное закрытие проекта", ["2.1. " + PRELIMINARY]),
            ("3. Итоговое закрытие проекта", ["3.1. " + FINAL]),
        ]),
        (SECURITY, "Учебный архив.docx", [("4. Хранение договора", ["4.1. " + ARCHIVE])]),
    ]
    return {(name, filename): repository.ingest(filename, name, make_document(*sections))
            for name, filename, sections in cases}


def mocked_chat():
    provider = MockChatProvider()

    def answer_from_context(data):
        for quote in (PROCEDURE, DAYS, SECURITY_DAYS, FINAL, PRELIMINARY, ARCHIVE):
            if quote == PROCEDURE and "формуляр" not in data["question"].casefold():
                continue
            for source in data["sources"]:
                if quote in source["text"]:
                    return draft(claim(source["source"], quote, quote))
        return draft(status="insufficient_evidence")

    provider.respond = answer_from_context
    return provider


@pytest.fixture
def dialog(tmp_path):
    settings = Settings(database_path=tmp_path / "dialog.sqlite3")
    repository = Repository(settings.database_path)
    provider = mocked_chat()
    with TestClient(create_app(settings, chat_provider=provider)) as client:
        docs = seed(repository)
        yield client, provider, repository, settings, docs


def post(client, message, session=None, **params):
    headers = {}
    if session:
        params["session_id"] = session["session_id"]
        headers["X-Chat-Token"] = session["session_token"]
    return client.post("/api/chat", json={"message": message, **params}, headers=headers)


def history(client, session):
    return client.get(f"/api/chat/{session['session_id']}", headers={"X-Chat-Token": session["session_token"]})


def test_scenario_a_presale_clarifies_directorate_and_repeats_search(dialog, monkeypatch):
    client, provider, _, _, _ = dialog
    retrieve = client.app.state.answers.retrieve
    searches = []

    def capture(request, **scope):
        searches.append((request.query, request.directorate, scope))
        return retrieve(request, **scope)

    monkeypatch.setattr(client.app.state.answers, "retrieve", capture)
    first = post(client, PRESALE).raise_for_status().json()
    assert first["status"] == "awaiting_clarification" and first["action"] == "CLARIFY"
    assert first["clarification"]["field"] == "directorate"
    assert {option["label"] for option in first["clarification"]["options"]} == {DIGITAL, SECURITY}
    assert all(option["source_urls"] for option in first["clarification"]["options"])
    assert not provider.calls

    answer = post(client, "Для ДБРЦТ.", first).raise_for_status().json()
    assert answer["status"] == "answered" and answer["action"] == "ANSWER"
    assert answer["session_id"] == first["session_id"] and answer["session_token"] is None
    assert answer["answer"] == DAYS + " [1]"
    assert searches[0][:2] == (PRESALE, None)
    assert searches[1][:2] == (PRESALE, DIGITAL)
    assert answer["state"]["original_question"] == PRESALE
    assert answer["state"]["parameters"]["directorate"] == DIGITAL
    assert answer["state"]["clarifications"][0]["reply"] == "Для ДБРЦТ."
    assert answer["citations"][0]["exact_quote"] == DAYS
    assert answer["citations"][0]["section_number"] == "1.1"
    assert {source["directorate"] for source in provider.calls[-1]["sources"]} == {DIGITAL}
    assert provider.calls[-1]["question"] == PRESALE


def test_scenario_b_process_reply_filters_numbered_section(dialog):
    client, provider, _, _, _ = dialog
    first = post(client, CLOSE).raise_for_status().json()
    assert first["clarification"]["field"] == "process"
    assert len(first["clarification"]["options"]) == 2
    answer = post(client, "Интересует итоговый этап.", first).raise_for_status().json()
    assert answer["status"] == "answered"
    assert answer["citations"][0]["exact_quote"] == FINAL
    assert answer["state"]["original_question"] == CLOSE
    assert answer["state"]["parameters"]["section"] == "3"
    assert all("Итоговое закрытие" in source["heading"] for source in provider.calls[-1]["sources"])


def test_scenario_c_missing_procedure_returns_without_clarification(dialog):
    client, provider, _, _, _ = dialog
    result = post(client, MISSING).raise_for_status().json()
    assert result["status"] == "insufficient_evidence" and result["action"] == "ANSWER"
    assert result["answer"] is None and result["clarification"] is None and not result["citations"]
    assert not provider.calls
    assert len(history(client, result).json()["messages"]) == 2


def test_weak_matches_do_not_trigger_directorate_questions(dialog):
    client, provider, repository, _, _ = dialog
    for directorate in (DIGITAL, SECURITY):
        repository.ingest("Учебное хранение лицензии.docx", directorate, make_document(
            ("Хранение", ["Лицензию хранят в архивной папке."]),
        ))
    provider.respond = lambda _: draft(status="insufficient_evidence")
    result = post(client, MISSING).raise_for_status().json()
    assert result["search_metadata"]["retrieved_fragments"] > 0
    assert result["status"] == "insufficient_evidence" and result["clarification"] is None
    assert len(provider.calls) == 1


def test_history_is_ordered_and_survives_restart_with_pending_question(dialog):
    client, _, _, settings, _ = dialog
    first_response = post(client, PRESALE)
    first = first_response.raise_for_status().json()
    assert first_response.headers["cache-control"] == "no-store"
    with TestClient(create_app(settings, chat_provider=mocked_chat())) as restarted:
        observed = history(restarted, first).raise_for_status().json()
        assert observed["state"]["pending"]["field"] == "directorate"
        assert observed["created_at"] <= observed["last_message_at"]
        assert [m["role"] for m in observed["messages"]] == ["user", "assistant"]
        second = post(restarted, "Для ИБ.", first).raise_for_status().json()
        assert second["status"] == "answered" and second["citations"][0]["exact_quote"] == SECURITY_DAYS
        observed = history(restarted, first).raise_for_status().json()
        assert [m["role"] for m in observed["messages"]] == ["user", "assistant"] * 2
        assert observed["messages"][2]["message"] == "Для ИБ."
        assert all(m["response"] is None or m["response"]["session_token"] is None for m in observed["messages"])
        assert observed["messages"][-1]["response"]["citations"] == second["citations"]
        assert observed["state"]["parameters"]["directorate"] == SECURITY


def test_session_id_alone_and_other_session_tokens_cannot_access_history(dialog):
    client, _, repository, _, _ = dialog
    one = post(client, PRESALE).raise_for_status().json()
    two = post(client, CLOSE).raise_for_status().json()
    assert one["session_id"] != two["session_id"] and one["session_token"] != two["session_token"]
    path = f"/api/chat/{one['session_id']}"
    for headers in ({}, {"X-Chat-Token": two["session_token"]}):
        assert client.get(path, headers=headers).status_code == 404
        response = client.post("/api/chat", json={"session_id": one["session_id"], "message": "Для ИБ"},
                               headers=headers)
        assert response.status_code == 404
    assert client.get(f"/api/chat/{uuid4()}", headers={"X-Chat-Token": one["session_token"]}).status_code == 404
    assert client.get("/api/chat/invalid").status_code == 422
    assert history(client, two).json()["state"]["original_question"] == CLOSE
    assert history(client, one).json()["state"]["original_question"] == PRESALE
    with repository.connection() as connection:
        digest = connection.execute(
            "SELECT token_hash FROM dialog_sessions WHERE id = ?", (one["session_id"],),
        ).fetchone()[0]
    assert len(digest) == 64 and digest != one["session_token"]


def test_ambiguous_reply_is_retried_then_stops_at_limit(dialog):
    client, provider, _, _, _ = dialog
    first = post(client, PRESALE).raise_for_status().json()
    for index, reply in enumerate(("ИБ или ДБРЦТ", "Не могу выбрать", "Не знаю")):
        result = post(client, reply, first).raise_for_status().json()
        assert result["state"]["original_question"] == PRESALE
        assert result["state"]["parameters"]["directorate"] is None
        if index < 2:
            assert result["status"] == "awaiting_clarification"
            assert result["clarification"] == first["clarification"]
        else:
            assert result["status"] == "insufficient_evidence" and result["clarification"] is None
    assert result["state"]["clarification_count"] == 3 and provider.calls == []


def test_known_filters_and_stated_qualifiers_are_not_asked_again(dialog):
    client, _, _, _, _ = dialog
    answered = post(client, PRESALE, directorate=DIGITAL).raise_for_status().json()
    assert answered["status"] == "answered"
    stated = post(client, "Каков срок подачи заявки на пресейл для ИБ?").raise_for_status().json()
    assert stated["status"] == "answered" and stated["state"]["parameters"]["directorate"] == SECURITY
    process = post(client, "Как проходит итоговое закрытие проекта?").raise_for_status().json()
    assert process["status"] == "answered" and process["citations"][0]["exact_quote"] == FINAL


def test_new_standalone_question_replaces_old_filters_or_pending_question(dialog):
    client, _, _, _, docs = dialog
    first = post(client, PRESALE, directorate=DIGITAL, document_id=docs[DIGITAL, "Учебный пресейл.docx"].id)
    initial = first.raise_for_status().json()
    result = post(client, "Где хранится договор?", initial).raise_for_status().json()
    assert result["status"] == "answered" and result["citations"][0]["exact_quote"] == ARCHIVE
    assert result["state"]["parameters"]["directorate"] is None
    assert result["state"]["parameters"]["document_id"] is None
    awaiting = post(client, CLOSE, initial).raise_for_status().json()
    assert awaiting["clarification"]["field"] == "process"
    result = post(client, "Новый вопрос: Где хранится договор?", initial).raise_for_status().json()
    assert result["status"] == "answered" and result["state"]["original_question"] == "Где хранится договор?"


def test_followup_uses_only_user_context_and_rechecks_sources(dialog):
    client, provider, _, _, _ = dialog
    first = post(client, PRESALE, directorate=DIGITAL).raise_for_status().json()
    result = post(client, "В продолжение: Где хранится формуляр заявки?", first).raise_for_status().json()
    assert result["status"] == "answered"
    assert result["state"]["original_question"] == PRESALE
    assert result["state"]["parameters"]["directorate"] == DIGITAL
    assert result["citations"][0]["exact_quote"] == PROCEDURE
    assert DAYS not in provider.calls[-1]["question"]
    assert provider.calls[-1]["latest_question"] == "Где хранится формуляр заявки?"
    assert PRESALE in provider.calls[-1]["question"] and "формуляр" in provider.calls[-1]["question"]


def test_ambiguous_intent_asks_once_and_recovers_new_topic(dialog):
    client, _, _, _, _ = dialog
    first = post(client, PRESALE, directorate=DIGITAL).raise_for_status().json()
    pending = post(client, "Хранение договора", first).raise_for_status().json()
    assert pending["clarification"]["field"] == "intent"
    result = post(client, "Новый вопрос", first).raise_for_status().json()
    assert result["status"] == "answered"
    assert result["state"]["original_question"] == "Хранение договора"
    assert result["state"]["parameters"]["directorate"] is None
    assert result["citations"][0]["exact_quote"] == ARCHIVE


def test_conflicting_rules_are_preserved_without_unnecessary_clarification(dialog):
    client, provider, repository, _, _ = dialog
    alternate = "Срок подачи заявки на пресейл — семь рабочих дней."
    repository.ingest("Учебное дополнение.docx", DIGITAL, make_document(
        ("1. Подача заявки", ["1.1. " + alternate]),
    ))

    def conflict(data):
        claims = [claim(next(source["source"] for source in data["sources"] if quote in source["text"]), quote, quote)
                  for quote in (DAYS, alternate)]
        return draft(*claims, status="conflicting_evidence")

    provider.respond = conflict
    result = post(client, PRESALE, directorate=DIGITAL).raise_for_status().json()
    assert result["status"] == "conflicting_evidence"
    assert {c["exact_quote"] for c in result["citations"]} == {DAYS, alternate}
    assert result["clarification"] is None


@pytest.mark.parametrize(("bad_reply", "status"), [
    (ChatError("ollama_chat_timeout", "Таймаут.", 503), 503),
    (draft(claim("S1", "Недостоверная цитата.", "Недостоверный ответ.")), 502),
])
def test_generation_error_or_bad_citation_does_not_change_state(dialog, bad_reply, status):
    client, provider, _, _, _ = dialog
    first = post(client, PRESALE).raise_for_status().json()

    def respond(_):
        if isinstance(bad_reply, ChatError):
            raise bad_reply
        return bad_reply

    provider.respond = respond
    assert post(client, "Для ДБРЦТ", first).status_code == status
    old = history(client, first).raise_for_status().json()
    assert len(old["messages"]) == 2 and old["state"]["status"] == "awaiting_clarification"


def test_db_error_uses_existing_handler_and_concurrent_write_is_rejected(dialog, monkeypatch):
    client, _, _, _, _ = dialog
    first = post(client, PRESALE).raise_for_status().json()

    def database_error(*args):
        raise sqlite3.OperationalError("test database unavailable")

    store = client.app.state.dialog.store
    monkeypatch.setattr(store, "save", database_error)
    assert post(client, "Для ИБ", first).status_code == 503

    def changed(*args):
        raise SessionChanged

    monkeypatch.setattr(store, "save", changed)
    assert post(client, "Для ИБ", first).status_code == 409
    assert len(history(client, first).json()["messages"]) == 2


def test_answer_endpoint_contract_stays_stateless(dialog):
    client, _, _, _, _ = dialog
    response = client.post("/api/answers", json={"query": PRESALE, "directorate": DIGITAL}).raise_for_status().json()
    assert set(response) == {"status", "answer", "claims", "citations", "reason", "search_metadata"}
    assert response["status"] == "answered"


def test_retry_limit_does_not_restart_on_another_ambiguous_reply(dialog):
    client, provider, _, _, _ = dialog
    first = post(client, PRESALE).raise_for_status().json()
    for _ in range(4):
        result = post(client, "Не знаю", first).raise_for_status().json()
    assert result["status"] == "insufficient_evidence" and result["clarification"] is None
    assert result["state"]["clarification_count"] == 3 and provider.calls == []


def test_unnumbered_heading_limits_followup_to_one_process(dialog):
    client, provider, repository, _, _ = dialog
    repository.ingest("Учебная выдача.docx", DIGITAL, make_document(
        ("Первичная выдача", ["Выдача пропуска начинается с проверки."]),
        ("Повторная выдача", ["Выдача пропуска включает сверку журнала."]),
    ))
    first = post(client, "Как проходит выдача пропуска?", directorate=DIGITAL).raise_for_status().json()
    assert first["clarification"]["field"] == "process"
    provider.respond = lambda _: draft(status="insufficient_evidence")
    result = post(client, "Повторная", first).raise_for_status().json()
    assert result["state"]["parameters"]["section"] is None
    assert result["state"]["parameters"]["heading"] == "Повторная выдача"
    assert {source["heading"] for source in provider.calls[-1]["sources"]} == {"Повторная выдача"}
