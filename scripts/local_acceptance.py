"""Exercise an already running local agent and Ollama against the existing corpus."""

import argparse
import json
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import UUID, uuid4

# Direct script execution on Windows adds scripts/, rather than the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, TypeAdapter, ValidationError

from app.answers.models import AnswerRequest, AnswerResponse, Citation
from app.answers.provider import OllamaChatProvider
from app.core.config import Settings
from app.core.llm import ChatError, Message
from app.core.models import DocumentDetail, DocumentSummary
from app.core.ollama import NoRedirect, canonical_model
from app.dialog.models import ChatHistory, ChatRequest, ChatResponse, DialogState
from app.embeddings.indexer import IndexStatus
from app.embeddings.provider import EmbeddingError, OllamaEmbeddingProvider
from app.search.models import SearchRequest, SearchResponse


class AcceptanceError(Exception):
    pass


class SkipCheck(Exception):
    pass


def require(condition: Any, message: str) -> None:
    if not condition:
        raise AcceptanceError(message)


def local_url(value: str) -> str:
    parsed = urlsplit(value)
    require(
        parsed.scheme in {"http", "https"}
        and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        and parsed.username is None and parsed.password is None
        and not parsed.query and not parsed.fragment and parsed.path in {"", "/"},
        "Only local HTTP(S) origins are supported (localhost, 127.0.0.1 or ::1).",
    )
    return value.rstrip("/")


class LocalHTTP:
    def __init__(self, base_url: str, timeout: float):
        self.base_url = local_url(base_url)
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, path: str, body: BaseModel | None = None, token: str | None = None) -> Any:
        method = "POST" if body is not None else "GET"
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
            data = body.model_dump_json(exclude_none=True).encode("utf-8")
        if token is not None:
            headers["X-Chat-Token"] = token
        request = Request(self.base_url + path, method=method, data=data, headers=headers)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            exc.close()
            raise AcceptanceError(f"{method} {path}: HTTP {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise AcceptanceError(f"{method} {path}: local service unavailable or timed out") from exc
        except ValueError as exc:
            raise AcceptanceError(f"{method} {path}: invalid JSON response") from exc


@dataclass(frozen=True)
class CorpusCase:
    document: DocumentDetail
    query: str
    phrase: str

    @property
    def scope(self) -> dict:
        return {"document_id": self.document.id, "directorate": self.document.directorate}


class Acceptance:
    def __init__(self, settings: Settings, args: argparse.Namespace):
        self.settings = settings
        self.args = args
        self.chat_url = local_url(str(settings.ollama_base_url))
        self.embed_url = local_url(str(settings.ollama_url))
        timeout = args.timeout or settings.ollama_chat_timeout + settings.embedding_timeout + 15
        self.api = LocalHTTP(args.base_url, timeout)
        self.case: CorpusCase | None = None
        self.index: IndexStatus | None = None
        self.session: ChatResponse | None = None
        self.documents: dict[str, DocumentDetail] = {}

    @staticmethod
    def require_qwen_model(url: str, model: str, family: str, timeout: float):
        tag = canonical_model(model)
        require(tag.rsplit(":", 1)[0] == family, f"Configured model must be from the {family} family.")
        tags = LocalHTTP(url, timeout).request("/api/tags")
        require(isinstance(tags, dict) and isinstance(tags.get("models"), list), "Invalid Ollama model list.")
        installed = {
            canonical_model(name)
            for item in tags["models"] if isinstance(item, dict)
            for name in (item.get("model"), item.get("name")) if isinstance(name, str)
        }
        require(tag in installed, f"Model is absent in local Ollama: {model}")

    def ollama_embeddings(self) -> str:
        settings = self.settings
        model = settings.embedding_model
        self.require_qwen_model(self.embed_url, model, "qwen3-embedding", settings.embedding_timeout)
        provider = OllamaEmbeddingProvider(
            self.embed_url, model, settings.embedding_dimension, settings.embedding_timeout,
        )
        vectors = provider.embed(["Проверка локальных векторов", "Локальный поиск по документам"])
        return f"{model}, {len(vectors)} vectors, dimension {settings.embedding_dimension}"

    def ollama_chat(self) -> str:
        settings = self.settings
        model = settings.ollama_chat_model
        self.require_qwen_model(self.chat_url, model, "qwen3", settings.ollama_chat_timeout)
        provider = OllamaChatProvider(
            self.chat_url, model, settings.ollama_chat_timeout,
            {"temperature": 0, "num_ctx": settings.ollama_chat_num_ctx, "num_predict": 64},
        )
        schema = {"type": "object", "properties": {"ready": {"type": "boolean"}}, "required": ["ready"]}
        raw = provider.generate([Message(role="user", content="Return a JSON object with ready set to true.")], schema)
        data = json.loads(raw)
        require(isinstance(data, dict) and data.get("ready") is True, "Qwen3 chat probe did not return ready=true.")
        return model

    def health(self) -> str:
        require(self.api.request("/health") == {"status": "ok"}, "FastAPI or its database is unhealthy.")
        return "FastAPI and SQLite"

    def document(self, document_id: str, *, refresh: bool = False) -> DocumentDetail:
        if refresh or document_id not in self.documents:
            data = self.api.request(f"/api/documents/{document_id}")
            self.documents[document_id] = DocumentDetail.model_validate(data)
        return self.documents[document_id]

    def corpus(self) -> str:
        documents = TypeAdapter(list[DocumentSummary]).validate_python(self.api.request("/api/documents"))
        selected = [
            doc for doc in documents
            if (self.args.document_id is None or doc.id == str(self.args.document_id))
            and (self.args.directorate is None or doc.directorate == self.args.directorate)
        ]
        require(selected, "No imported documents match the requested filters. Import documents before running.")
        for summary in selected:
            doc = self.document(summary.id)
            for fragment in sorted(doc.fragments, key=lambda item: not bool(item.clause_number)):
                if fragment.kind == "heading":
                    continue
                # Preserve spacing and punctuation so the generated FTS phrase exists in the corpus.
                match = re.search(r"[^\W\d_]{3,}(?:[^\S\n]+[^\W\d_]{2,}){2,4}", fragment.text[:1000])
                if match:
                    phrase = match.group()
                    query = SearchRequest(query=self.args.query or f"Что сказано в документе о фразе «{phrase}»?").query
                    self.case = CorpusCase(doc, query, phrase)
                    return f"{len(documents)} document(s); selected a source fragment"
        raise AcceptanceError("Imported documents do not contain a usable text fragment.")

    def embedding_status(self) -> str:
        status = IndexStatus.model_validate(self.api.request("/api/embeddings/status"))
        require(
            (status.model, status.dimension) == (self.settings.embedding_model, self.settings.embedding_dimension),
            "FastAPI embedding configuration differs from the local settings.",
        )
        self.index = status
        require(status.indexed_fragments > 0, "No stored vectors for the configured model. Index manually before testing.")
        require(not status.running, "Embedding indexing is running. Wait for it to finish and rerun.")
        return f"{status.state}, {status.indexed_fragments}/{status.total_fragments} fragments indexed"

    def need_case(self) -> CorpusCase:
        if self.case is None:
            raise SkipCheck("No suitable imported source selected.")
        return self.case

    def search(self, mode: str) -> str:
        case = self.need_case()
        if mode != "keyword" and self.index and not self.index.indexed_fragments:
            raise SkipCheck("No stored vectors for semantic retrieval.")
        request = SearchRequest(mode=mode, query=case.query, limit=10, **case.scope)
        result = SearchResponse.model_validate(self.api.request("/api/search", request))
        require(
            result.requested_mode == result.used_mode == mode and not result.fallback,
            f"Expected {mode}; got {result.used_mode} ({result.fallback_reason or 'no fallback reason'}).",
        )
        require(result.results, "Search returned no fragments for the selected source.")
        fragments = {UUID(fragment.id): fragment for fragment in case.document.fragments}
        seen = set()
        for row in result.results:
            source = fragments.get(row.fragment_id)
            require(
                row.document_id == UUID(case.document.id) and row.directorate == case.document.directorate
                and source is not None and row.text == source.text and row.sha256 == case.document.sha256,
                "Search result differs from the selected source document.",
            )
            require(row.fragment_id not in seen, "Search returned duplicate fragments.")
            seen.add(row.fragment_id)
        metric = {"keyword": "keyword_score", "semantic": "semantic_score", "hybrid": "fusion_score"}[mode]
        require(all(getattr(row, metric) is not None for row in result.results), f"Missing {metric}.")
        if mode == "hybrid":
            require(any(row.semantic_score is not None for row in result.results), "Hybrid result lacks semantic hits.")
            require(any(row.keyword_score is not None for row in result.results), "Hybrid result lacks keyword hits.")
        return f"{len(result.results)} fragment(s)"

    def verify_citations(self, citations: list[Citation], case: CorpusCase | None = None) -> None:
        require(citations, "No citations returned.")
        for citation in citations:
            doc = self.document(str(citation.document_id), refresh=True)
            fragment = next((fragment for fragment in doc.fragments if fragment.id == str(citation.fragment_id)), None)
            require(
                doc.id == str(citation.document_id)
                and (case is None or doc.id == case.document.id)
                and citation.document_name == doc.filename and citation.directorate == doc.directorate
                and citation.sha256 == doc.sha256 and fragment is not None
                and citation.section_number == fragment.clause_number and citation.heading == fragment.heading
                and citation.location == fragment.location and citation.source_url == fragment.source_url
                and bool(citation.exact_quote.strip()) and citation.exact_quote in fragment.text,
                "Citation, quotation or document revision does not match the source.",
            )

    def answer(self) -> str:
        case = self.need_case()
        request = AnswerRequest(query=case.query, search_mode="keyword", **case.scope)
        response = AnswerResponse.model_validate(self.api.request("/api/answers", request))
        require(response.status == "answered" and response.answer.strip(), f"Expected answered, got {response.status}.")
        self.verify_citations(response.citations, case)
        by_number = {citation.number: citation for citation in response.citations}
        require(response.claims and len(by_number) == len(response.citations), "Missing claims or duplicate citations.")
        for claim in response.claims:
            require(
                claim.citation_numbers and set(claim.citation_numbers) <= by_number.keys()
                and set(claim.fragment_ids) == {by_number[number].fragment_id for number in claim.citation_numbers}
                and all(f"[{number}]" in response.answer for number in claim.citation_numbers),
                "A claim lacks matching inline citations.",
            )
        return f"{len(response.citations)} verified quotation(s)"

    def insufficient(self) -> str:
        request = AnswerRequest(query=f'"{uuid4().hex}"', search_mode="keyword")
        response = AnswerResponse.model_validate(self.api.request("/api/answers", request))
        require(
            response.status == "insufficient_evidence" and not response.citations and not response.claims
            and bool(response.reason) and response.search_metadata.context_fragments == 0,
            "A query with no lexical hits did not produce a clean insufficient_evidence response.",
        )
        return "no sources; no citations"

    def model_abstention(self) -> str:
        case = self.need_case()
        query = self.args.missing_query or (
            f"Какой серийный номер устройства {uuid4().hex} указан рядом с «{case.phrase}»?"
        )
        response = AnswerResponse.model_validate(self.api.request(
            "/api/answers", AnswerRequest(query=query, search_mode="keyword", **case.scope),
        ))
        require(response.search_metadata.context_fragments > 0, "The abstention probe did not reach the model.")
        require(
            response.status == "insufficient_evidence" and not response.citations and not response.claims,
            f"Expected insufficient_evidence despite retrieved context, got {response.status}.",
        )
        return "model abstained with retrieved context"

    def create_dialog(self) -> str:
        # Keep session and history checks independent of successful model generation.
        request = ChatRequest(message="Есть ли сведения в указанном документе?", document_id=uuid4())
        response = ChatResponse.model_validate(self.api.request("/api/chat", request))
        require(
            response.session_token and response.state.original_question == request.message
            and response.status == "insufficient_evidence",
            "Expected a new session with no matching sources.",
        )
        self.session = response
        return "session created"

    def chat_answer(self) -> str:
        case = self.need_case()
        request = ChatRequest(message=case.query, **case.scope)
        response = ChatResponse.model_validate(self.api.request("/api/chat", request))
        require(response.session_token and response.state.original_question == request.message, "Invalid new session.")
        require(response.status == "answered" and response.answer, f"Expected answered, got {response.status}.")
        self.verify_citations(response.citations, case)
        return f"{len(response.citations)} verified quotation(s)"

    def history(self, session: ChatResponse) -> ChatHistory:
        client = LocalHTTP(self.api.base_url, self.api.timeout)
        return ChatHistory.model_validate(client.request(f"/api/chat/{session.session_id}", token=session.session_token))

    def clarification(self) -> str:
        if self.args.clarification_query:
            request = ChatRequest(message=self.args.clarification_query)
            first = ChatResponse.model_validate(self.api.request("/api/chat", request))
            pending = first
            reply = self.args.clarification_reply
            expected_messages = 4
        else:
            if self.session is None:
                raise SkipCheck("No session available for the intent clarification.")
            first = self.session
            pending = ChatResponse.model_validate(self.api.request(
                "/api/chat",
                ChatRequest(session_id=first.session_id, message=f"Метка {uuid4().hex}", document_id=uuid4()),
                token=first.session_token,
            ))
            reply = "1"
            expected_messages = 6

        require(first.session_token, "Chat did not issue a session token.")
        require(
            pending.status == "awaiting_clarification" and pending.action == "CLARIFY" and pending.clarification,
            "Expected an actual clarification question.",
        )
        expected_fields = {"directorate", "process"} if self.args.clarification_query else {"intent"}
        require(pending.clarification.field in expected_fields, "Unexpected clarification type.")
        require(self.history(first).state.pending == pending.clarification, "Pending question was not restored.")
        result = ChatResponse.model_validate(self.api.request(
            "/api/chat", ChatRequest(session_id=first.session_id, message=reply), token=first.session_token,
        ))
        require(result.session_id == first.session_id and not result.session_token, "Session scope changed.")
        if self.args.clarification_query:
            require(
                result.status == "answered" and result.state.original_question == request.message
                and result.state.clarifications
                and result.state.clarifications[-1].field == pending.clarification.field,
                f"The reply did not resolve the clarification to a cited answer (status {result.status}).",
            )
            self.verify_citations(result.citations)
        else:
            require(
                result.status == "insufficient_evidence" and result.state.pending is None
                and result.state.original_question != first.state.original_question,
                "The intent choice did not start a new topic.",
            )
        self.verify_history(first, result, expected_messages)
        return f"{pending.clarification.field} resolved; {expected_messages} persisted messages"

    def verify_history(self, first: ChatResponse, latest: ChatResponse, count: int) -> None:
        history = self.history(first)
        require(history.session_id == first.session_id and history.state == latest.state, "History state differs.")
        require(
            [message.role for message in history.messages] == ["user", "assistant"] * (count // 2)
            and history.messages[-1].response == latest.model_copy(update={"session_token": None})
            and all(not entry.response or not entry.response.session_token for entry in history.messages),
            "History order, final response or session token handling differs.",
        )
        # A separate read-only connection confirms the history survives beyond the serving process.
        uri = self.settings.database_path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            row = connection.execute("SELECT state FROM dialog_sessions WHERE id = ?", (str(first.session_id),)).fetchone()
            persisted = connection.execute(
                "SELECT count(*) FROM dialog_messages WHERE session_id = ?", (str(first.session_id),),
            ).fetchone()[0]
        finally:
            connection.close()
        require(
            row is not None and DialogState.model_validate_json(row[0]) == latest.state and persisted == count,
            "History was not found in the SQLite file configured for this run.",
        )

    def persisted_dialog(self) -> str:
        if self.session is None:
            raise SkipCheck("No session available for the history check.")
        self.verify_history(self.session, self.session, 2)
        return "history verified through a fresh HTTP client and read-only SQLite"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running FastAPI origin")
    parser.add_argument("--timeout", type=float, help="HTTP timeout for FastAPI requests in seconds")
    parser.add_argument("--directorate", help="Scope the main search and answer checks to this directorate")
    parser.add_argument("--document-id", type=UUID, help="Scope the main checks to a known document")
    parser.add_argument("--query", help="Known answerable question with lexical hits in the chosen source")
    parser.add_argument("--missing-query", help="Question returning context that does not actually answer it")
    parser.add_argument("--clarification-query", help="Corpus-specific question that triggers directorate or process clarification")
    parser.add_argument("--clarification-reply", help="Reply that resolves the corpus-specific clarification")
    args = parser.parse_args()
    if bool(args.clarification_query) != bool(args.clarification_reply):
        parser.error("--clarification-query and --clarification-reply must be used together")
    if args.timeout is not None and not 0 < args.timeout <= 3600:
        parser.error("--timeout must be positive and at most 3600 seconds")
    try:
        checks = Acceptance(Settings(), args)
    except (AcceptanceError, ValidationError, ValueError) as exc:
        print(f"FAIL configuration: {exc if isinstance(exc, AcceptanceError) else 'invalid settings or URL'}")
        return 1
    scenarios = [
        ("FastAPI /health", checks.health),
        ("Ollama Qwen3 embeddings", checks.ollama_embeddings),
        ("Ollama Qwen3 chat", checks.ollama_chat),
        ("Imported corpus", checks.corpus),
        ("Stored embeddings", checks.embedding_status),
        ("Keyword search", lambda: checks.search("keyword")),
        ("Semantic search", lambda: checks.search("semantic")),
        ("Hybrid search", lambda: checks.search("hybrid")),
        ("Answer and citations", checks.answer),
        ("Insufficient evidence without hits", checks.insufficient),
        ("Model abstention with retrieved context", checks.model_abstention),
        ("Chat creation", checks.create_dialog),
        ("Chat answer and citations", checks.chat_answer),
        ("Persisted chat history", checks.persisted_dialog),
        ("Clarification and continuation", checks.clarification),
    ]
    counts = dict.fromkeys(("PASS", "FAIL", "SKIP"), 0)
    started = perf_counter()
    for name, check in scenarios:
        before = perf_counter()
        try:
            result, message = "PASS", check()
        except SkipCheck as exc:
            result, message = "SKIP", str(exc)
        except (AcceptanceError, EmbeddingError, ChatError) as exc:
            result, message = "FAIL", str(exc)
        except (ValidationError, json.JSONDecodeError):
            result, message = "FAIL", "Response does not match the expected schema."
        except sqlite3.Error as exc:
            result, message = "FAIL", f"Local SQLite check failed ({type(exc).__name__})."
        except Exception as exc:
            result, message = "FAIL", f"Unexpected {type(exc).__name__}."
        counts[result] += 1
        print(f"{result} {perf_counter() - before:7.2f}s  {name}: {message}", flush=True)

    overall = "FAIL" if counts["FAIL"] else "SKIP" if counts["SKIP"] else "PASS"
    print(f"{overall} total {perf_counter() - started:.2f}s "
          f"({counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped)")
    return {"PASS": 0, "FAIL": 1, "SKIP": 2}[overall]


if __name__ == "__main__":
    raise SystemExit(main())
