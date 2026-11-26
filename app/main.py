import logging
import sqlite3
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.answers.provider import OllamaChatProvider
from app.answers.service import AnswerService
from app.answers.validator import AnswerValidator
from app.api.answers import router as answers_router
from app.api.chat import router as chat_router
from app.api.documents import router
from app.api.embeddings import router as embeddings_router
from app.api.search import router as search_router
from app.core.config import Settings
from app.core.llm import LanguageModel
from app.database.repository import Repository
from app.dialog.planner import ClarificationPlanner
from app.dialog.service import DialogService
from app.dialog.store import DialogStore
from app.embeddings.indexer import EmbeddingIndexer
from app.embeddings.provider import EmbeddingProvider, OllamaEmbeddingProvider
from app.search.hybrid import HybridSearch
from app.search.semantic import SemanticSearch
from app.search.service import FullTextSearch

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    chat_provider: LanguageModel | None = None,
) -> FastAPI:
    config = settings or Settings()
    repository = Repository(config.database_path)
    provider = embedding_provider if embedding_provider is not None else OllamaEmbeddingProvider(
        str(config.ollama_url), config.embedding_model, config.embedding_dimension, config.embedding_timeout,
    )

    chat = chat_provider if chat_provider is not None else OllamaChatProvider(
        str(config.ollama_base_url), config.ollama_chat_model, config.ollama_chat_timeout,
        {"temperature": config.ollama_chat_temperature, "num_ctx": config.ollama_chat_num_ctx,
         "num_predict": config.ollama_chat_num_predict},
    )

    dialogs = DialogStore(repository)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        repository.initialize()
        dialogs.initialize()
        yield

    application = FastAPI(title="Corporate Documents Agent", lifespan=lifespan)
    application.state.settings = config
    application.state.repository = repository
    application.state.embedding_indexer = EmbeddingIndexer(repository, provider, config.embedding_batch_size)
    application.state.search = HybridSearch(FullTextSearch(repository), SemanticSearch(repository, provider))
    application.state.answers = AnswerService(
        application.state.search, chat, AnswerValidator(repository),
        context_budget=min(8000, (config.ollama_chat_num_ctx - config.ollama_chat_num_predict) * 2),
    )
    application.state.dialog = DialogService(dialogs, application.state.answers, ClarificationPlanner())
    application.include_router(chat_router)
    application.include_router(answers_router)
    application.include_router(router)
    application.include_router(search_router)
    application.include_router(embeddings_router)

    @application.get("/health")
    def health():
        repository.check()
        return {"status": "ok"}

    @application.exception_handler(sqlite3.Error)
    async def database_error(_: Request, exc: sqlite3.Error):
        logger.error("SQLite operation failed", exc_info=exc)
        return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

    return application


app = create_app()
