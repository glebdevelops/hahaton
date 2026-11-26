import argparse

from app.core.config import Settings
from app.database.repository import Repository
from app.embeddings.indexer import EmbeddingIndexer
from app.embeddings.provider import OllamaEmbeddingProvider


def main() -> int:
    parser = argparse.ArgumentParser(description="Index imported fragments with local Ollama")
    parser.add_argument("--force", action="store_true", help="Recompute all vectors for the selected model")
    args = parser.parse_args()
    settings = Settings()
    repository = Repository(settings.database_path)
    repository.initialize()
    provider = OllamaEmbeddingProvider(
        str(settings.ollama_url), settings.embedding_model,
        settings.embedding_dimension, settings.embedding_timeout,
    )
    report = EmbeddingIndexer(repository, provider, settings.embedding_batch_size).index(force=args.force)
    print(report.model_dump_json(indent=2))
    return int(bool(report.failed or report.status.pending_fragments))


if __name__ == "__main__":
    raise SystemExit(main())
