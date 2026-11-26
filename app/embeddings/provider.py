import http.client
import json
from collections.abc import Sequence
from typing import Protocol
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from app.core.ollama import NoRedirect, canonical_model
from app.embeddings.vectors import normalized


class EmbeddingError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class EmbeddingProvider(Protocol):
    model: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OllamaEmbeddingProvider:
    def __init__(self, base_url: str, model: str, dimension: int, timeout: float):
        self.endpoint = base_url.rstrip("/") + "/api/embed"
        self.model = model
        self.dimension = dimension
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        request = Request(
            self.endpoint, method="POST", headers={"Content-Type": "application/json"},
            data=json.dumps({"model": self.model, "input": list(texts), "truncate": True}).encode(),
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except HTTPError as exc:
            exc.close()
            if exc.code == 404:
                raise EmbeddingError("ollama_model_missing", "Check that the embedding model is pulled in Ollama") from exc
            raise EmbeddingError("ollama_http_error", f"Ollama returned HTTP {exc.code}") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise EmbeddingError("ollama_unavailable", "Cannot reach Ollama or the request timed out") from exc
        except (ValueError, RecursionError) as exc:
            raise EmbeddingError("invalid_embedding", "Ollama returned invalid JSON") from exc

        try:
            vectors = payload["embeddings"]
            model = payload["model"]
            if (
                not isinstance(vectors, list) or not isinstance(model, str)
                or canonical_model(model) != canonical_model(self.model)
            ):
                raise ValueError("Invalid embedding payload")
            if len(vectors) != len(texts):
                raise ValueError("Wrong number of embeddings")
            for vector in vectors:
                if not isinstance(vector, list) or any(type(v) not in (int, float) for v in vector):
                    raise ValueError("Expected a numeric vector")
                normalized(vector, self.dimension)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise EmbeddingError("invalid_embedding", "Ollama returned incompatible embeddings") from exc
        return vectors
