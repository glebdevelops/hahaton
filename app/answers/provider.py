import http.client
import json
from collections.abc import Sequence
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from app.core.llm import ChatError, Message
from app.core.ollama import NoRedirect, canonical_model

MAX_RESPONSE_BYTES = 256 * 1024


class OllamaChatProvider:
    def __init__(self, base_url: str, model: str, timeout: float, options: dict):
        self.endpoint = base_url.rstrip("/") + "/api/chat"
        self.model = model
        self.timeout = timeout
        self.options = dict(options)
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def generate(self, messages: Sequence[Message], schema: dict) -> str:
        request = Request(
            self.endpoint, method="POST", headers={"Content-Type": "application/json"},
            data=json.dumps({
                "model": self.model,
                "messages": [message.model_dump() for message in messages],
                "format": schema,
                "stream": False,
                "think": False,
                "options": self.options,
            }, ensure_ascii=False).encode("utf-8"),
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            exc.close()
            if exc.code == 404:
                raise ChatError("ollama_chat_model_missing", "Загрузите генеративную модель в Ollama.", 503) from exc
            raise ChatError("ollama_chat_unavailable", f"Ollama Chat вернула HTTP {exc.code}.", 503) from exc
        except (OSError, http.client.HTTPException) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            if isinstance(reason, TimeoutError):
                raise ChatError("ollama_chat_timeout", "Истекло время ожидания ответа Ollama Chat.", 503) from exc
            raise ChatError("ollama_chat_unavailable", "Не удалось подключиться к Ollama Chat.", 503) from exc

        try:
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("Response too large")
            payload = json.loads(raw)
            model = payload["model"]
            message = payload["message"]
            content = message["content"]
            if (
                canonical_model(model) != canonical_model(self.model)
                or payload["done"] is not True or payload.get("done_reason") == "length"
                or message["role"] != "assistant"
                or not isinstance(content, str) or not content.strip()
            ):
                raise ValueError("Invalid chat payload")
        except (KeyError, AttributeError, TypeError, ValueError, RecursionError) as exc:
            raise ChatError("invalid_chat_response", "Ollama вернула некорректный ответ.", 502) from exc
        return content
