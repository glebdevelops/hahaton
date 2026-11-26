"""Structured chat interface for interchangeable local providers."""

from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatError(Exception):
    def __init__(self, code: str, message: str, status_code: int):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class LanguageModel(Protocol):
    def generate(self, messages: Sequence[Message], schema: dict) -> str: ...
