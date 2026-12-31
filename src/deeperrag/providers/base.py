"""Pluggable provider protocols for embeddings, reranking, and chat models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

import numpy as np


class TokenOverflowError(RuntimeError):
    """Raised when an upstream LLM API rejects a request with HTTP 400/413 context overflow."""

    def __init__(
        self,
        message: str,
        prompt_tokens: int | None = None,
        max_context_tokens: int | None = None,
    ) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.max_context_tokens = max_context_tokens


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ChatCompletionResult:
    content: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    provider_reported: bool = False
    latency_ms: float = 0.0


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    @property
    def is_real_model(self) -> bool: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...

    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class ChatModel(Protocol):
    @property
    def adapter_type(self) -> Literal["live", "offline_test"]: ...

    def complete(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        max_output_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> ChatCompletionResult: ...
