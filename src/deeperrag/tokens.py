"""Unified BPE token counter shared across chunking, packing, and budget enforcement."""

from __future__ import annotations

import math
import re
from typing import Protocol


class TokenCounter(Protocol):
    @property
    def tokenizer_id(self) -> str: ...

    @property
    def is_exact_bpe(self) -> bool: ...

    def count(self, text: str) -> int: ...

    def truncate(self, text: str, max_tokens: int) -> str: ...


_FALLBACK_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]|\s+")


class BpeTokenCounter:
    """Real tiktoken BPE counter with deterministic subword fallback when offline."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding_name = encoding_name
        self._enc = None
        self._exact = False
        try:
            import tiktoken  # type: ignore[import-untyped]

            self._enc = tiktoken.get_encoding(encoding_name)
            self._exact = True
        except Exception:
            self._enc = None
            self._exact = False

    @property
    def tokenizer_id(self) -> str:
        if self._exact:
            return f"tiktoken:{self._encoding_name}"
        return f"subword_fallback:{self._encoding_name}"

    @property
    def is_exact_bpe(self) -> bool:
        return self._exact

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        total = 0
        for tok in _FALLBACK_TOKEN_RE.findall(text):
            if tok.isspace():
                continue
            if len(tok) <= 4:
                total += 1
            else:
                total += math.ceil(len(tok) / 4)
        return max(1, total)

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        if self._enc is not None:
            ids = self._enc.encode(text, disallowed_special=())
            if len(ids) <= max_tokens:
                return text
            return self._enc.decode(ids[:max_tokens])
        if self.count(text) <= max_tokens:
            return text
        out: list[str] = []
        used = 0
        for tok in _FALLBACK_TOKEN_RE.findall(text):
            cost = 0 if tok.isspace() else (1 if len(tok) <= 4 else math.ceil(len(tok) / 4))
            if used + cost > max_tokens:
                break
            out.append(tok)
            used += cost
        return "".join(out).rstrip()
