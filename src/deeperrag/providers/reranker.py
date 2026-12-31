"""Optional local CPU cross-encoder reranker and lightweight lexical fallback."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Sequence

_TOK_RE = re.compile(r"[^\W_]+", re.UNICODE)


class FastEmbedReranker:
    """Optional lightweight ONNX CPU cross-encoder reranker."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir: str = "~/.cache/deeperrag/models",
        threads: int | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = str(Path(cache_dir).expanduser())
        self._threads = threads or min(16, os.cpu_count() or 8)
        Path(self._cache_dir).mkdir(parents=True, exist_ok=True)
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from fastembed.rerank.cross_encoder import (  # type: ignore[import-untyped]
                TextCrossEncoder,
            )

            self._model = TextCrossEncoder(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
                threads=self._threads,
            )

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        self._ensure_loaded()
        assert self._model is not None
        return [float(s) for s in self._model.rerank(query, list(documents))]


class LexicalOverlapReranker:
    """Zero-dependency token/bigram overlap reranker for offline tests."""

    def __init__(self, model_name: str = "lexical-overlap-reranker") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        q_toks = _TOK_RE.findall(query.lower())
        q_set = set(q_toks)
        q_bigrams = set(zip(q_toks, q_toks[1:]))
        if not q_set:
            return [0.0 for _ in documents]
        scores: list[float] = []
        for doc in documents:
            d_toks = _TOK_RE.findall(doc.lower())
            d_set = set(d_toks)
            d_bigrams = set(zip(d_toks, d_toks[1:]))
            uni = len(q_set & d_set) / len(q_set)
            bi = (len(q_bigrams & d_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            scores.append(0.7 * uni + 0.3 * bi)
        return scores
