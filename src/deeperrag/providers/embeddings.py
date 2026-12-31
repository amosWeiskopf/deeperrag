"""Real CPU ONNX embeddings (fastembed) plus a unit-test-only deterministic embedder."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Sequence

import numpy as np

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32, copy=False)


class FastEmbedEmbedder:
    """Lightweight ONNX Runtime CPU embedder with local model caching."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str = "~/.cache/deeperrag/models",
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = str(Path(cache_dir).expanduser())
        Path(self._cache_dir).mkdir(parents=True, exist_ok=True)
        self._batch_size = batch_size
        self._model = None
        self._dim: int | None = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from fastembed import TextEmbedding  # type: ignore[import-untyped]

            self._model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
                threads=min(16, os.cpu_count() or 8),
            )
            probe = next(iter(self._model.passage_embed(["dimension probe"])))
            self._dim = int(len(probe))

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        assert self._dim is not None
        return self._dim

    @property
    def is_real_model(self) -> bool:
        return True

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_loaded()
        assert self._model is not None
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Length-sorted batching minimizes ONNX attention padding across mixed heading/table/prose lengths
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        sorted_vecs = list(self._model.passage_embed(sorted_texts, batch_size=self._batch_size))
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for sorted_pos, orig_idx in enumerate(order):
            out[orig_idx] = sorted_vecs[sorted_pos]
        return _l2_normalize(out)

    def embed_query(self, text: str) -> np.ndarray:
        self._ensure_loaded()
        assert self._model is not None
        vec = next(iter(self._model.query_embed([text])))
        return _l2_normalize(np.asarray(vec, dtype=np.float32))


class DeterministicTestEmbedder:
    """Fast hashed lexical-projection embedder strictly for unit tests, never benchmarks."""

    def __init__(self, dim: int = 128, model_name: str = "test-deterministic-hash-128") -> None:
        self._dim = dim
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_real_model(self) -> bool:
        return False

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            return vec
        for i, tok in enumerate(tokens):
            features = [tok]
            if len(tok) >= 4:
                features.append(tok[:4])
            if i + 1 < len(tokens):
                features.append(f"{tok}_{tokens[i + 1]}")
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % self._dim
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                vec[idx] += sign
        return _l2_normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_one(text)
