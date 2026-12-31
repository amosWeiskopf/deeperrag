"""Real CPU ONNX embeddings (fastembed), API embedders (Voyage, OpenAI-compatible), and test embedder."""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

import httpx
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


def _post_with_backoff(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int = 4,
) -> dict[str, Any]:
    """Posts an embedding batch with bounded exponential backoff on HTTP 429/5xx."""
    delay = 1.0
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = resp.headers.get("retry-after")
                wait = float(retry_after) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else delay
                time.sleep(min(wait, 20.0))
                delay = min(delay * 2.0, 20.0)
                continue
            resp.raise_for_status()
            return dict(resp.json())
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(delay)
            delay = min(delay * 2.0, 20.0)
    assert last_exc is not None
    raise last_exc


class OpenAICompatibleEmbedder:
    """OpenAI-compatible /embeddings adapter (OpenAI text-embedding-3-*, Ollama, vLLM)."""

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        batch_size: int = 64,
        timeout_seconds: float = 45.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._batch_size = max(1, min(batch_size, 128))
        self._timeout = timeout_seconds
        self._client = client
        self._owned_client: httpx.Client | None = None
        self._dim: int | None = None
        self.total_tokens_used: int = 0

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        if self._owned_client is None:
            self._owned_client = httpx.Client(timeout=self._timeout)
        return self._owned_client

    def close(self) -> None:
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def _is_local_url(self) -> bool:
        return (
            self._base_url.startswith("http://127.0.0.1")
            or self._base_url.startswith("http://localhost")
            or self._base_url.startswith("http://[::1]")
        )

    def _call_batch(self, texts: Sequence[str]) -> np.ndarray:
        api_key = os.environ.get(self._api_key_env, "")
        if not api_key and not self._is_local_url():
            raise RuntimeError(
                f"Missing embedding API key in environment variable '{self._api_key_env}' for {self._base_url}."
            )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {"model": self._model_name, "input": list(texts)}
        data = _post_with_backoff(self._get_client(), f"{self._base_url}/embeddings", headers, payload)
        usage = data.get("usage") or {}
        self.total_tokens_used += int(usage.get("total_tokens") or usage.get("prompt_tokens") or 0)
        items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
        mat = np.asarray([it["embedding"] for it in items], dtype=np.float32)
        if mat.ndim == 2 and mat.shape[0] > 0:
            self._dim = int(mat.shape[1])
        return _l2_normalize(mat)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        if self._dim is None:
            _ = self._call_batch(["dimension probe"])
        assert self._dim is not None
        return self._dim

    @property
    def is_real_model(self) -> bool:
        return True

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Guard single-text character length against 8K API input limits
        safe = [t[:24000] if t else " " for t in texts]
        blocks: list[np.ndarray] = []
        for start in range(0, len(safe), self._batch_size):
            blocks.append(self._call_batch(safe[start : start + self._batch_size]))
        return np.ascontiguousarray(np.vstack(blocks), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        mat = self._call_batch([text[:24000] if text else " "])
        return mat[0]


class VoyageEmbedder:
    """Voyage AI /v1/embeddings adapter with asymmetric document/query input_type (voyage-finance-2, voyage-3.5)."""

    def __init__(
        self,
        model_name: str = "voyage-finance-2",
        base_url: str = "https://api.voyageai.com/v1",
        api_key_env: str = "VOYAGE_API_KEY",
        batch_size: int = 64,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._batch_size = max(1, min(batch_size, 128))
        self._timeout = timeout_seconds
        self._client = client
        self._owned_client: httpx.Client | None = None
        self._dim: int | None = None
        self.total_tokens_used: int = 0

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        if self._owned_client is None:
            self._owned_client = httpx.Client(timeout=self._timeout)
        return self._owned_client

    def close(self) -> None:
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def _call_batch(self, texts: Sequence[str], input_type: str) -> np.ndarray:
        api_key = os.environ.get(self._api_key_env, "")
        if not api_key:
            raise RuntimeError(
                f"Missing Voyage API key in environment variable '{self._api_key_env}'."
            )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        payload = {
            "model": self._model_name,
            "input": list(texts),
            "input_type": input_type,
            "truncation": True,
        }
        data = _post_with_backoff(self._get_client(), f"{self._base_url}/embeddings", headers, payload)
        usage = data.get("usage") or {}
        self.total_tokens_used += int(usage.get("total_tokens") or 0)
        items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
        mat = np.asarray([it["embedding"] for it in items], dtype=np.float32)
        if mat.ndim == 2 and mat.shape[0] > 0:
            self._dim = int(mat.shape[1])
        return _l2_normalize(mat)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        if self._dim is None:
            _ = self._call_batch(["dimension probe"], input_type="query")
        assert self._dim is not None
        return self._dim

    @property
    def is_real_model(self) -> bool:
        return True

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Keep each batch comfortably inside Voyage's 120K-token-per-request ceiling
        safe = [t[:28000] if t else " " for t in texts]
        blocks: list[np.ndarray] = []
        batch: list[str] = []
        batch_chars = 0
        max_batch_chars = 220_000
        for item in safe:
            if batch and (len(batch) >= self._batch_size or batch_chars + len(item) > max_batch_chars):
                blocks.append(self._call_batch(batch, input_type="document"))
                batch = []
                batch_chars = 0
            batch.append(item)
            batch_chars += len(item)
        if batch:
            blocks.append(self._call_batch(batch, input_type="document"))
        return np.ascontiguousarray(np.vstack(blocks), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        mat = self._call_batch([text[:28000] if text else " "], input_type="query")
        return mat[0]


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
