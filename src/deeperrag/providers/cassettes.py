"""Offline replay cassette wrapper for deterministic, zero-dollar live-LLM re-benchmarking."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, Sequence

from deeperrag.providers.base import ChatCompletionResult, ChatMessage, ChatModel


def compute_cassette_key(
    messages: Sequence[ChatMessage],
    model: str,
    max_output_tokens: int,
    temperature: float,
    json_mode: bool,
) -> str:
    payload = {
        "model": model,
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
        "json_mode": json_mode,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class CassetteChatModel:
    """Wraps a ChatModel to record real responses or replay them offline at $0."""

    def __init__(
        self,
        cassette_path: str | Path,
        mode: Literal["record", "replay"],
        upstream: ChatModel | None = None,
    ) -> None:
        self.cassette_path = Path(cassette_path)
        self.mode = mode
        self._upstream = upstream
        self._entries: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0

        if self.cassette_path.exists():
            for line in self.cassette_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self._entries[str(row["key"])] = row
        elif mode == "replay":
            raise FileNotFoundError(f"Cassette file not found for replay: {self.cassette_path}")

        if mode == "record" and upstream is None:
            raise ValueError("CassetteChatModel in 'record' mode requires an upstream ChatModel.")

    @property
    def adapter_type(self) -> Literal["live", "offline_test"]:
        if self._upstream is not None:
            return self._upstream.adapter_type
        # Replay inherits recorded adapter type (defaults to 'live' when recorded from a live model)
        if self._entries:
            first = next(iter(self._entries.values()))
            if first.get("adapter_type") == "offline_test":
                return "offline_test"
        return "live"

    def complete(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        max_output_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> ChatCompletionResult:
        key = compute_cassette_key(messages, model, max_output_tokens, temperature, json_mode)
        if key in self._entries:
            self.hits += 1
            rec = self._entries[key]
            return ChatCompletionResult(
                content=str(rec["content"]),
                model=str(rec["model"]),
                input_tokens=int(rec["input_tokens"]),
                output_tokens=int(rec["output_tokens"]),
                cached_input_tokens=int(rec.get("cached_input_tokens", 0)),
                provider_reported=bool(rec.get("provider_reported", True)),
                latency_ms=float(rec.get("latency_ms", 0.0)),
            )

        if self.mode == "replay":
            self.misses += 1
            raise KeyError(
                f"Cassette miss for key {key[:16]} (model={model}). "
                f"Re-record with --record-cassettes before replaying."
            )

        assert self._upstream is not None
        self.misses += 1
        res = self._upstream.complete(
            messages=messages,
            model=model,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            json_mode=json_mode,
        )
        row = {
            "key": key,
            "adapter_type": self._upstream.adapter_type,
            "model": res.model,
            "content": res.content,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cached_input_tokens": res.cached_input_tokens,
            "provider_reported": res.provider_reported,
            "latency_ms": res.latency_ms,
        }
        self._entries[key] = row
        self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cassette_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        return res
