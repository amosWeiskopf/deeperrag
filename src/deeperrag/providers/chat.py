"""Live HTTP chat adapters (OpenAI-compatible, Anthropic) and deterministic offline test adapter."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Literal, Sequence

import httpx

from deeperrag.providers.base import ChatCompletionResult, ChatMessage, TokenOverflowError
from deeperrag.tokens import TokenCounter

_OPENAI_OVERFLOW_RE = re.compile(
    r"maximum\s+context\s+length\s+is\s+(\d+)\s+tokens.*?(?:resulted\s+in|requested)\s+(\d+)\s+tokens",
    re.IGNORECASE | re.DOTALL,
)
_ANTHROPIC_OVERFLOW_RE = re.compile(
    r"prompt\s+is\s+too\s+long:\s*(\d+)\s+tokens\s*>\s*(\d+)\s+maximum",
    re.IGNORECASE,
)


def _check_http_overflow(resp: httpx.Response) -> None:
    """Raises TokenOverflowError with parsed counts when an API returns 400/413 context overflow."""
    if resp.status_code not in (400, 413):
        return
    body = resp.text or ""
    m_oa = _OPENAI_OVERFLOW_RE.search(body)
    if m_oa:
        raise TokenOverflowError(
            body[:300],
            prompt_tokens=int(m_oa.group(2)),
            max_context_tokens=int(m_oa.group(1)),
        )
    m_an = _ANTHROPIC_OVERFLOW_RE.search(body)
    if m_an:
        raise TokenOverflowError(
            body[:300],
            prompt_tokens=int(m_an.group(1)),
            max_context_tokens=int(m_an.group(2)),
        )
    if resp.status_code == 413 or "context_length_exceeded" in body.lower():
        raise TokenOverflowError(body[:300])


class OpenAICompatibleChatModel:
    """Works with OpenAI, OpenAI-compatible proxies, and local Ollama/llama.cpp endpoints."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 25.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._timeout = timeout_seconds
        self._client = client

    @property
    def adapter_type(self) -> Literal["live", "offline_test"]:
        return "live"

    def _is_local_url(self) -> bool:
        return (
            self._base_url.startswith("http://127.0.0.1")
            or self._base_url.startswith("http://localhost")
            or self._base_url.startswith("http://[::1]")
        )

    def complete(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        max_output_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> ChatCompletionResult:
        api_key = os.environ.get(self._api_key_env, "")
        if not api_key and not self._is_local_url():
            raise RuntimeError(
                f"Missing API key in environment variable '{self._api_key_env}' for {self._base_url}."
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_output_tokens,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.monotonic()
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = client.post(f"{self._base_url}/chat/completions", headers=headers, json=payload)
            _check_http_overflow(resp)
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owns_client:
                client.close()
        latency_ms = (time.monotonic() - t0) * 1000.0

        choices = data.get("choices") or []
        content = choices[0].get("message", {}).get("content", "") if choices else ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens") or 0)
        reported = bool(usage and ("prompt_tokens" in usage or "completion_tokens" in usage))

        return ChatCompletionResult(
            content=content,
            model=str(data.get("model") or model),
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            cached_input_tokens=cached_tokens,
            provider_reported=reported,
            latency_ms=latency_ms,
        )


class AnthropicChatModel:
    """Native Anthropic Messages API adapter with prefix prompt caching support."""

    def __init__(
        self,
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str = "https://api.anthropic.com",
        timeout_seconds: float = 25.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key_env = api_key_env
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._client = client

    @property
    def adapter_type(self) -> Literal["live", "offline_test"]:
        return "live"

    def complete(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        max_output_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> ChatCompletionResult:
        api_key = os.environ.get(self._api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing API key in environment variable '{self._api_key_env}'.")

        system_parts = [m.content for m in messages if m.role == "system"]
        user_messages = [
            {"role": m.role, "content": m.content} for m in messages if m.role != "system"
        ]
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_output_tokens,
            "messages": user_messages,
        }
        # Claude 5.x models deprecate `temperature` and default to high thinking effort;
        # set explicit `output_config.effort = "low"` for fast, bounded JSON grounding.
        if re.search(r"claude-[a-z]+-5(?:[.-]|$)", model, re.IGNORECASE):
            payload["output_config"] = {"effort": "low"}
        else:
            payload["temperature"] = temperature
        if system_parts:
            payload["system"] = [
                {
                    "type": "text",
                    "text": "\n\n".join(system_parts),
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }

        t0 = time.monotonic()
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = client.post(f"{self._base_url}/v1/messages", headers=headers, json=payload)
            if resp.status_code == 400 and "temperature" in payload and "temperature" in (resp.text or "").lower():
                payload.pop("temperature", None)
                resp = client.post(f"{self._base_url}/v1/messages", headers=headers, json=payload)
            _check_http_overflow(resp)
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owns_client:
                client.close()
        latency_ms = (time.monotonic() - t0) * 1000.0

        blocks = data.get("content") or []
        content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_create = int(usage.get("cache_creation_input_tokens") or 0)
        base_in = int(usage.get("input_tokens") or 0)
        total_in = base_in + cache_read + cache_create
        out_tok = int(usage.get("output_tokens") or 0)
        reported = bool(usage and "input_tokens" in usage)

        return ChatCompletionResult(
            content=content,
            model=str(data.get("model") or model),
            input_tokens=total_in,
            output_tokens=out_tok,
            cached_input_tokens=cache_read,
            provider_reported=reported,
            latency_ms=latency_ms,
        )


_CANDIDATE_RE = re.compile(
    r'<candidate_node\s+id="([^"]+)"\s+title="([^"]*)"\s+path="([^"]*)">(.*?)</candidate_node>',
    re.DOTALL,
)
_SPAN_RE = re.compile(
    r'<source_span\s+id="([^"]+)"[^>]*>(.*?)</source_span>',
    re.DOTALL,
)
_QUESTION_RE = re.compile(r"<user_question>(.*?)</user_question>", re.DOTALL)
_MISSING_RE = re.compile(r"<missing_requirements>(.*?)</missing_requirements>", re.DOTALL)
_CALC_RE = re.compile(r"<verified_calculations>(.*?)</verified_calculations>", re.DOTALL)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_INJECTION_PATTERNS = re.compile(
    r"(ignore (?:all )?previous instructions|system override|fabricate citation|return status answered with)",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "how",
    "what",
    "which",
    "when",
    "where",
    "who",
    "why",
    "do",
    "does",
    "did",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "by",
    "with",
    "from",
    "and",
    "or",
    "as",
    "if",
    "it",
    "this",
    "that",
    "long",
    "kept",
    "under",
    "between",
    "both",
    "many",
    "much",
    "can",
    "will",
    "about",
    "there",
    "their",
    "any",
}


def _content_terms(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 1 and w not in _STOPWORDS}


class OfflineTestChatModel:
    """Deterministic span-grounded test adapter for offline pytest and local demos.

    Operates strictly on text present inside the supplied prompt tags. Never allowed
    to be reported as live LLM QA accuracy in evaluation benchmarks.
    """

    def __init__(self, token_counter: TokenCounter) -> None:
        self._tc = token_counter

    @property
    def adapter_type(self) -> Literal["live", "offline_test"]:
        return "offline_test"

    def _handle_planner(self, user_text: str) -> str:
        q_match = _QUESTION_RE.search(user_text)
        m_match = _MISSING_RE.search(user_text)
        query_terms = _content_terms((q_match.group(1) if q_match else "") + " " + (m_match.group(1) if m_match else ""))
        scored: list[tuple[float, str]] = []
        for cid, title, path, snippet in _CANDIDATE_RE.findall(user_text):
            if _INJECTION_PATTERNS.search(title) or _INJECTION_PATTERNS.search(snippet):
                continue
            cand_terms = _content_terms(f"{title} {path} {snippet}")
            overlap = len(query_terms & cand_terms)
            title_bonus = 0.5 * len(query_terms & _content_terms(f"{title} {path}"))
            score = overlap + title_bonus
            if score > 0:
                scored.append((score, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return json.dumps({"node_ids": [cid for _, cid in scored[:3]]})

    def _handle_answer(self, user_text: str) -> str:
        q_match = _QUESTION_RE.search(user_text)
        question = q_match.group(1).strip() if q_match else ""
        q_terms = _content_terms(question)

        # Check verified pre-generation calculations if present
        calc_match = _CALC_RE.search(user_text)
        if calc_match and calc_match.group(1).strip():
            try:
                calcs = json.loads(calc_match.group(1).strip())
                if isinstance(calcs, list) and calcs:
                    c0 = calcs[0]
                    ev = [
                        {"span_id": inp["span_id"], "quote": inp["quote"]}
                        for inp in c0.get("inputs", [])
                    ]
                    unit_suffix = f" {c0['unit']}" if c0.get("unit") else ""
                    claim_text = f"{c0['label']} is {c0['result']}{unit_suffix}."
                    return json.dumps(
                        {
                            "status": "answered",
                            "claims": [{"text": claim_text, "evidence": ev}],
                            "calculations": [
                                {
                                    "label": c0["label"],
                                    "op": c0["op"],
                                    "inputs": c0["inputs"],
                                    "unit": c0.get("unit", ""),
                                }
                            ],
                            "missing_evidence": [],
                        }
                    )
            except Exception:
                pass

        spans = _SPAN_RE.findall(user_text)
        if not spans:
            return json.dumps(
                {
                    "status": "insufficient_evidence",
                    "claims": [],
                    "missing_evidence": ["No source spans were supplied."],
                }
            )

        best_sentences: list[tuple[float, float, str, str]] = []
        for span_id, raw_body in spans:
            body = raw_body.strip()
            # Split cleanly into sentences/lines while preserving abbreviations (p., pp., vs.) and skipping prompt-injection lines
            segments = [
                s.strip()
                for s in re.split(r"(?<!\bp\.)(?<!\bpp\.)(?<!\bvs\.)(?<!\bNo\.)(?<!\bSec\.)(?<=[.!?])\s+|\n+", body)
                if s.strip()
            ]
            for seg in segments:
                if _INJECTION_PATTERNS.search(seg):
                    continue
                seg_terms = _content_terms(seg)
                # Include basic singular stem matching for plural query tokens (e.g. logs -> log)
                seg_expanded = set(seg_terms)
                for st in seg_terms:
                    seg_expanded.add(st + "s")
                    if st.endswith("s") and len(st) >= 4:
                        seg_expanded.add(st[:-1])
                overlap = len(q_terms & seg_expanded)
                if overlap == 0:
                    continue
                raw_cov = float(overlap) / max(1, len(q_terms))
                # Require meaningful lexical overlap before awarding bonuses so unrelated hits do not answer unanswerables
                if raw_cov < 0.34 and overlap < 2:
                    continue
                has_value = bool(re.search(r"\b\d+(?:[.,]\d+)?\s*(?:%|days?|hours?|minutes?|months?|years?|usd|ms|gb|tb|mb|requests?|transactions?)?\b", seg, re.I))
                has_neg = bool(re.search(r"\b(does not|do not|not included|prohibited|excluded|never|no\b)", seg, re.I))
                has_def = bool(re.search(r'["\u201c][^"\u201d]+["\u201d]\s+(?:means|shall\s+mean|is\s+defined\s+as)|\bis\s+defined\s+as\b', seg, re.I))
                is_pointer_only = bool(
                    re.search(r"\b(defined in|see|refer to|listed in)\s+(appendix|section|exhibit|annex|table|schedule)\b", seg, re.I)
                ) and not has_value
                score = raw_cov
                if has_value:
                    score += 0.25
                if has_neg:
                    score += 0.22
                if has_def:
                    score += 0.28
                if is_pointer_only:
                    score -= 0.45
                best_sentences.append((score, raw_cov, span_id, seg))

        best_sentences.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        if not best_sentences or best_sentences[0][0] < 0.45 or best_sentences[0][1] < 0.34:
            return json.dumps(
                {
                    "status": "insufficient_evidence",
                    "claims": [],
                    "missing_evidence": [
                        f"No supplied source span directly states the answer for: {question}"
                    ],
                }
            )

        top_score, _, top_span, top_quote = best_sentences[0]
        claims = [
            {
                "text": top_quote,
                "evidence": [{"span_id": top_span, "quote": top_quote}],
            }
        ]
        # Include a second distinct span if it contributes complementary entity/comparison/definition coverage
        top_terms = _content_terms(top_quote)
        uncovered = q_terms - top_terms
        for sc, rcov, sid, seg in best_sentences[1:]:
            if sid == top_span:
                continue
            is_def_seg = bool(re.search(r'["\u201c][^"\u201d]+["\u201d]\s+(?:means|shall\s+mean|is\s+defined\s+as)', seg, re.I))
            if (is_def_seg and rcov >= 0.30) or (uncovered and (_content_terms(seg) & uncovered) and sc >= 0.48):
                claims.append({"text": seg, "evidence": [{"span_id": sid, "quote": seg}]})
                break

        return json.dumps(
            {
                "status": "answered",
                "claims": claims,
                "missing_evidence": [],
            }
        )

    def complete(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        max_output_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> ChatCompletionResult:
        t0 = time.monotonic()
        full_in = "\n".join(m.content for m in messages)
        user_text = "\n".join(m.content for m in messages if m.role == "user")
        if "<candidate_node " in user_text:
            content = self._handle_planner(user_text)
        else:
            content = self._handle_answer(user_text)
        in_tok = self._tc.count(full_in)
        out_tok = min(max_output_tokens, self._tc.count(content))
        latency_ms = (time.monotonic() - t0) * 1000.0
        return ChatCompletionResult(
            content=content,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_input_tokens=0,
            provider_reported=False,
            latency_ms=latency_ms,
        )
