"""Budget enforcement, cost accounting, HTTP adapters, prompt-cache prefix, and eval split invariants."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from deeperrag.budget import BudgetExceededError, BudgetLedger
from deeperrag.config import AppConfig, ModelPricing
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.eval.corpus_builder import generate_unit_fixtures
from deeperrag.eval.runner import load_eval_dataset
from deeperrag.grounding import ANSWER_SYSTEM_PROMPT, build_answer_messages
from deeperrag.ingest import ingest_paths
from deeperrag.models import EvidenceSpan
from deeperrag.providers import (
    AnthropicChatModel,
    ChatMessage,
    DeterministicTestEmbedder,
    OpenAICompatibleChatModel,
)
from deeperrag.store import IndexStore
from deeperrag.tokens import BpeTokenCounter


def test_budget_ledger_synthetic_pricing_cached_and_unknown_cost():
    cfg = AppConfig()
    cfg.pricing["synth-model"] = ModelPricing(
        input_per_1m=1.00, cached_input_per_1m=0.25, output_per_1m=4.00
    )
    ledger = BudgetLedger(cfg, tokenizer_id="tiktoken:cl100k_base", adapter_type="live")
    # 1,000 input tokens (400 cached, 600 uncached) + 250 output tokens:
    # (600 * 1.0 + 400 * 0.25 + 250 * 4.0) / 1e6 = (600 + 100 + 1000) / 1e6 = $0.0017
    ledger.record_llm_call(
        role="answer",
        model="synth-model",
        input_tokens=1000,
        output_tokens=250,
        cached_input_tokens=400,
        provider_reported=True,
        latency_ms=42.0,
    )
    usage = ledger.to_usage_summary()
    assert usage.total_cost_usd == pytest.approx(0.0017, abs=1e-7)
    assert usage.total_cached_input_tokens == 400
    assert usage.total_uncached_input_tokens == 600
    assert not usage.has_unknown_cost

    # Unknown model pricing MUST yield None (unknown), NEVER 0.0
    ledger_unknown = BudgetLedger(cfg, tokenizer_id="tiktoken:cl100k_base", adapter_type="live")
    ledger_unknown.record_llm_call(
        role="answer",
        model="unpriced-mystery-model",
        input_tokens=500,
        output_tokens=100,
        cached_input_tokens=0,
        provider_reported=True,
        latency_ms=10.0,
    )
    u2 = ledger_unknown.to_usage_summary()
    assert u2.has_unknown_cost
    assert u2.total_cost_usd is None


def test_budget_hard_caps_unpriced_rejection_and_planner_reservation():
    cfg = AppConfig()
    cfg.budget.max_cost_usd = 0.005

    # Unpriced model under hard dollar cap MUST be declined pre-dispatch
    ledger = BudgetLedger(cfg, tokenizer_id="tiktoken:cl100k_base", adapter_type="live")
    with pytest.raises(BudgetExceededError) as exc_info:
        ledger.check_pre_dispatch("answer", "unpriced-model", input_tokens=500, max_output_tokens=128)
    assert exc_info.value.reason == "unpriced_model_under_cost_cap"

    # Planner reservation protects final answer token headroom
    cfg2 = AppConfig()
    cfg2.budget.total_generation_input_tokens = 3000
    ledger2 = BudgetLedger(cfg2, tokenizer_id="tiktoken:cl100k_base", adapter_type="live")
    can_plan, reason = ledger2.can_afford_planner(
        planner_input_tokens=700,
        reserved_answer_input_tokens=2600,
        planner_model="gpt-4o-mini",
        answer_model="gpt-4o-mini",
    )
    assert not can_plan
    assert reason == "budget_reserved_for_answer"

    # Deadline expiry enforced pre-dispatch
    cfg3 = AppConfig()
    cfg3.budget.deadline_seconds = 0.00001
    ledger3 = BudgetLedger(cfg3, tokenizer_id="tiktoken:cl100k_base", adapter_type="live")
    # Small spin so monotonic advances past 10us
    _ = sum(range(10_000))
    with pytest.raises(BudgetExceededError) as exc_dl:
        ledger3.check_pre_dispatch("answer", "gpt-4o-mini", input_tokens=100, max_output_tokens=64)
    assert exc_dl.value.reason == "deadline_exceeded"


def test_oversized_prompt_and_no_whole_tree_invariant(tmp_path: Path):
    fx_dir = tmp_path / "fixtures"
    generate_unit_fixtures(fx_dir)
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "idx.sqlite3")
    cfg.embeddings.provider = "test_deterministic"
    cfg.models.provider = "offline"
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(fx_dir, store, embedder, tc, cfg)
        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)

        # Oversized user question exceeding total_generation_input_tokens -> budget_exceeded cleanly
        huge_q = " ".join(["retention"] * 9000)
        resp_big = engine.ask(huge_q, mode="hybrid")
        assert resp_big.status == "budget_exceeded"
        assert resp_big.usage.answer_calls == 0

        # No-whole-tree invariant across all 6 modes on a multi-page corpus
        total_spans = int(store._conn.execute("SELECT COUNT(*) FROM spans").fetchone()[0])
        assert total_spans > 20
        for mode in ("dense", "hybrid", "hybrid_matched", "adaptive", "adaptive_no_planner", "deep"):
            resp = engine.ask("How long are Enterprise logs kept?", mode=mode, trace=True)  # type: ignore[arg-type]
            assert resp.debug_trace is not None
            assert len(resp.debug_trace.packed_span_ids) < total_spans
            assert resp.usage.total_generation_input_tokens <= cfg.budget.total_generation_input_tokens
    finally:
        store.close()


def test_prompt_cache_prefix_byte_identical_across_queries():
    sp1 = EvidenceSpan(
        span_id="s1",
        node_id="n1",
        doc_id="d1",
        doc_title="Doc A",
        source_path="/a.md",
        revision=1,
        heading_path="Doc A",
        locator="L1",
        original_text="Alpha is 10.",
        token_count=4,
    )
    sp2 = sp1.model_copy(update={"span_id": "s2", "original_text": "Beta is 20."})
    m1 = build_answer_messages("What is Alpha?", [sp1], [])
    m2 = build_answer_messages("What is Beta?", [sp2], [])
    assert m1[0].role == "system" and m2[0].role == "system"
    assert m1[0].content == m2[0].content == ANSWER_SYSTEM_PROMPT


def test_openai_and_anthropic_http_adapters_with_mock_transport(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TEST_OAI_KEY", "sk-test-dummy")
    monkeypatch.setenv("TEST_ANT_KEY", "test-anthropic-key")

    def oai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["response_format"] == {"type": "json_object"}
        assert request.headers["Authorization"] == "Bearer sk-test-dummy"
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": '{"status":"answered","claims":[],"missing_evidence":[]}'}}],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 80,
                    "prompt_tokens_details": {"cached_tokens": 900},
                },
            },
        )

    oai_client = httpx.Client(transport=httpx.MockTransport(oai_handler))
    oai = OpenAICompatibleChatModel(
        base_url="https://api.openai.com/v1", api_key_env="TEST_OAI_KEY", client=oai_client
    )
    res_oai = oai.complete([ChatMessage(role="user", content="hi")], model="gpt-4o-mini", max_output_tokens=128)
    assert res_oai.provider_reported
    assert res_oai.input_tokens == 1200
    assert res_oai.cached_input_tokens == 900
    assert res_oai.output_tokens == 80
    oai_client.close()

    def ant_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert request.headers["x-api-key"] == "test-anthropic-key"
        return httpx.Response(
            200,
            json={
                "model": "claude-3-5-haiku-latest",
                "content": [{"type": "text", "text": '{"status":"answered","claims":[],"missing_evidence":[]}'}],
                "usage": {
                    "input_tokens": 300,
                    "cache_read_input_tokens": 800,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 60,
                },
            },
        )

    ant_client = httpx.Client(transport=httpx.MockTransport(ant_handler))
    ant = AnthropicChatModel(api_key_env="TEST_ANT_KEY", client=ant_client)
    res_ant = ant.complete(
        [ChatMessage(role="system", content="rules"), ChatMessage(role="user", content="hi")],
        model="claude-3-5-haiku-latest",
        max_output_tokens=128,
    )
    assert res_ant.provider_reported
    assert res_ant.input_tokens == 1100
    assert res_ant.cached_input_tokens == 800
    assert res_ant.output_tokens == 60
    ant_client.close()


def test_eval_split_disjoint():
    dev_path = Path("eval/dev.jsonl")
    held_path = Path("eval/heldout.jsonl")
    assert dev_path.exists() and held_path.exists()
    dev = load_eval_dataset(dev_path)
    held = load_eval_dataset(held_path)
    assert len(dev) >= 16
    assert len(held) >= 36
    dev_families = {r["family"] for r in dev}
    held_families = {r["family"] for r in held}
    assert len(dev_families) >= 2
    assert len(held_families) >= 4
    assert dev_families.isdisjoint(held_families), f"Family leakage: {dev_families & held_families}"

    # Verify benchmark corpus density when indexed (>= 200 leaves -> flat top-8 < 5%)
    bench_db = Path(".rag/benchmark.sqlite3")
    if bench_db.exists():
        store = IndexStore(bench_db, AppConfig())
        try:
            st = store.status_summary()
            leaf_count = int(st["node_counts"].get("leaf", 0))
            assert leaf_count >= 200, f"Expected >= 200 benchmark leaves, got {leaf_count}"
            assert (8.0 / leaf_count) < 0.05
        finally:
            store.close()
