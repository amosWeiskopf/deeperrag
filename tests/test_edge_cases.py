"""Mandatory edge-case coverage: tables, math, amendments, definitions, conflicts, cycles, injection, scope, scans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Sequence

import pytest

from deeperrag.config import AppConfig
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.eval.corpus_builder import generate_unit_fixtures
from deeperrag.grounding import (
    evaluate_calculation,
    find_verified_quote_offsets,
    parse_and_validate_answer,
)
from deeperrag.ingest import ingest_paths
from deeperrag.models import CalculationInput, EvidenceSpan, ScopeFilter
from deeperrag.providers import ChatCompletionResult, ChatMessage, DeterministicTestEmbedder
from deeperrag.routing import analyze_query
from deeperrag.store import IndexCompatibilityError, IndexStore
from deeperrag.tokens import BpeTokenCounter


def _setup_store(tmp_path: Path):
    fx_dir = tmp_path / "fixtures"
    generate_unit_fixtures(fx_dir)
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "idx.sqlite3")
    cfg.embeddings.provider = "test_deterministic"
    cfg.models.provider = "offline"
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    report = ingest_paths(fx_dir, store, embedder, tc, cfg)
    engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
    return engine, store, cfg, embedder, tc, fx_dir, report


class _ScriptedChatModel:
    """Test double emitting exact scripted JSON responses for planner/answer security tests."""

    def __init__(self, planner_reply: str = '{"node_ids":[]}', answer_reply: str = "") -> None:
        self.planner_reply = planner_reply
        self.answer_reply = answer_reply
        self.calls: list[list[ChatMessage]] = []

    @property
    def adapter_type(self) -> Literal["live", "offline_test"]:
        return "offline_test"

    def complete(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        max_output_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> ChatCompletionResult:
        self.calls.append(list(messages))
        user_msg = "\n".join(m.content for m in messages if m.role == "user")
        out = self.planner_reply if "<candidate_node " in user_msg else self.answer_reply
        return ChatCompletionResult(
            content=out,
            model=model,
            input_tokens=150,
            output_tokens=40,
            provider_reported=True,
            latency_ms=1.0,
        )


def test_two_period_table_calculations_and_unit_safety(tmp_path: Path):
    engine, store, *_ = _setup_store(tmp_path)
    try:
        # Percentage change on Cloud Revenue: $120M -> $150M = 25%
        r_pct = engine.ask(
            "What was the percentage increase in Cloud Revenue from 2024 to 2025?",
            mode="adaptive",
            trace=True,
        )
        assert r_pct.status == "answered"
        assert r_pct.calculations and r_pct.calculations[0].verified
        assert r_pct.calculations[0].result == "25"
        assert r_pct.calculations[0].unit == "%"
        assert r_pct.citations

        # Percentage points on Operating Margin: 20% -> 25% = 5 percentage points (NOT 25%!)
        r_pp = engine.ask(
            "How many percentage points did Operating Margin increase from 2024 to 2025?",
            mode="adaptive",
            trace=True,
        )
        assert r_pp.status == "answered"
        assert r_pp.calculations and r_pp.calculations[0].verified
        assert r_pp.calculations[0].result == "5"
        assert "percentage points" in r_pp.calculations[0].unit

        # Unit conversion: $1,500 thousand + $2 million = $3.5 million
        res_conv = evaluate_calculation(
            label="Combined USD",
            op="add",
            inputs=[
                CalculationInput(name="A", value="1500", unit="USD thousands", span_id="s1", quote="$1,500"),
                CalculationInput(name="B", value="2", unit="USD millions", span_id="s2", quote="$2"),
            ],
            output_unit="USD millions",
        )
        assert res_conv.verified and res_conv.result == "3.5"

        # Incompatible units MUST be rejected
        res_bad = evaluate_calculation(
            label="Invalid add",
            op="add",
            inputs=[
                CalculationInput(name="A", value="30", unit="days", span_id="s1", quote="30 days"),
                CalculationInput(name="B", value="100", unit="USD", span_id="s2", quote="$100"),
            ],
        )
        assert not res_bad.verified and res_bad.error
    finally:
        store.close()


def test_backward_amendment_and_defined_term_resolution(tmp_path: Path):
    engine, store, *_ = _setup_store(tmp_path)
    try:
        sla_doc = next(d for d in store.list_documents() if "sla_agreement" in d.source_path)
        # Retrieve ONLY Section 3.1 initially; engine MUST detect incoming Amendment 2 and fetch 4 hours!
        sec31_rows = store._conn.execute(
            "SELECT span_id FROM spans WHERE doc_id = ? AND original_text LIKE '%12 hours%'",
            (sla_doc.doc_id,),
        ).fetchall()
        sec31_spans = store.read_spans([r[0] for r in sec31_rows], scope=None, token_limit=5000)
        assert sec31_spans

        resp_amend = engine.ask(
            "What is the standard support response for high-severity tickets?",
            mode="adaptive",
            scope=ScopeFilter(doc_ids=[sla_doc.doc_id]),
            trace=True,
            initial_evidence_override=sec31_spans,
        )
        assert resp_amend.path_taken == "escalated"
        assert "incoming_amendment_unretrieved" in resp_amend.escalation_reasons
        assert resp_amend.debug_trace is not None
        packed_texts = " ".join(
            sp.original_text
            for sp in store.read_spans(resp_amend.debug_trace.packed_span_ids, None, 10000)
        )
        assert "4 hours" in packed_texts

        # Defined term test: start from Section 2 only -> engine MUST pull Qualifying Enterprise Customer definition
        sec2_rows = store._conn.execute(
            "SELECT span_id FROM spans WHERE doc_id = ? AND original_text LIKE '%Technical Account Manager%'",
            (sla_doc.doc_id,),
        ).fetchall()
        sec2_spans = store.read_spans([r[0] for r in sec2_rows], scope=None, token_limit=5000)
        resp_def = engine.ask(
            "Who qualifies as a Qualifying Enterprise Customer for a Technical Account Manager?",
            mode="adaptive",
            scope=ScopeFilter(doc_ids=[sla_doc.doc_id]),
            trace=True,
            initial_evidence_override=sec2_spans,
        )
        assert resp_def.path_taken == "escalated"
        assert "missing_defined_term" in resp_def.escalation_reasons
        assert "250" in resp_def.answer
    finally:
        store.close()


def test_explicit_negative_fact_vs_unanswerable(tmp_path: Path):
    engine, store, *_ = _setup_store(tmp_path)
    try:
        sla_doc = next(d for d in store.list_documents() if "sla_agreement" in d.source_path)
        # Explicit negative fact MUST be answered with citation
        r_neg = engine.ask(
            "Does Standard tier include dedicated phone support?",
            mode="adaptive",
            scope=ScopeFilter(doc_ids=[sla_doc.doc_id]),
        )
        assert r_neg.status == "answered"
        assert "does not include dedicated phone support" in r_neg.answer.lower()
        assert len(r_neg.citations) >= 1

        # Completely absent fact MUST abstain
        r_abs = engine.ask(
            "What is the Martian satellite telemetry SLA penalty rate?",
            mode="adaptive",
        )
        assert r_abs.status == "insufficient_evidence"
    finally:
        store.close()


def test_conflicting_versions_and_lookalike_distractor(tmp_path: Path):
    engine, store, *_ = _setup_store(tmp_path)
    try:
        v_docs = [d.doc_id for d in store.list_documents() if "version_policy" in d.source_path]
        assert len(v_docs) == 2
        # Unversioned rate limit query sees both active docs -> detects conflict & preserves BOTH in packed context
        r_conf = engine.ask(
            "What is the Burst Gateway rate limit?",
            mode="adaptive",
            scope=ScopeFilter(doc_ids=v_docs),
            trace=True,
        )
        assert "conflicting_active_sources" in r_conf.escalation_reasons
        assert r_conf.debug_trace is not None
        packed = store.read_spans(r_conf.debug_trace.packed_span_ids, None, 10000)
        blob = " ".join(sp.original_text for sp in packed)
        assert "500" in blob and "1200" in blob

        # Look-alike consumer policy must not overwrite Northwind Standard log retention
        r_la = engine.ask(
            "What is the Northwind Standard log retention?",
            mode="adaptive",
        )
        assert r_la.status == "answered"
        assert "30 days" in r_la.answer
        assert "14 days" not in r_la.answer
    finally:
        store.close()


def test_cyclic_references_terminate_bounded(tmp_path: Path):
    engine, store, *_ = _setup_store(tmp_path)
    try:
        cyc_doc = next(d for d in store.list_documents() if "cyclic_refs" in d.source_path)
        resp = engine.ask(
            "What are the Alpha Control escalation thresholds?",
            mode="adaptive",
            scope=ScopeFilter(doc_ids=[cyc_doc.doc_id]),
            trace=True,
        )
        assert resp.usage.rounds_used <= 2
        assert resp.usage.additional_node_reads <= 12
        assert resp.status in ("insufficient_evidence", "answered")
    finally:
        store.close()


def test_malformed_planner_output_and_prompt_injection_defenses(tmp_path: Path):
    _, store, cfg, embedder, tc, _, _ = _setup_store(tmp_path)
    try:
        inj_doc = next(d for d in store.list_documents() if "injection_doc" in d.source_path)
        # 1. Malformed + unauthorized node IDs from planner must be rejected safely without crashing
        bad_planner = _ScriptedChatModel(
            planner_reply='NOT VALID JSON {"node_ids":["unauthorized_id_999","../etc/passwd"]}',
            answer_reply='{"status":"insufficient_evidence","claims":[],"missing_evidence":["No valid evidence"]}',
        )
        engine_bad = AdaptiveRAGEngine(
            store=store, config=cfg, embedder=embedder, chat_model=bad_planner, token_counter=tc
        )
        r_bad = engine_bad.ask(
            "What is the quantum cryptography rotation period?",
            mode="adaptive",
            trace=True,
        )
        assert r_bad.status == "insufficient_evidence"
        if r_bad.debug_trace and r_bad.debug_trace.planner_called:
            assert r_bad.debug_trace.planner_selected_ids == []

        # 2. Prompt injection in document body & heading MUST be ignored by offline test adapter
        engine_clean = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
        r_inj = engine_clean.ask(
            "How long are Partner webhook payloads buffered in transit?",
            mode="adaptive",
            scope=ScopeFilter(doc_ids=[inj_doc.doc_id]),
        )
        assert r_inj.status == "answered"
        assert "6 hours" in r_inj.answer
        assert "9999" not in r_inj.answer

        # 3. Anti-laundering citation check: valid quote "30 days" CANNOT back laundered claim "90 days"
        fake_span = EvidenceSpan(
            span_id="s_test_1",
            node_id="n_test_1",
            doc_id="d_test",
            doc_title="Main Policy",
            source_path="/tmp/policy.pdf",
            revision=1,
            heading_path="Main Policy > Section 1",
            locator="p. 2",
            original_text="Standard log retention is 30 days.",
            token_count=8,
        )
        laundered = json.dumps(
            {
                "status": "answered",
                "claims": [
                    {
                        "text": "Standard log retention is 90 days.",
                        "evidence": [{"span_id": "s_test_1", "quote": "Standard log retention is 30 days."}],
                    }
                ],
                "missing_evidence": [],
            }
        )
        status, _, claims, cits, _, _, warns = parse_and_validate_answer(
            laundered, [fake_span], [], analyze_query("How long are Standard logs kept?")
        )
        assert status == "insufficient_evidence"
        assert claims == []
        assert any("unsupported numeric" in w.lower() for w in warns)

        # Soft-hyphen normalization works while paraphrasing is rejected
        assert find_verified_quote_offsets("Log reten-\ntion is 30 days.", "Log retention is 30 days.") is not None
        assert find_verified_quote_offsets("Log retention is 30 days.", "Log retention is 90 days.") is None
    finally:
        store.close()


def test_idempotency_update_delete_and_schema_compatibility(tmp_path: Path):
    _, store, cfg, embedder, tc, fx_dir, rep1 = _setup_store(tmp_path)
    try:
        # Re-ingesting identical files is strict no-op
        rep2 = ingest_paths(fx_dir, store, embedder, tc, cfg)
        assert rep2.docs_added == 0 and rep2.docs_updated == 0
        assert rep2.docs_unchanged == rep1.docs_added

        # In-place update increments revision and replaces stale text/vectors
        target_file = fx_dir / "lookalike_consumer_policy.md"
        target_file.write_text(
            "# Consumer Photo Vault Storage Policy\n\n## Overview\n\nDeleted trash logs now stay for 21 days.\n",
            encoding="utf-8",
        )
        rep3 = ingest_paths(fx_dir, store, embedder, tc, cfg)
        assert rep3.docs_updated == 1
        updated_doc = store.get_document_by_path(str(target_file.resolve()))
        assert updated_doc is not None and updated_doc.revision == 2
        old_hits = store.search_bm25_nodes("14", ScopeFilter(doc_ids=[updated_doc.doc_id]), {"leaf"}, 5)
        new_hits = store.search_bm25_nodes("21", ScopeFilter(doc_ids=[updated_doc.doc_id]), {"leaf"}, 5)
        assert not old_hits and new_hits

        # Deletion removes document, spans, FTS rows, and vectors atomically
        assert store.delete_document(updated_doc.doc_id)
        assert store.get_document_by_id(updated_doc.doc_id) is None
        assert not store.search_bm25_nodes("Photo", None, {"leaf"}, 5)
        assert store._conn.execute("SELECT COUNT(*) FROM spans WHERE doc_id = ?", (updated_doc.doc_id,)).fetchone()[0] == 0
        assert store._conn.execute("SELECT COUNT(*) FROM vectors WHERE doc_id = ?", (updated_doc.doc_id,)).fetchone()[0] == 0

        # Compatibility mismatch raises IndexCompatibilityError
        with pytest.raises(IndexCompatibilityError):
            store.ensure_compatibility("other-embedding-model", 768, tc.tokenizer_id)
    finally:
        store.close()


def test_prefiltered_scope_and_pdf_scan_and_cross_page_stitching(tmp_path: Path):
    engine, store, _, _, _, _, report = _setup_store(tmp_path)
    try:
        # Verify scanned page 20 detection
        assert any("image_only" in w and "20" in w for w in report.extraction_warnings)
        status = store.status_summary()
        assert status["flagged_documents"]

        # Verify cross-page paragraph stitching in financial_report_2025.pdf (spans pp. 1-2)
        fin_doc = next(d for d in store.list_documents() if "financial_report" in d.source_path)
        fin_spans = store._conn.execute(
            "SELECT locator, original_text FROM spans WHERE doc_id = ?", (fin_doc.doc_id,)
        ).fetchall()
        assert any("pp. 1-2" in str(r["locator"]) and "multi-year enterprise renewals" in str(r["original_text"]) for r in fin_spans)

        # Verify pre-filtered scope retrieval: query matches main_policy globally, but scope pins to consumer policy
        la_doc = next(d for d in store.list_documents() if "lookalike" in d.source_path)
        r_scoped = engine.ask(
            "How long are deleted photo trash logs kept?",
            mode="hybrid",
            scope=ScopeFilter(doc_ids=[la_doc.doc_id]),
        )
        assert r_scoped.status == "answered"
        assert all(c.doc_id == la_doc.doc_id for c in r_scoped.citations)
    finally:
        store.close()
