"""Verbatim 4-case routing unit tests (controlled hits) and real-index end-to-end tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from deeperrag.config import AppConfig
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.eval.corpus_builder import build_main_policy_pdf, generate_unit_fixtures
from deeperrag.ingest import ingest_paths
from deeperrag.providers import DeterministicTestEmbedder, FastEmbedEmbedder
from deeperrag.store import IndexStore
from deeperrag.tokens import BpeTokenCounter


def _make_offline_config(db_path: Path, use_real_embedder: bool = False) -> AppConfig:
    cfg = AppConfig()
    cfg.storage.db_path = str(db_path)
    cfg.models.provider = "offline"
    cfg.embeddings.provider = "fastembed" if use_real_embedder else "test_deterministic"
    return cfg


def _get_spans_by_page(store: IndexStore, page: int) -> list:
    docs = store.list_documents()
    main_doc = next(d for d in docs if "main_policy" in d.source_path)
    rows = store._conn.execute(
        "SELECT span_id FROM spans WHERE doc_id = ? AND start_page = ?", (main_doc.doc_id, page)
    ).fetchall()
    return store.read_spans([r[0] for r in rows], scope=None, token_limit=10000)


class TestControlledRoutingMatrix:
    """Tests all 4 verbatim policy cases with controlled initial hits (deterministic unit tests)."""

    @pytest.fixture
    def fixture_env(self, tmp_path: Path):
        fx_dir = tmp_path / "fixtures"
        generate_unit_fixtures(fx_dir)
        cfg = _make_offline_config(tmp_path / "idx.sqlite3", use_real_embedder=False)
        store = IndexStore(cfg.storage.db_path, cfg)
        embedder = DeterministicTestEmbedder()
        tc = BpeTokenCounter()
        ingest_paths(fx_dir, store, embedder, tc, cfg)
        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
        yield engine, store, cfg, embedder, tc, tmp_path
        store.close()

    def test_standard_logs_fast_path_no_planner(self, fixture_env):
        engine, store, *_ = fixture_env
        p2_spans = _get_spans_by_page(store, 2)
        assert p2_spans, "Expected page 2 span in main_policy.pdf"

        resp = engine.ask(
            "How long are Standard logs kept?",
            mode="adaptive",
            trace=True,
            initial_evidence_override=p2_spans,
        )
        assert resp.status == "answered"
        assert resp.path_taken == "fast"
        assert resp.usage.planner_calls == 0
        assert resp.usage.rounds_used == 0
        assert resp.usage.additional_node_reads == 0
        assert "30 days" in resp.answer
        assert any("p. 2" in c.locator for c in resp.citations)

    def test_enterprise_logs_only_page2_follows_appendix_b(self, fixture_env):
        engine, store, *_ = fixture_env
        p2_spans = _get_spans_by_page(store, 2)

        resp = engine.ask(
            "How long are Enterprise logs kept?",
            mode="adaptive",
            trace=True,
            initial_evidence_override=p2_spans,
        )
        assert resp.status == "answered"
        assert resp.path_taken == "escalated"
        assert "90 days" in resp.answer
        assert any("p. 19" in c.locator for c in resp.citations)
        assert resp.usage.additional_node_reads > 0
        assert any("cross_reference" in r or "missing" in r for r in resp.escalation_reasons)

    def test_enterprise_logs_both_pages_already_in_hits_no_expansion(self, fixture_env):
        engine, store, *_ = fixture_env
        p2_spans = _get_spans_by_page(store, 2)
        p19_spans = _get_spans_by_page(store, 19)
        assert p2_spans and p19_spans

        resp = engine.ask(
            "How long are Enterprise logs kept?",
            mode="adaptive",
            trace=True,
            initial_evidence_override=p2_spans + p19_spans,
        )
        assert resp.status == "answered"
        assert resp.path_taken == "fast"
        assert resp.usage.rounds_used == 0
        assert resp.usage.planner_calls == 0
        assert "90 days" in resp.answer
        assert any("p. 19" in c.locator for c in resp.citations)

    def test_enterprise_logs_appendix_b_removed_abstains(self, tmp_path: Path):
        pdf_path = tmp_path / "main_policy_no_appb.pdf"
        build_main_policy_pdf(pdf_path, include_appendix_b=False)
        cfg = _make_offline_config(tmp_path / "no_appb.sqlite3", use_real_embedder=False)
        store = IndexStore(cfg.storage.db_path, cfg)
        try:
            embedder = DeterministicTestEmbedder()
            tc = BpeTokenCounter()
            ingest_paths(pdf_path, store, embedder, tc, cfg)
            engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
            p2_spans = _get_spans_by_page(store, 2)

            resp = engine.ask(
                "How long are Enterprise logs kept?",
                mode="adaptive",
                trace=True,
                initial_evidence_override=p2_spans,
            )
            assert resp.status == "insufficient_evidence"
            combined_missing = " ".join(resp.missing_evidence + [resp.answer]).lower()
            assert "appendix b" in combined_missing
        finally:
            store.close()


@pytest.fixture(scope="module")
def real_embedder():
    return FastEmbedEmbedder()


class TestRealIndexEndToEnd:
    """Runs the verbatim policy queries end-to-end through real SQLite + real CPU embeddings with ZERO forced rankings."""

    def test_real_index_standard_and_enterprise_and_missing_appendix(self, tmp_path: Path, real_embedder):
        fx_dir = tmp_path / "fixtures"
        generate_unit_fixtures(fx_dir)
        cfg = _make_offline_config(tmp_path / "real.sqlite3", use_real_embedder=True)
        store = IndexStore(cfg.storage.db_path, cfg)
        tc = BpeTokenCounter()
        try:
            report = ingest_paths(fx_dir, store, real_embedder, tc, cfg)
            assert report.docs_added >= 7
            # Verify scanned page 20 was detected and flagged
            assert any("image_only" in w and "20" in w for w in report.extraction_warnings)

            engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=real_embedder, token_counter=tc)

            # 1. Standard logs: fast path, 30 days, page 2
            r_std = engine.ask("How long are Standard logs kept?", mode="adaptive", trace=True)
            assert r_std.status == "answered"
            assert r_std.path_taken == "fast"
            assert r_std.usage.planner_calls == 0
            assert "30 days" in r_std.answer
            assert any("p. 2" in c.locator for c in r_std.citations)

            # 2. Enterprise logs: 90 days, page 19 (either direct or via Appendix B traversal, never wrong)
            r_ent = engine.ask("How long are Enterprise logs kept?", mode="adaptive", trace=True)
            assert r_ent.status == "answered"
            assert "90 days" in r_ent.answer
            assert any("p. 19" in c.locator for c in r_ent.citations)

            # 3. Appendix B removed: abstain and identify missing Appendix B
            no_appb_pdf = tmp_path / "policy_missing.pdf"
            build_main_policy_pdf(no_appb_pdf, include_appendix_b=False)
            cfg2 = _make_offline_config(tmp_path / "real_no_appb.sqlite3", use_real_embedder=True)
            store2 = IndexStore(cfg2.storage.db_path, cfg2)
            try:
                ingest_paths(no_appb_pdf, store2, real_embedder, tc, cfg2)
                engine2 = AdaptiveRAGEngine(store=store2, config=cfg2, embedder=real_embedder, token_counter=tc)
                r_miss = engine2.ask("How long are Enterprise logs kept?", mode="adaptive", trace=True)
                assert r_miss.status == "insufficient_evidence"
                assert "appendix b" in (" ".join(r_miss.missing_evidence + [r_miss.answer])).lower()
            finally:
                store2.close()
        finally:
            store.close()
