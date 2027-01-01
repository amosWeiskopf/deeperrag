"""Unit and integration tests for Wave 2 upgrades (glossary, plan_read, office formats, diff, incremental vectors, folding, overflow calibration, health)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Literal, Sequence

import httpx

from deeperrag.config import AppConfig
from deeperrag.diffing import diff_documents
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.eval.corpus_builder import generate_unit_fixtures
from deeperrag.ingest import ingest_paths
from deeperrag.mcp_server import DeeperRAGMCPServer
from deeperrag.providers import (
    ChatCompletionResult,
    ChatMessage,
    DeterministicTestEmbedder,
    OfflineTestChatModel,
    TokenOverflowError,
)
from deeperrag.providers.chat import _check_http_overflow
from deeperrag.query_enhance import (
    apply_page_boost_and_diversity,
    expand_query_with_glossary,
    infer_heading_intents,
)
from deeperrag.store import IndexStore
from deeperrag.tokens import BpeTokenCounter


def _make_cfg(db_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.storage.db_path = str(db_path)
    cfg.models.provider = "offline"
    cfg.embeddings.provider = "test_deterministic"
    return cfg


def _write_minimal_docx(path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:t>Meridian Cloud SLA Addendum</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Section 1: Uptime Credits</w:t></w:r></w:p>
    <w:p><w:r><w:t>Version: v2.1 Effective Date: 2025-04-01. Monthly uptime below 99.95% triggers a 15% service credit.</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Tier</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Credit</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Standard</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>10%</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Enterprise</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>25%</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def _write_minimal_pptx(path: Path) -> None:
    s1 = """<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>
      <p:txBody><a:p><a:r><a:t>Q4 Infrastructure Roadmap</a:t></a:r></a:p></p:txBody></p:sp>
    <p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr>
      <p:txBody><a:p><a:r><a:t>Regional cluster failover target is 18 seconds across dual zones.</a:t></a:r></a:p></p:txBody></p:sp>
  </p:spTree></p:cSld>
</p:sld>"""
    s2 = """<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>
      <p:txBody><a:p><a:r><a:t>Capacity Budget</a:t></a:r></a:p></p:txBody></p:sp>
    <p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr>
      <p:txBody><a:p><a:r><a:t>GPU inference cluster reservation budget for Q4 is $340 thousand.</a:t></a:r></a:p></p:txBody></p:sp>
  </p:spTree></p:cSld>
</p:sld>"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", s1)
        zf.writestr("ppt/slides/slide2.xml", s2)


def test_glossary_expansion_heading_priors_and_page_diversity(tmp_path: Path) -> None:
    expanded, added = expand_query_with_glossary("What was Helios FY2025 capex?")
    assert "purchases of property plant and equipment" in expanded.lower()
    assert added
    assert "financial" in infer_heading_intents("What was Helios FY2025 capex?")

    corpus = tmp_path / "glossary_docs"
    corpus.mkdir()
    (corpus / "helios_cashflow.md").write_text(
        "# Helios Corp Consolidated Cash Flow Statement\n\n## Investing Activities\n\n"
        "In FY2025, Helios Corp purchases of property plant and equipment totaled $84 million.\n",
        encoding="utf-8",
    )
    (corpus / "helios_security.md").write_text(
        "# Helios Security Access Policy\n\n## Authentication Controls\n\n"
        "Production operators rotate hardware multi-factor authentication tokens every 180 days.\n",
        encoding="utf-8",
    )
    for i in range(1, 7):
        (corpus / f"helios_misc_{i}.md").write_text(
            f"# Helios Regional Office Note {i}\n\n## General Operations {i}\n\n"
            f"Helios regional office {i} completed routine FY2025 facilities checklists.\n",
            encoding="utf-8",
        )

    cfg = _make_cfg(tmp_path / "gloss.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(corpus, store, embedder, tc, cfg)
        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
        resp = engine.ask("What was Helios Corp FY2025 capex?", mode="adaptive", trace=True)
        assert resp.debug_trace is not None
        assert resp.debug_trace.glossary_expansions
        packed = store.read_spans(resp.debug_trace.packed_span_ids, scope=None, token_limit=100000)
        assert any("$84 million" in sp.original_text for sp in packed)

        # Page diversity cap check
        fake_spans = [
            packed[0].model_copy(update={"span_id": f"s_p1_{i}", "start_page": 1, "rrf_score": 0.1 - i * 0.01})
            for i in range(4)
        ] + [
            packed[0].model_copy(update={"span_id": "s_p2_0", "start_page": 2, "rrf_score": 0.05})
        ]
        diversified = apply_page_boost_and_diversity(fake_spans, page_boost_weight=0.0, per_page_cap=1, top_window=5)
        assert {diversified[0].start_page, diversified[1].start_page} == {1, 2}
    finally:
        store.close()


def test_whole_document_plan_read_and_read_chunk_lossless(tmp_path: Path) -> None:
    fx = tmp_path / "fx"
    generate_unit_fixtures(fx)
    cfg = _make_cfg(tmp_path / "plan.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(fx, store, embedder, tc, cfg)
        main_doc = next(d for d in store.list_documents() if "main_policy" in d.source_path)
        all_db_spans = {
            r["span_id"]
            for r in store._conn.execute("SELECT span_id FROM spans WHERE doc_id = ?", (main_doc.doc_id,)).fetchall()
        }
        plan = store.plan_document_read(main_doc.doc_id, max_tokens_per_chunk=350)
        assert len(plan) >= 3

        seen_spans: list[str] = []
        for c in plan:
            chunk = store.read_document_chunk(main_doc.doc_id, c["chunk_index"], max_tokens_per_chunk=350)
            assert chunk is not None
            assert chunk["total_chunks"] == len(plan)
            seen_spans.extend(sp["span_id"] for sp in chunk["spans"])

        assert len(seen_spans) == len(set(seen_spans))
        assert set(seen_spans) == all_db_spans
    finally:
        store.close()


def test_native_office_html_csv_parsers_and_clause_diff(tmp_path: Path) -> None:
    docs_dir = tmp_path / "multi_format"
    docs_dir.mkdir()
    _write_minimal_docx(docs_dir / "meridian_sla.docx")
    _write_minimal_pptx(docs_dir / "q4_roadmap.pptx")
    (docs_dir / "portal_guide.html").write_text(
        """<html><head><title>Portal Admin Guide</title><script>var secret=123;</script></head>
        <body><h1>Portal Admin Guide</h1><h2>Session Timeouts</h2>
        <p>Idle admin portal sessions expire automatically after 20 minutes.</p>
        <table><tr><th>Role</th><th>Timeout</th></tr><tr><td>Admin</td><td>20 minutes</td></tr><tr><td>Viewer</td><td>60 minutes</td></tr></table>
        </body></html>""",
        encoding="utf-8",
    )
    (docs_dir / "region_pricing.csv").write_text(
        "Region,Storage_GB_USD,Egress_GB_USD\nUS-East,$0.021,$0.080\nEU-West,$0.024,$0.085\nAP-South,$0.027,$0.095\nME-Central,$0.029,$0.105\n",
        encoding="utf-8",
    )
    (docs_dir / "policy_v1.md").write_text(
        "---\ntitle: Rate Limit Policy v1\nversion: v1.0\n---\n# Rate Limit Policy v1\n\n## Limits\n\n"
        "The Burst Gateway limit is 500 requests per minute.\n",
        encoding="utf-8",
    )
    (docs_dir / "policy_v2.md").write_text(
        "---\ntitle: Rate Limit Policy v2\nversion: v2.0\n---\n# Rate Limit Policy v2\n\n## Limits\n\n"
        "The Burst Gateway limit is 1200 requests per minute.\n\n## New Burst Tier\n\nEnterprise Burst adds 3000 requests per minute.\n",
        encoding="utf-8",
    )

    cfg = _make_cfg(tmp_path / "office.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        report = ingest_paths(docs_dir, store, embedder, tc, cfg)
        assert report.docs_added == 6
        ftypes = {d.file_type for d in store.list_documents()}
        assert {"docx", "pptx", "html", "csv", "markdown"} <= ftypes

        # Script content must be stripped from HTML
        html_doc = next(d for d in store.list_documents() if d.file_type == "html")
        html_spans = store._conn.execute(
            "SELECT original_text FROM spans WHERE doc_id = ?", (html_doc.doc_id,)
        ).fetchall()
        assert all("secret=123" not in r["original_text"] for r in html_spans)

        # CSV 4 rows indexed as 4 row-level table spans
        csv_doc = next(d for d in store.list_documents() if d.file_type == "csv")
        csv_tables = store._conn.execute(
            "SELECT COUNT(*) FROM spans WHERE doc_id = ? AND is_table = 1", (csv_doc.doc_id,)
        ).fetchone()[0]
        assert csv_tables == 4

        # PPTX preserves slide page locators
        pptx_doc = next(d for d in store.list_documents() if d.file_type == "pptx")
        assert pptx_doc.page_count == 2
        pptx_locs = {
            r["locator"]
            for r in store._conn.execute("SELECT locator FROM spans WHERE doc_id = ?", (pptx_doc.doc_id,)).fetchall()
        }
        assert {"p. 1", "p. 2"} <= pptx_locs

        # Deterministic clause-level version diff extracts exact value deltas
        diff = diff_documents(store, "policy_v1.md", "policy_v2.md")
        assert diff["summary"]["modified"] == 1
        assert diff["summary"]["added"] == 1
        vc = diff["modified"][0]["value_changes"]
        assert "500 requests per minute" in vc["removed_values"]
        assert "1200 requests per minute" in vc["added_values"]
    finally:
        store.close()


def test_leaf_incremental_reindexing_and_query_lru_cache(tmp_path: Path) -> None:
    doc_path = tmp_path / "handbook.md"
    sections = [f"# Operations Handbook\n"] + [
        f"\n## Section {i}: Procedure {i}\n\nControl item {i} verifies telemetry latency under {10 + i} milliseconds.\n"
        for i in range(1, 16)
    ]
    doc_path.write_text("\n".join(sections), encoding="utf-8")

    cfg = _make_cfg(tmp_path / "inc.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        r1 = ingest_paths(doc_path, store, embedder, tc, cfg)
        assert r1.docs_added == 1
        assert r1.vectors_reused == 0
        assert r1.vectors_embedded == r1.nodes_created

        # Modify ONLY Section 15 and re-ingest
        sections[-1] = "\n## Section 15: Procedure 15\n\nControl item 15 verifies telemetry latency under 99 milliseconds.\n"
        doc_path.write_text("\n".join(sections), encoding="utf-8")

        r2 = ingest_paths(doc_path, store, embedder, tc, cfg)
        assert r2.docs_updated == 1
        assert r2.vectors_reused >= 25
        assert r2.vectors_embedded <= 4

        # Query-embedding LRU cache hits on repeated queries
        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
        engine.ask("What is Control item 15 latency?", mode="hybrid")
        assert engine.query_cache_misses == 1 and engine.query_cache_hits == 0
        engine.ask("What is Control item 15 latency?", mode="hybrid")
        assert engine.query_cache_misses == 1 and engine.query_cache_hits == 1
        engine.clear_query_cache()
        assert engine.query_cache_hits == 0 and engine.query_cache_misses == 0
    finally:
        store.close()


def test_reversible_table_folding_and_citation_integrity(tmp_path: Path) -> None:
    fx = tmp_path / "fx"
    generate_unit_fixtures(fx)
    cfg = _make_cfg(tmp_path / "fold.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(fx, store, embedder, tc, cfg)
        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
        pack = engine.compile_context(
            task="Compare Cloud Revenue and Net Income in FY2025",
            budget_tokens=2000,
            mode="deep",
        )
        assert pack.folded_tokens_saved > 0
        assert "row continuation" in pack.rendered_text

        # Answer mode with folding enabled still validates citations against exact original_text
        resp = engine.ask(
            "What was the percentage increase in Northwind Cloud Revenue from FY2024 to FY2025?",
            mode="deep",
        )
        assert resp.status == "answered"
        assert resp.usage.folded_tokens_saved > 0
        assert resp.citations
    finally:
        store.close()


class _OverflowOnceChatModel:
    def __init__(self, inner: OfflineTestChatModel) -> None:
        self.inner = inner
        self.calls = 0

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
        self.calls += 1
        if self.calls == 1:
            raise TokenOverflowError(
                "This model's maximum context length is 1400 tokens. However, your messages resulted in 1800 tokens.",
                prompt_tokens=1800,
                max_context_tokens=1400,
            )
        res = self.inner.complete(messages, model, max_output_tokens, temperature, json_mode)
        return ChatCompletionResult(
            content=res.content,
            model=res.model,
            input_tokens=500,
            output_tokens=res.output_tokens,
            cached_input_tokens=400,
            provider_reported=True,
            latency_ms=res.latency_ms,
        )


def test_overflow_calibration_kv_hit_rate_health_and_12_mcp_tools(tmp_path: Path) -> None:
    # 1. HTTP 400/413 overflow parser unit checks (OpenAI + Anthropic formats)
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    oa_resp = httpx.Response(
        400,
        request=req,
        text='{"error":{"message":"This model\'s maximum context length is 8192 tokens. However, your messages resulted in 9450 tokens."}}',
    )
    try:
        _check_http_overflow(oa_resp)
        assert False, "Expected TokenOverflowError"
    except TokenOverflowError as exc:
        assert exc.max_context_tokens == 8192 and exc.prompt_tokens == 9450

    an_resp = httpx.Response(
        400,
        request=req,
        text='{"error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}',
    )
    try:
        _check_http_overflow(an_resp)
        assert False, "Expected TokenOverflowError"
    except TokenOverflowError as exc:
        assert exc.prompt_tokens == 210000 and exc.max_context_tokens == 200000

    # 2. End-to-end calibrated retry, KV-cache hit rate, health audit, and 12 MCP tools
    fx = tmp_path / "fx"
    generate_unit_fixtures(fx)
    cfg = _make_cfg(tmp_path / "wave2_e2e.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(fx, store, embedder, tc, cfg)
        mock_chat = _OverflowOnceChatModel(OfflineTestChatModel(tc))
        engine = AdaptiveRAGEngine(
            store=store, config=cfg, embedder=embedder, chat_model=mock_chat, token_counter=tc
        )
        resp = engine.ask("How long are Standard logs kept?", mode="hybrid", trace=True)
        assert resp.status == "answered"
        assert mock_chat.calls == 2
        assert resp.debug_trace is not None and resp.debug_trace.token_overflow_calibrated is True
        assert resp.usage.total_cached_input_tokens == 400
        assert resp.usage.kv_cache_hit_rate_pct > 0.0

        health = store.health_audit()
        assert 0 < health["health_score"] <= 100
        assert health["card_coverage_pct"] == 100.0
        assert health["image_only_pages"] == 1
        assert health["issues"]

        # Verify all 12 MCP tools including plan_read, read_chunk, diff_documents
        server = DeeperRAGMCPServer(engine=engine)
        docs = store.list_documents()
        main_doc = next(d for d in docs if "main_policy" in d.source_path)
        v1_doc = next(d for d in docs if "version_policy_v1" in d.source_path)
        v2_doc = next(d for d in docs if "version_policy_v2" in d.source_path)
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "plan_read", "arguments": {"doc_id": main_doc.doc_id, "max_tokens_per_chunk": 400}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read_chunk", "arguments": {"doc_id": main_doc.doc_id, "chunk_index": 0, "max_tokens_per_chunk": 400}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "diff_documents", "arguments": {"doc_a": v1_doc.doc_id, "doc_b": v2_doc.doc_id}}},
        ]
        stdin = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
        stdout = io.StringIO()
        server.serve_stdio(stdin=stdin, stdout=stdout)
        out = {r["id"]: r for r in (json.loads(ln) for ln in stdout.getvalue().splitlines() if ln.strip())}
        assert len(out[1]["result"]["tools"]) == 12
        assert out[2]["result"]["isError"] is False
        assert out[3]["result"]["isError"] is False
        assert out[4]["result"]["isError"] is False
        diff_payload = json.loads(out[4]["result"]["content"][0]["text"])
        assert diff_payload["summary"]["modified"] == 1
    finally:
        store.close()


def test_docling_v2_ocr_integration_and_table_recovery(tmp_path: Path, monkeypatch) -> None:
    """Verifies Docling v2.0 PdfPipelineOptions/PdfFormatOption selective scanned-page OCR and table parsing."""
    import sys
    import types
    from deeperrag.ingest.pdf_backend import PdfBackendDoc

    from deeperrag.eval.corpus_builder import build_main_policy_pdf

    pdf_path = tmp_path / "scanned_policy.pdf"
    build_main_policy_pdf(pdf_path, include_appendix_b=True)

    # Stub the exact Docling v2.0 module hierarchy to verify selective page-20 invocation + v2 API wiring
    recorded_calls: list[dict] = []

    class _FakeInputFormat:
        PDF = "pdf"

    class _FakeRapidOcrOptions:
        def __init__(self, force_full_page_ocr: bool = False, lang: list[str] | None = None):
            self.force_full_page_ocr = force_full_page_ocr
            self.lang = lang or ["en"]

    class _FakePdfPipelineOptions:
        def __init__(self):
            self.do_ocr = False
            self.do_table_structure = False
            self.ocr_options = None

    class _FakePdfFormatOption:
        def __init__(self, pipeline_options):
            self.pipeline_options = pipeline_options

    class _FakeDoc:
        def export_to_markdown(self) -> str:
            return (
                "## Scanned Approval Sign-Off\n\n"
                "Executive sign-off authorization code is SIG-8821 approved by Chief Security Officer.\n\n"
                "| Approver | Role | Signed |\n"
                "| --- | --- | --- |\n"
                "| Elena Rostova | CSO | 2025-01-01 |\n"
                "| David Park | VP Infra | 2025-01-01 |\n"
            )

    class _FakeConvResult:
        document = _FakeDoc()

    class _FakeDocumentConverter:
        def __init__(self, format_options=None):
            self.format_options = format_options or {}

        def convert(self, source: str):
            sub_doc = PdfBackendDoc(source)
            page_cnt = len(sub_doc)
            sub_doc.close()
            pdf_opt = self.format_options[_FakeInputFormat.PDF]
            recorded_calls.append(
                {
                    "page_count": page_cnt,
                    "do_ocr": pdf_opt.pipeline_options.do_ocr,
                    "do_table_structure": pdf_opt.pipeline_options.do_table_structure,
                    "force_full_page_ocr": pdf_opt.pipeline_options.ocr_options.force_full_page_ocr,
                    "lang": pdf_opt.pipeline_options.ocr_options.lang,
                }
            )
            return _FakeConvResult()

    m_root = types.ModuleType("docling")
    m_dm = types.ModuleType("docling.datamodel")
    m_bm = types.ModuleType("docling.datamodel.base_models")
    m_bm.InputFormat = _FakeInputFormat  # type: ignore[attr-defined]
    m_po = types.ModuleType("docling.datamodel.pipeline_options")
    m_po.PdfPipelineOptions = _FakePdfPipelineOptions  # type: ignore[attr-defined]
    m_po.RapidOcrOptions = _FakeRapidOcrOptions  # type: ignore[attr-defined]
    m_dc = types.ModuleType("docling.document_converter")
    m_dc.DocumentConverter = _FakeDocumentConverter  # type: ignore[attr-defined]
    m_dc.PdfFormatOption = _FakePdfFormatOption  # type: ignore[attr-defined]

    for name, mod in {
        "docling": m_root,
        "docling.datamodel": m_dm,
        "docling.datamodel.base_models": m_bm,
        "docling.datamodel.pipeline_options": m_po,
        "docling.document_converter": m_dc,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    cfg = _make_cfg(tmp_path / "docling_ocr.sqlite3")
    cfg.chunking.ocr_enabled = True
    cfg.chunking.ocr_backend = "docling"
    cfg.chunking.ocr_docling_engine = "rapidocr"
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        report = ingest_paths(pdf_path, store, embedder, tc, cfg)
        assert report.docs_added == 1
        # Docling v2 must run ONLY on the 1 scanned page (p. 20), NOT all 20 pages!
        assert len(recorded_calls) == 1
        assert recorded_calls[0]["page_count"] == 1
        assert recorded_calls[0]["do_ocr"] is True
        assert recorded_calls[0]["do_table_structure"] is True
        assert recorded_calls[0]["force_full_page_ocr"] is True
        assert recorded_calls[0]["lang"] == ["en"]

        # Verify OCR-recovered text + table landed on p. 20 tagged with ocr_fallback
        p20_nodes = store._conn.execute(
            "SELECT extraction_flags_json, search_text FROM nodes WHERE start_page = 20"
        ).fetchall()
        assert p20_nodes
        assert any("ocr_fallback" in r["extraction_flags_json"] for r in p20_nodes)
        assert any("SIG-8821" in r["search_text"] for r in p20_nodes)
        assert any("Elena Rostova" in r["search_text"] for r in p20_nodes)
        assert any("ocr_fallback" in w for w in report.extraction_warnings)
    finally:
        store.close()


def test_docling_v2_missing_install_hint(tmp_path: Path, monkeypatch) -> None:
    """When docling>=2.0 is absent and ocr_backend='docling', ingestion succeeds with an install hint."""
    from deeperrag.eval.corpus_builder import build_main_policy_pdf
    from deeperrag.ingest import ocr as ocr_mod

    pdf_path = tmp_path / "scan_only_hint.pdf"
    build_main_policy_pdf(pdf_path, include_appendix_b=True)
    monkeypatch.setattr(ocr_mod, "_run_docling_v2_python", lambda *a, **kw: None)
    monkeypatch.setattr(ocr_mod, "_run_docling_v2_cli", lambda *a, **kw: None)

    cfg = _make_cfg(tmp_path / "hint.sqlite3")
    cfg.chunking.ocr_enabled = True
    cfg.chunking.ocr_backend = "docling"
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        report = ingest_paths(pdf_path, store, embedder, tc, cfg)
        assert report.docs_added == 1
        assert any("uv sync --extra ocr" in w for w in report.extraction_warnings)
    finally:
        store.close()

