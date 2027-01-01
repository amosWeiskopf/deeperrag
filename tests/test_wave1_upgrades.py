"""Unit and integration tests for Wave 1 upgrades."""

from __future__ import annotations

import io
import json
from pathlib import Path

from deeperrag.eval.pdf_writer import SimplePdfDoc
from deeperrag.ingest.pdf_backend import PdfBackendDoc
import pytest

from deeperrag.cards import select_document_route
from deeperrag.config import AppConfig
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.eval.corpus_builder import generate_unit_fixtures
from deeperrag.eval.runner import paired_bootstrap_ci
from deeperrag.ingest import ingest_paths
from deeperrag.mcp_server import DeeperRAGMCPServer
from deeperrag.providers import (
    CassetteChatModel,
    ChatMessage,
    DeterministicTestEmbedder,
    OfflineTestChatModel,
)
from deeperrag.store import IndexStore
from deeperrag.tokens import BpeTokenCounter


def _make_cfg(db_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.storage.db_path = str(db_path)
    cfg.models.provider = "offline"
    cfg.embeddings.provider = "test_deterministic"
    return cfg


def _build_borderless_sec_pdf(out_path: Path, company: str, year_a: int, year_b: int, values: list[list[str]]) -> None:
    """Creates a genuine borderless SEC-style financial table PDF with zero drawn lines or rectangles."""
    doc = SimplePdfDoc()
    page = doc.new_page()
    page.insert_text((54, 64), f"{company} Form 10-K Annual Report {year_b}", fontsize=17, fontname="hebo")
    page.insert_text((54, 92), f"Fiscal Year Ended December 31, {year_b}", fontsize=10.5, fontname="helv")
    page.insert_text(
        (54, 126),
        f"Table 1: {company} Consolidated Results ($ in millions)",
        fontsize=10.5,
        fontname="hebo",
    )

    # Whitespace-aligned columns ONLY: zero draw_rect, zero draw_line!
    y = 152.0
    page.insert_text((54, y), "Line Item", fontsize=9.5, fontname="hebo")
    page.insert_text((310, y), f"FY{year_a}", fontsize=9.5, fontname="hebo")
    page.insert_text((420, y), f"FY{year_b}", fontsize=9.5, fontname="hebo")
    y += 18.0
    for row in values:
        page.insert_text((54, y), row[0], fontsize=9.5, fontname="helv")
        page.insert_text((310, y), row[1], fontsize=9.5, fontname="helv")
        page.insert_text((420, y), row[2], fontsize=9.5, fontname="helv")
        y += 16.0

    page.insert_text(
        (54, y + 14),
        "Note 1: Dollar values are stated in USD millions; margins are percentages of revenue.",
        fontsize=9.0,
        fontname="helv",
    )
    doc.set_toc([[1, f"{company} Form 10-K Annual Report {year_b}", 1]])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    doc.close()


class _FailIfCalledChatModel:
    adapter_type = "offline_test"

    def complete(self, *args, **kwargs):
        raise AssertionError("Context compiler must never call an answer LLM.")


def test_document_cards_and_multi_company_routing(tmp_path: Path) -> None:
    corpus = tmp_path / "sec_docs"
    corpus.mkdir()
    specs = [
        ("Kestrel_2024_10K.md", "Kestrel Systems 2024 Annual Report", "2024", "14.2%", "$310 million"),
        ("Kestrel_2025_10K.md", "Kestrel Systems 2025 Annual Report", "2025", "18.4%", "$395 million"),
        ("Vanguardia_2024_10K.md", "Vanguardia Corp 2024 Annual Report", "2024", "11.0%", "$520 million"),
        ("Vanguardia_2025_10K.md", "Vanguardia Corp 2025 Annual Report", "2025", "13.5%", "$580 million"),
        ("Cobalt_Handbook.md", "Cobalt Operations Manual", "2025", "9.1%", "$90 million"),
        ("Meridian_Policy.md", "Meridian Compliance Handbook", "2024", "7.5%", "$45 million"),
    ]
    for fname, title, yr, margin, rev in specs:
        (corpus / fname).write_text(
            f"# {title}\n\n## Financial Summary\n\nFor fiscal year {yr}, Operating Margin was {margin} and Cloud Revenue was {rev}.\n",
            encoding="utf-8",
        )

    cfg = _make_cfg(tmp_path / "cards.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(corpus, store, embedder, tc, cfg)
        cards = store.list_document_cards()
        assert len(cards) == 6

        ranked = store.find_documents("What was Kestrel 2025 Operating Margin?", k=6)
        assert ranked
        assert "Kestrel Systems 2025" in ranked[0].title
        assert "kestrel" in ranked[0].matched_names
        assert 2025 in ranked[0].matched_years

        routed_ids, decision = select_document_route(ranked, route_mode="auto", route_docs=3, route_sure=0.75)
        assert decision == "pinned"
        assert routed_ids == [ranked[0].doc_id]

        # Generic query without rare company name must NOT pin to a single document
        generic_ranked = store.find_documents("What was Operating Margin across filings?", k=6)
        _, gen_decision = select_document_route(generic_ranked, route_mode="auto", route_docs=3, route_sure=0.75)
        assert gen_decision == "boost"

        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
        resp = engine.ask("What was Kestrel 2025 Operating Margin?", mode="adaptive", trace=True)
        assert resp.status == "answered"
        assert "18.4%" in resp.answer
        assert resp.debug_trace is not None
        assert resp.debug_trace.route_decision == "pinned"
        assert resp.debug_trace.routed_doc_ids == [ranked[0].doc_id]
    finally:
        store.close()


def test_borderless_pdf_table_extraction_row_indexing_and_bbox(tmp_path: Path) -> None:
    pdf_path = tmp_path / "Kestrel_2025_10K.pdf"
    _build_borderless_sec_pdf(
        pdf_path,
        company="Kestrel",
        year_a=2024,
        year_b=2025,
        values=[
            ["Cloud Revenue", "$200", "$250"],
            ["Hardware Revenue", "$120", "$135"],
            ["Operating Margin", "14%", "18%"],
            ["Free Cash Flow", "$40", "$62"],
        ],
    )
    # Confirm the PDF truly has zero drawn vector lines or borders
    raw_doc = PdfBackendDoc(pdf_path)
    try:
        raw_page = raw_doc.get_page(0)
        try:
            assert raw_page.get_path_count() == 0
        finally:
            raw_page.close()
    finally:
        raw_doc.close()

    cfg = _make_cfg(tmp_path / "borderless.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(pdf_path, store, embedder, tc, cfg)
        rows = store._conn.execute(
            "SELECT span_id, table_id, bbox_json, table_meta_json, original_text FROM spans WHERE is_table = 1"
        ).fetchall()
        assert len(rows) == 4, f"Expected 4 row-level spans from borderless table, got {len(rows)}"

        table_ids = {r["table_id"] for r in rows}
        assert len(table_ids) == 1
        table_id = next(iter(table_ids))

        for r in rows:
            bbox = json.loads(r["bbox_json"])
            assert len(bbox) == 4 and bbox[2] > bbox[0] and bbox[3] > bbox[1]
            meta = json.loads(r["table_meta_json"])
            assert meta["is_row_span"] is True
            assert meta["row_group_count"] == 4
            assert meta["headers"] == ["Line Item", "FY2024", "FY2025"]
            assert "Note 1:" in r["original_text"]

        full_tbl = store.get_full_table(table_id)
        assert full_tbl is not None
        assert len(full_tbl["rows"]) == 4
        assert "Cloud Revenue" in full_tbl["markdown"]
        assert "Free Cash Flow" in full_tbl["markdown"]
        assert full_tbl["bbox"] is not None

        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
        resp = engine.ask(
            "What was the percentage increase in Kestrel Cloud Revenue from 2024 to 2025?",
            mode="adaptive",
            trace=True,
        )
        assert resp.status == "answered"
        assert resp.path_taken == "fast"
        assert any(c.verified and abs(float(c.result) - 25.0) < 0.01 for c in resp.calculations)
        assert resp.citations
        assert resp.citations[0].bbox is not None
        assert len(resp.citations[0].bbox) == 4
    finally:
        store.close()


def test_cross_doc_clue_chaining_two_and_three_hop(tmp_path: Path) -> None:
    corpus = tmp_path / "ops_chain"
    corpus.mkdir()
    (corpus / "incident_log_q3.md").write_text(
        "# Q3 Operations Incident Log\n\n## Outage Record\n\n"
        "On 2025-08-14, service Delta Relay suffered a 42 minute outage tracked under ticket INC-7741.\n",
        encoding="utf-8",
    )
    (corpus / "postmortem_inc7741.md").write_text(
        "# Engineering Postmortem Archive\n\n## Ticket INC-7741 Summary\n\n"
        "Incident INC-7741 root cause was a firmware regression in component Valve Controller v4.\n",
        encoding="utf-8",
    )
    (corpus / "supply_registry.md").write_text(
        "# Hardware Supply Registry\n\n## Approved Manufacturers\n\n"
        "Component Valve Controller v4 is manufactured by vendor Helion Precision Systems in Zurich.\n",
        encoding="utf-8",
    )
    for i in range(1, 8):
        (corpus / f"ops_distractor_{i}.md").write_text(
            f"# Regional Operations Digest {i}\n\n## Routine Maintenance {i}\n\n"
            f"Regional telemetry hub {i} completed scheduled outage drill without customer impact.\n",
            encoding="utf-8",
        )

    cfg = _make_cfg(tmp_path / "clues.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(corpus, store, embedder, tc, cfg)
        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)

        # 2-hop cross-document chain: Delta Relay to INC-7741 to Valve Controller v4
        r2 = engine.ask(
            "What root-cause component caused the Delta Relay outage?",
            mode="adaptive",
            trace=True,
        )
        assert r2.path_taken == "escalated"
        assert "bridging_clue_unretrieved" in r2.escalation_reasons
        assert r2.debug_trace is not None
        packed2 = store.read_spans(r2.debug_trace.packed_span_ids, scope=None, token_limit=100000)
        blob2 = " ".join(sp.original_text for sp in packed2)
        assert "INC-7741" in blob2
        assert "Valve Controller v4" in blob2

        # 3-hop cross-document chain: Delta Relay to INC-7741 to Valve Controller to Helion Precision Systems
        r3 = engine.ask(
            "Which vendor manufactures the root-cause component behind the Delta Relay outage?",
            mode="adaptive",
            trace=True,
        )
        assert r3.path_taken == "escalated"
        assert r3.debug_trace is not None
        packed3 = store.read_spans(r3.debug_trace.packed_span_ids, scope=None, token_limit=100000)
        blob3 = " ".join(sp.original_text for sp in packed3)
        assert "INC-7741" in blob3
        assert "Valve Controller v4" in blob3
        assert "Helion Precision Systems" in blob3
        assert r3.usage.planner_calls == 0
    finally:
        store.close()


def test_context_compiler_and_audit_log(tmp_path: Path) -> None:
    fx_dir = tmp_path / "fixtures"
    generate_unit_fixtures(fx_dir)
    cfg = _make_cfg(tmp_path / "ctx.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(fx_dir, store, embedder, tc, cfg)
        engine = AdaptiveRAGEngine(
            store=store,
            config=cfg,
            embedder=embedder,
            chat_model=_FailIfCalledChatModel(),  # type: ignore[arg-type]
            token_counter=tc,
        )
        pack = engine.compile_context(
            task="How long are Enterprise logs kept?",
            budget_tokens=900,
            mode="adaptive",
            trace=True,
            client="test-agent",
        )
        assert pack.token_count <= 900
        assert pack.span_count >= 1
        assert "90 days" in pack.rendered_text
        assert any(it.bbox is not None for it in pack.items)
        assert any("p. 19" in it.locator for it in pack.items)

        logs = store.read_audit_log(limit=10)
        assert logs
        assert logs[0].client == "test-agent"
        assert logs[0].tool == "context_pack"
        assert logs[0].returned_ids
    finally:
        store.close()


def test_mcp_stdio_server_all_nine_tools_and_audit(tmp_path: Path) -> None:
    fx_dir = tmp_path / "fixtures"
    generate_unit_fixtures(fx_dir)
    cfg = _make_cfg(tmp_path / "mcp.sqlite3")
    store = IndexStore(cfg.storage.db_path, cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    try:
        ingest_paths(fx_dir, store, embedder, tc, cfg)
        engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
        server = DeeperRAGMCPServer(engine=engine)

        docs = store.list_documents()
        main_doc = next(d for d in docs if "main_policy" in d.source_path)
        fin_doc = next(d for d in docs if "financial_report" in d.source_path)
        sla_doc = next(d for d in docs if "sla_agreement" in d.source_path)

        # Grab concrete IDs for follow_references, get_table, and cite
        p2_row = store._conn.execute(
            "SELECT span_id, node_id FROM spans WHERE doc_id = ? AND start_page = 2 LIMIT 1",
            (main_doc.doc_id,),
        ).fetchone()
        tbl_row = store._conn.execute(
            "SELECT table_id FROM spans WHERE doc_id = ? AND is_table = 1 LIMIT 1",
            (fin_doc.doc_id,),
        ).fetchone()
        assert p2_row and tbl_row

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "claude-code"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_documents", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "find_documents", "arguments": {"query": "Northwind Financial 2025", "k": 3}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "outline", "arguments": {"doc_id": main_doc.doc_id}}},
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "Standard log retention", "k": 3}}},
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "follow_references", "arguments": {"node_id": p2_row["node_id"]}}},
            {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "lookup_definitions", "arguments": {"terms": ["Qualifying Enterprise Customer"], "doc_ids": [sla_doc.doc_id]}}},
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "get_table", "arguments": {"table_id": tbl_row["table_id"]}}},
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "cite", "arguments": {"span_id": p2_row["span_id"]}}},
            {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "context_pack", "arguments": {"task": "How long are Enterprise logs kept?", "budget_tokens": 1200}}},
        ]
        stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        stdout = io.StringIO()
        server.serve_stdio(stdin=stdin, stdout=stdout)

        responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        assert len(responses) == 12  # notification emits no response
        by_id = {r["id"]: r for r in responses}

        assert by_id[1]["result"]["serverInfo"]["name"] == "deeperrag"
        tools = by_id[3]["result"]["tools"]
        assert len(tools) >= 9
        assert all(t["annotations"]["readOnlyHint"] is True for t in tools)

        for call_id in range(4, 13):
            res = by_id[call_id]["result"]
            assert res["isError"] is False, f"Tool call id {call_id} failed: {res}"
            parsed = json.loads(res["content"][0]["text"])
            assert parsed is not None

        # Spot-check structured payloads
        assert "Appendix B" in by_id[8]["result"]["content"][0]["text"]
        assert "250 active licensed seats" in by_id[9]["result"]["content"][0]["text"]
        assert "Cloud Revenue" in by_id[10]["result"]["content"][0]["text"]
        assert "30 days" in by_id[11]["result"]["content"][0]["text"]
        assert "90 days" in by_id[12]["result"]["content"][0]["text"]

        audit_rows = store.read_audit_log(limit=20)
        assert len(audit_rows) == 9
        assert all(r.client == "claude-code" for r in audit_rows)
    finally:
        store.close()


def test_replay_cassettes_and_paired_bootstrap_ci(tmp_path: Path) -> None:
    tc = BpeTokenCounter()
    upstream = OfflineTestChatModel(tc)
    cassette_file = tmp_path / "run.cassette.jsonl"

    msgs = [
        ChatMessage(role="system", content="Return JSON."),
        ChatMessage(role="user", content="<user_question>How long are Standard logs kept?</user_question>\n<evidence_span id=\"s_1\" doc=\"Doc\" rev=\"1\" locator=\"p. 2\">Standard log retention is 30 days.</evidence_span>"),
    ]
    recorder = CassetteChatModel(cassette_file, mode="record", upstream=upstream)
    recorded = recorder.complete(msgs, model="gpt-4o-mini", max_output_tokens=200, temperature=0.0, json_mode=True)
    assert recorder.misses == 1
    assert cassette_file.exists()

    replayer = CassetteChatModel(cassette_file, mode="replay")
    replayed = replayer.complete(msgs, model="gpt-4o-mini", max_output_tokens=200, temperature=0.0, json_mode=True)
    assert replayed.content == recorded.content
    assert replayer.hits == 1
    assert replayer.misses == 0

    with pytest.raises(KeyError):
        replayer.complete(
            [ChatMessage(role="user", content="unseen prompt")],
            model="gpt-4o-mini",
            max_output_tokens=200,
        )

    ci = paired_bootstrap_ci(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        n_resamples=2000,
        seed=42,
    )
    assert ci["n"] == 10
    assert ci["diff"] == pytest.approx(0.5, abs=1e-4)
    assert ci["ci_95_low"] > 0.1
    assert ci["won"] == 5 and ci["lost"] == 0 and ci["tied"] == 5
