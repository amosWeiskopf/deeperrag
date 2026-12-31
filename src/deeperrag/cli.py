"""Command-line interface for deeperrag (`rag` console script)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from deeperrag.config import ALL_MODES, AppConfig, QueryMode, load_config
from deeperrag.diffing import diff_documents
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.eval.runner import run_evaluation
from deeperrag.ingest import ingest_paths
from deeperrag.mcp_server import serve_mcp_stdio
from deeperrag.models import QueryResponse, ScopeFilter
from deeperrag.providers import build_embedder
from deeperrag.store import IndexCompatibilityError, IndexStore
from deeperrag.tokens import BpeTokenCounter


def _resolve_store_path(cfg: AppConfig, db_override: str | None) -> Path:
    return Path(db_override or cfg.storage.db_path).expanduser()


def _format_human_answer(resp: QueryResponse) -> str:
    lines = [
        f"Status: {resp.status}",
        f"Mode: {resp.mode} | Path: {resp.path_taken} | Stop: {resp.stop_reason}",
        "",
        resp.answer,
    ]
    if resp.calculations:
        lines.append("")
        lines.append("Verified calculations:")
        for c in resp.calculations:
            unit = f" {c.unit}" if c.unit else ""
            lines.append(f"  - {c.label}: {c.result}{unit} (verified={c.verified})")
    if resp.citations:
        lines.append("")
        lines.append("Citations:")
        for i, cit in enumerate(resp.citations, start=1):
            lines.append(
                f"  [{i}] {cit.doc_title} (rev {cit.revision}, {cit.locator}, span {cit.span_id}): "
                f'"{cit.quote}"'
            )
    if resp.missing_evidence:
        lines.append("")
        lines.append("Missing evidence:")
        for m in resp.missing_evidence:
            lines.append(f"  - {m}")
    if resp.extraction_warnings:
        lines.append("")
        lines.append("Extraction warnings:")
        for w in resp.extraction_warnings:
            lines.append(f"  - {w}")
    if resp.validation_warnings:
        lines.append("")
        lines.append("Validation warnings:")
        for w in resp.validation_warnings:
            lines.append(f"  - {w}")

    cost_str = (
        "unknown"
        if resp.usage.total_cost_usd is None
        else f"${resp.usage.total_cost_usd:.6f}"
    )
    lines.extend(
        [
            "",
            (
                f"Usage ({resp.usage.adapter_type}): "
                f"packed={resp.usage.packed_span_count} spans ({resp.usage.packed_context_tokens} tok), "
                f"gen_in={resp.usage.total_generation_input_tokens}, "
                f"gen_out={resp.usage.total_generation_output_tokens}, "
                f"planner_calls={resp.usage.planner_calls}, "
                f"answer_calls={resp.usage.answer_calls}, "
                f"rounds={resp.usage.rounds_used}, "
                f"node_reads={resp.usage.additional_node_reads}, "
                f"cost={cost_str}, "
                f"total={resp.timings.total_ms:.1f} ms"
            ),
        ]
    )
    if resp.debug_trace is not None:
        lines.append("")
        lines.append("Debug trace:")
        lines.append(json.dumps(resp.debug_trace.model_dump(mode="json"), indent=2))
    return "\n".join(lines)


def _cmd_ingest(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.ocr:
        cfg.chunking.ocr_enabled = True
    if args.ocr_backend:
        cfg.chunking.ocr_backend = args.ocr_backend
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        embedder = build_embedder(cfg)
        tc = BpeTokenCounter()
        report = ingest_paths(
            target_path=args.path,
            store=store,
            embedder=embedder,
            token_counter=tc,
            config=cfg,
            tags=args.tag,
            rebuild=args.rebuild,
        )
        if args.json:
            print(json.dumps(report.model_dump(mode="json"), indent=2))
        else:
            print(
                f"Ingested {args.path}: added={report.docs_added}, updated={report.docs_updated}, "
                f"unchanged={report.docs_unchanged}, nodes={report.nodes_created}, "
                f"spans={report.spans_created}, links={report.links_created}, "
                f"definitions={report.definitions_created}, embed_tok={report.embedding_tokens}, "
                f"vecs_embedded={report.vectors_embedded}, vecs_reused={report.vectors_reused}, "
                f"total={report.total_ms:.1f} ms"
            )
            for w in report.extraction_warnings:
                print(f"  WARNING: {w}")
        return 0
    finally:
        store.close()


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        summary = store.status_summary()
        health = store.health_audit() if args.health else None
        if args.json:
            out_obj = {**summary, "health": health} if health is not None else summary
            print(json.dumps(out_obj, indent=2))
        else:
            print(f"Index: {summary['db_path']} (journal={summary['journal_mode']})")
            print(
                f"Model: {summary['embedding_model']} (dim={summary['embedding_dim']}) | "
                f"Tokenizer: {summary['tokenizer_id']} | Schema v{summary['schema_version']} | "
                f"Gen {summary['generation']}"
            )
            print(
                f"Docs: {summary['documents']} | Spans: {summary['spans']} | "
                f"Links: {summary['links']} (unresolved={summary['unresolved_links']}) | "
                f"Definitions: {summary['definitions']} | "
                f"Vectors: {summary['vectors']} ({summary['estimated_vector_ram_mb']} MB)"
            )
            print(f"Nodes by type: {summary['node_counts']}")
            if summary["flagged_documents"]:
                print("Flagged extraction warnings:")
                for item in summary["flagged_documents"]:
                    for w in item["warnings"]:
                        print(f"  - {w}")
            if health is not None:
                print(
                    f"Health score: {health['health_score']}/100 | "
                    f"Cards: {health['card_coverage_pct']}% | "
                    f"Link resolution: {health['link_resolution_pct']}% | "
                    f"Orphan sections: {health['orphan_sections']} | "
                    f"Scan pages: {health['scan_page_pct']}%"
                )
                for issue in health["issues"]:
                    print(f"  - {issue}")
        return 0
    finally:
        store.close()


def _cmd_inspect(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        meta = store.get_node_meta(args.node_id)
        if meta is None:
            print(f"Node not found: {args.node_id}", file=sys.stderr)
            return 1
        children = store.get_children(args.node_id, limit=20)
        resolved_links, unresolved = store.get_links_for_node(args.node_id, direction="both")
        payload = {
            "node": meta.model_dump(mode="json"),
            "children": [
                {"node_id": c.node_id, "node_type": c.node_type, "title": c.title, "locator": c.locator}
                for c in children
            ],
            "resolved_links": [
                {
                    "link_type": lnk.link_type,
                    "source": lnk.source_node_id,
                    "target": tgt.node_id if tgt else None,
                    "target_title": tgt.title if tgt else None,
                    "raw_target": lnk.raw_target,
                }
                for lnk, tgt in resolved_links
            ],
            "unresolved_links": [
                {"link_type": lnk.link_type, "raw_target": lnk.raw_target} for lnk in unresolved
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0
    finally:
        store.close()


def _cmd_delete(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        deleted = store.delete_document(args.target)
        if not deleted:
            print(f"Document not found: {args.target}", file=sys.stderr)
            return 1
        print(f"Deleted document: {args.target}")
        return 0
    finally:
        store.close()


def _cmd_ask(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        scope = ScopeFilter(
            doc_ids=args.doc_id or None,
            path_prefix=args.path_prefix or None,
            tags=args.tag or None,
        )
        engine = AdaptiveRAGEngine(store=store, config=cfg)
        resp = engine.ask(
            question=args.question,
            mode=args.mode,
            scope=None if scope.is_empty() else scope,
            trace=args.trace,
            max_cost_usd=args.max_cost_usd,
        )
        if args.json:
            print(json.dumps(resp.model_dump(mode="json"), indent=2))
        else:
            print(_format_human_answer(resp))
        return 0 if resp.status in ("answered", "insufficient_evidence", "budget_exceeded") else 1
    finally:
        store.close()


def _cmd_find_docs(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        hits = store.find_documents(args.query, scope=None, k=args.k)
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "doc_id": h.doc_id,
                            "title": h.title,
                            "score": h.score,
                            "bm25_score": h.bm25_score,
                            "name_score": h.name_score,
                            "year_score": h.year_score,
                            "matched_names": h.matched_names,
                            "matched_years": h.matched_years,
                        }
                        for h in hits
                    ],
                    indent=2,
                )
            )
        else:
            for idx, h in enumerate(hits, start=1):
                print(
                    f"[{idx}] {h.title} ({h.doc_id}) | score={h.score:.3f} "
                    f"(bm25={h.bm25_score:.2f}, names={h.matched_names}, years={h.matched_years})"
                )
        return 0
    finally:
        store.close()


def _cmd_context(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        scope = ScopeFilter(
            doc_ids=args.doc_id or None,
            path_prefix=args.path_prefix or None,
            tags=args.tag or None,
        )
        engine = AdaptiveRAGEngine(store=store, config=cfg)
        pack = engine.compile_context(
            task=args.task,
            budget_tokens=args.budget,
            mode=args.mode,
            scope=None if scope.is_empty() else scope,
            trace=args.trace,
            client="cli",
        )
        if args.json:
            print(json.dumps(pack.model_dump(mode="json"), indent=2))
        else:
            print(
                f"ContextPack: mode={pack.mode} | path={pack.path_taken} | "
                f"route={pack.route_decision} ({pack.routed_doc_ids}) | "
                f"{pack.span_count} spans ({pack.token_count}/{pack.budget_tokens} tok) | "
                f"total={pack.timings.total_ms:.1f} ms"
            )
            print("")
            print(pack.rendered_text)
        return 0
    finally:
        store.close()


def _cmd_serve_mcp(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        serve_mcp_stdio(store=store, config=cfg)
        return 0
    finally:
        store.close()


def _cmd_plan_read(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        plan = store.plan_document_read(args.doc_id, max_tokens_per_chunk=args.chunk_tokens)
        if args.json:
            print(json.dumps({"doc_id": args.doc_id, "total_chunks": len(plan), "chunks": plan}, indent=2))
        else:
            print(f"Plan for {args.doc_id}: {len(plan)} lossless section-aligned chunk(s)")
            for c in plan:
                print(
                    f"  chunk {c['chunk_index']}: {c['span_count']} spans ({c['token_count']} tok, "
                    f"{c['start_locator']} to {c['end_locator']}) | sections={c['sections']}"
                )
        return 0
    finally:
        store.close()


def _cmd_read_chunk(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        chunk = store.read_document_chunk(
            args.doc_id, args.chunk_index, max_tokens_per_chunk=args.chunk_tokens
        )
        if chunk is None:
            print(f"Chunk {args.chunk_index} not found for {args.doc_id}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(chunk, indent=2))
        else:
            print(
                f"Chunk {chunk['chunk_index'] + 1}/{chunk['total_chunks']} of {args.doc_id} "
                f"({chunk['span_count']} spans, {chunk['token_count']} tok, "
                f"{chunk['start_locator']} to {chunk['end_locator']})"
            )
            for sp in chunk["spans"]:
                print(f"\n[{sp['span_id']}] {sp['locator']} | {sp['heading_path']}\n{sp['original_text']}")
        return 0
    finally:
        store.close()


def _cmd_diff(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        result = diff_documents(store, args.doc_a, args.doc_b)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            s = result["summary"]
            print(
                f"Diff: {result['doc_a']['title']} vs {result['doc_b']['title']} | "
                f"modified={s['modified']}, added={s['added']}, removed={s['removed']}, unchanged={s['unchanged']}"
            )
            for m in result["modified"]:
                vc = m["value_changes"]
                print(
                    f"  MODIFIED [{m['clause_key']}] (sim={m['similarity']}): "
                    f"removed={vc['removed_values']} added={vc['added_values']}"
                )
            for a in result["added"]:
                print(f"  ADDED    [{a['clause_key']}] ({a['locator']}): {a['text'][:120]}")
            for r in result["removed"]:
                print(f"  REMOVED  [{r['clause_key']}] ({r['locator']}): {r['text'][:120]}")
        return 0
    finally:
        store.close()


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        entries = store.read_audit_log(limit=args.limit)
        if args.json:
            print(json.dumps([e.model_dump(mode="json") for e in entries], indent=2))
        else:
            for e in entries:
                print(
                    f"{e.timestamp_utc}  {e.client:12s}  {e.tool:22s}  "
                    f"ids={len(e.returned_ids):2d}  {e.latency_ms:6.1f}ms  {json.dumps(e.params)}"
                )
        return 0
    finally:
        store.close()


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    store = IndexStore(_resolve_store_path(cfg, args.db), cfg)
    try:
        if args.corpus:
            embedder = build_embedder(cfg)
            tc = BpeTokenCounter()
            ingest_paths(args.corpus, store, embedder, tc, cfg, rebuild=args.rebuild)
        raw_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        modes: list[QueryMode] = []
        for m in raw_modes:
            if m not in ALL_MODES:
                print(f"Unknown mode '{m}'. Valid modes: {', '.join(ALL_MODES)}", file=sys.stderr)
                return 2
            modes.append(m)  # type: ignore[arg-type]
        summary = run_evaluation(
            dataset_path=args.dataset,
            store=store,
            config=cfg,
            modes=modes,
            out_dir=args.out,
            max_eval_usd=args.max_eval_usd,
            record_cassettes=args.record_cassettes,
            replay_cassettes=args.replay_cassettes,
        )
        print(f"Evaluation complete. Reports written to {Path(args.out).resolve()}")
        for m in modes:
            ms = summary["modes"][m]
            print(
                f"  {m:20s} | cov={ms['complete_coverage_count']}/{ms['answerable_n']} "
                f"({ms['complete_coverage_pct']:5.1f}%) | hard={ms['hard_complete_coverage_pct']:5.1f}% | "
                f"esc={ms['escalation_rate_pct']:5.1f}% | tok={ms['mean_packed_tokens']:6.1f} | "
                f"warm_p95={ms['warm_p95_ms']:5.1f}ms"
            )
        return 0
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag",
        description="Cost-bounded adaptive hierarchical RAG engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest PDF, Markdown, or plain text files into SQLite index.")
    p_ing.add_argument("path", help="File or directory to ingest.")
    p_ing.add_argument("--db", default=None, help="Path to SQLite index database.")
    p_ing.add_argument("--config", default=None, help="Path to TOML configuration file.")
    p_ing.add_argument("--tag", action="append", default=[], help="Attach scope tag to ingested documents.")
    p_ing.add_argument("--ocr", action="store_true", help="Enable OCR on image-only scanned PDF pages (Docling v2.0 default).")
    p_ing.add_argument("--ocr-backend", choices=["docling", "tesseract", "auto"], default=None, help="Select OCR backend for --ocr.")
    p_ing.add_argument("--rebuild", action="store_true", help="Reset and rebuild index from scratch.")
    p_ing.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_ing.set_defaults(func=_cmd_ingest)

    p_st = sub.add_parser("status", help="Show index statistics, vector RAM, and extraction warnings.")
    p_st.add_argument("--db", default=None)
    p_st.add_argument("--config", default=None)
    p_st.add_argument("--health", action="store_true", help="Compute 0 to 100 graph and index health audit.")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_status)

    p_ins = sub.add_parser("inspect", help="Inspect a stored tree node, its children, and its links.")
    p_ins.add_argument("node_id", help="Node ID to inspect.")
    p_ins.add_argument("--db", default=None)
    p_ins.add_argument("--config", default=None)
    p_ins.set_defaults(func=_cmd_inspect)

    p_del = sub.add_parser("delete", help="Delete a document by doc_id or canonical source_path.")
    p_del.add_argument("target", help="Document ID or canonical path.")
    p_del.add_argument("--db", default=None)
    p_del.add_argument("--config", default=None)
    p_del.set_defaults(func=_cmd_delete)

    p_ask = sub.add_parser("ask", help="Query the indexed corpus.")
    p_ask.add_argument("question", help="Natural-language question.")
    p_ask.add_argument("--mode", choices=list(ALL_MODES), default=None)
    p_ask.add_argument("--db", default=None)
    p_ask.add_argument("--config", default=None)
    p_ask.add_argument("--doc-id", action="append", default=[])
    p_ask.add_argument("--path-prefix", default=None)
    p_ask.add_argument("--tag", action="append", default=[])
    p_ask.add_argument("--max-cost-usd", type=float, default=None)
    p_ask.add_argument("--trace", action="store_true")
    p_ask.add_argument("--json", action="store_true")
    p_ask.set_defaults(func=_cmd_ask)

    p_ev = sub.add_parser("eval", help="Run multi-mode evaluation on a labeled JSONL dataset.")
    p_ev.add_argument("--dataset", required=True, help="Path to evaluation JSONL dataset.")
    p_ev.add_argument("--modes", default="dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep")
    p_ev.add_argument("--corpus", default=None, help="Optional corpus path to ingest before evaluating.")
    p_ev.add_argument("--db", default=None)
    p_ev.add_argument("--config", default=None)
    p_ev.add_argument("--out", default="./eval/results")
    p_ev.add_argument("--max-eval-usd", type=float, default=None)
    p_ev.add_argument("--record-cassettes", default=None, help="Record live LLM calls to JSONL cassette.")
    p_ev.add_argument("--replay-cassettes", default=None, help="Replay recorded LLM calls offline from JSONL.")
    p_ev.add_argument("--rebuild", action="store_true")
    p_ev.set_defaults(func=_cmd_eval)

    p_fd = sub.add_parser("find-docs", help="Rank documents using Document Cards (rare names + years + BM25).")
    p_fd.add_argument("query", help="Question or entity query.")
    p_fd.add_argument("--k", type=int, default=5)
    p_fd.add_argument("--db", default=None)
    p_fd.add_argument("--config", default=None)
    p_fd.add_argument("--json", action="store_true")
    p_fd.set_defaults(func=_cmd_find_docs)

    p_ctx = sub.add_parser("context", help="Compile a cited, token-budgeted context pack with zero answer LLM calls.")
    p_ctx.add_argument("task", help="Task or question to compile evidence for.")
    p_ctx.add_argument("--budget", type=int, default=3000, help="Max source tokens in compiled pack.")
    p_ctx.add_argument("--mode", choices=list(ALL_MODES), default=None)
    p_ctx.add_argument("--db", default=None)
    p_ctx.add_argument("--config", default=None)
    p_ctx.add_argument("--doc-id", action="append", default=[])
    p_ctx.add_argument("--path-prefix", default=None)
    p_ctx.add_argument("--tag", action="append", default=[])
    p_ctx.add_argument("--trace", action="store_true")
    p_ctx.add_argument("--json", action="store_true")
    p_ctx.set_defaults(func=_cmd_context)

    p_mcp = sub.add_parser("serve-mcp", help="Run the read-only local stdio MCP server for AI agents.")
    p_mcp.add_argument("--db", default=None)
    p_mcp.add_argument("--config", default=None)
    p_mcp.set_defaults(func=_cmd_serve_mcp)

    p_aud = sub.add_parser("audit", help="Display the append-only read and MCP audit log.")
    p_aud.add_argument("--limit", type=int, default=30)
    p_aud.add_argument("--db", default=None)
    p_aud.add_argument("--config", default=None)
    p_aud.add_argument("--json", action="store_true")
    p_aud.set_defaults(func=_cmd_audit)

    p_pr = sub.add_parser("plan-read", help="Plan lossless section-aligned chunks for whole-document synthesis.")
    p_pr.add_argument("doc_id", help="Document ID to plan.")
    p_pr.add_argument("--chunk-tokens", type=int, default=3500)
    p_pr.add_argument("--db", default=None)
    p_pr.add_argument("--config", default=None)
    p_pr.add_argument("--json", action="store_true")
    p_pr.set_defaults(func=_cmd_plan_read)

    p_rc = sub.add_parser("read-chunk", help="Read one planned lossless whole-document chunk.")
    p_rc.add_argument("doc_id", help="Document ID.")
    p_rc.add_argument("chunk_index", type=int, help="Zero-based chunk index from plan-read.")
    p_rc.add_argument("--chunk-tokens", type=int, default=3500)
    p_rc.add_argument("--db", default=None)
    p_rc.add_argument("--config", default=None)
    p_rc.add_argument("--json", action="store_true")
    p_rc.set_defaults(func=_cmd_read_chunk)

    p_df = sub.add_parser("diff", help="Run a deterministic clause-level version diff between two documents.")
    p_df.add_argument("doc_a", help="First document ID, title, or path suffix.")
    p_df.add_argument("doc_b", help="Second document ID, title, or path suffix.")
    p_df.add_argument("--db", default=None)
    p_df.add_argument("--config", default=None)
    p_df.add_argument("--json", action="store_true")
    p_df.set_defaults(func=_cmd_diff)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except IndexCompatibilityError as exc:
        print(f"Index compatibility error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
