"""Pure stdlib JSON-RPC 2.0 stdio MCP server exposing deeperrag's read-only tools with audit logging."""

from __future__ import annotations

import json
import sys
import time
from typing import Any, TextIO

from deeperrag import __version__
from deeperrag.config import ALL_MODES, AppConfig
from deeperrag.diffing import diff_documents
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.models import ScopeFilter
from deeperrag.store import IndexStore

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "list_documents",
        "description": "List all indexed documents with revision, page count, and extraction status warnings.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "find_documents",
        "description": "Rank indexed documents by document cards (title, filename, cover, headings, rare names, years).",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "outline",
        "description": "Return the hierarchical section and table outline for a document with node IDs and locators.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search",
        "description": "Search indexed spans using dense, hybrid, or adaptive retrieval with optional document scoping.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "doc_ids": {"type": "array", "items": {"type": "string"}},
                "k": {"type": "integer", "minimum": 1, "maximum": 30, "default": 8},
                "mode": {"type": "string", "enum": ["dense", "hybrid"], "default": "hybrid"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "follow_references",
        "description": "Follow outgoing cross-references and incoming amendments/overrides for a node ID.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "direction": {"type": "string", "enum": ["both", "out", "in"], "default": "both"},
            },
            "required": ["node_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "lookup_definitions",
        "description": "Look up extracted defined terms and acronyms in the document definitions registry.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "terms": {"type": "array", "items": {"type": "string"}},
                "doc_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["terms"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_table",
        "description": "Return a reconstructed full Markdown table with caption, units, rows, footnotes, and bounding box.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {"table_id": {"type": "string"}},
            "required": ["table_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cite",
        "description": "Return verbatim text, document metadata, physical locator, and PDF bounding box for a span ID.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {"span_id": {"type": "string"}},
            "required": ["span_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "context_pack",
        "description": "Compile a cited, deduplicated, token-budgeted context pack for a task using adaptive tree/graph traversal with zero answer-LLM calls.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "budget_tokens": {"type": "integer", "minimum": 100, "maximum": 12000, "default": 3000},
                "mode": {"type": "string", "enum": list(ALL_MODES), "default": "adaptive"},
                "doc_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    },
    {
        "name": "plan_read",
        "description": "Plan lossless section-aligned chunks covering 100% of a document for whole-document synthesis.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string"},
                "max_tokens_per_chunk": {"type": "integer", "minimum": 200, "maximum": 12000, "default": 3500},
            },
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_chunk",
        "description": "Read one planned lossless whole-document chunk with verbatim spans, locators, and bboxes.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string"},
                "chunk_index": {"type": "integer", "minimum": 0},
                "max_tokens_per_chunk": {"type": "integer", "minimum": 200, "maximum": 12000, "default": 3500},
            },
            "required": ["doc_id", "chunk_index"],
            "additionalProperties": False,
        },
    },
    {
        "name": "diff_documents",
        "description": "Run a deterministic clause-level and table-row version diff between two indexed documents.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_a": {"type": "string"},
                "doc_b": {"type": "string"},
            },
            "required": ["doc_a", "doc_b"],
            "additionalProperties": False,
        },
    },
]


class DeeperRAGMCPServer:
    """Read-only JSON-RPC 2.0 MCP server with append-only audit logging."""

    def __init__(
        self,
        engine: AdaptiveRAGEngine,
        client_name: str = "mcp-client",
    ) -> None:
        self.engine = engine
        self.store: IndexStore = engine.store
        self.client_name = client_name

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        returned_ids: list[str] = []

        if name == "list_documents":
            docs = self.store.list_documents()
            returned_ids = [d.doc_id for d in docs]
            payload: Any = [
                {
                    "doc_id": d.doc_id,
                    "title": d.title,
                    "file_type": d.file_type,
                    "revision": d.revision,
                    "doc_version": d.doc_version,
                    "effective_date": d.effective_date,
                    "page_count": d.page_count,
                    "extraction_warnings": d.extraction_warnings,
                }
                for d in docs
            ]
        elif name == "find_documents":
            query = str(args.get("query") or "")
            k = int(args.get("k") or 5)
            hits = self.store.find_documents(query, scope=None, k=k)
            returned_ids = [h.doc_id for h in hits]
            payload = [
                {
                    "doc_id": h.doc_id,
                    "title": h.title,
                    "score": h.score,
                    "matched_names": h.matched_names,
                    "matched_years": h.matched_years,
                }
                for h in hits
            ]
        elif name == "outline":
            doc_id = str(args.get("doc_id") or "")
            outline = self.store.get_outline(doc_id)
            returned_ids = [o["node_id"] for o in outline]
            payload = {"doc_id": doc_id, "nodes": outline}
        elif name == "search":
            query = str(args.get("query") or "")
            doc_ids = args.get("doc_ids")
            k = int(args.get("k") or 8)
            mode = str(args.get("mode") or "hybrid")
            scope = ScopeFilter(doc_ids=doc_ids) if doc_ids else None
            q_vec = self.engine.embedder.embed_query(query)
            from deeperrag.retrieval import retrieve_initial_leaves

            cands = retrieve_initial_leaves(
                question=query,
                query_vec=q_vec,
                mode=mode,  # type: ignore[arg-type]
                store=self.store,
                scope=scope,
                config=self.engine.config,
                reranker=self.engine.reranker,
            )
            top = cands[:k]
            returned_ids = [sp.span_id for sp in top]
            payload = [
                {
                    "span_id": sp.span_id,
                    "node_id": sp.node_id,
                    "doc_id": sp.doc_id,
                    "doc_title": sp.doc_title,
                    "heading_path": sp.heading_path,
                    "locator": sp.locator,
                    "bbox": sp.bbox,
                    "table_id": sp.table_id,
                    "score": round(sp.rrf_score, 5),
                    "text": sp.original_text,
                }
                for sp in top
            ]
        elif name == "follow_references":
            node_id = str(args.get("node_id") or "")
            direction = str(args.get("direction") or "both")
            resolved, unresolved = self.store.get_links_for_node(node_id, direction=direction)
            returned_ids = [tgt.node_id for _, tgt in resolved if tgt is not None]
            payload = {
                "node_id": node_id,
                "resolved": [
                    {
                        "link_type": lnk.link_type,
                        "source_node_id": lnk.source_node_id,
                        "target_node_id": tgt.node_id if tgt else None,
                        "target_title": tgt.title if tgt else None,
                        "target_locator": tgt.locator if tgt else None,
                        "raw_target": lnk.raw_target,
                        "context_clause": lnk.context_clause,
                    }
                    for lnk, tgt in resolved
                ],
                "unresolved": [
                    {
                        "link_type": lnk.link_type,
                        "raw_target": lnk.raw_target,
                        "context_clause": lnk.context_clause,
                    }
                    for lnk in unresolved
                ],
            }
        elif name == "lookup_definitions":
            terms = [str(t) for t in (args.get("terms") or [])]
            doc_ids = args.get("doc_ids")
            scope = ScopeFilter(doc_ids=doc_ids) if doc_ids else None
            defs = self.store.lookup_definitions(terms, scope=scope)
            returned_ids = [d.span_id for d, _ in defs]
            payload = [
                {
                    "term": d.term,
                    "doc_id": d.doc_id,
                    "node_id": d.node_id,
                    "span_id": d.span_id,
                    "locator": meta.locator,
                    "definition_text": d.definition_text,
                }
                for d, meta in defs
            ]
        elif name == "get_table":
            table_id = str(args.get("table_id") or "")
            tbl = self.store.get_full_table(table_id)
            if tbl is None:
                return {"isError": True, "content": [{"type": "text", "text": f"Table not found: {table_id}"}]}
            returned_ids = list(tbl["span_ids"])
            payload = tbl
        elif name == "cite":
            span_id = str(args.get("span_id") or "")
            spans = self.store.read_spans([span_id], scope=None, token_limit=100_000)
            if not spans:
                return {"isError": True, "content": [{"type": "text", "text": f"Span not found: {span_id}"}]}
            sp = spans[0]
            returned_ids = [sp.span_id]
            payload = {
                "span_id": sp.span_id,
                "node_id": sp.node_id,
                "doc_id": sp.doc_id,
                "doc_title": sp.doc_title,
                "revision": sp.revision,
                "locator": sp.locator,
                "bbox": sp.bbox,
                "original_text": sp.original_text,
            }
        elif name == "context_pack":
            task = str(args.get("task") or "")
            budget_tokens = int(args.get("budget_tokens") or 3000)
            mode = str(args.get("mode") or "adaptive")
            doc_ids = args.get("doc_ids")
            scope = ScopeFilter(doc_ids=doc_ids) if doc_ids else None
            pack = self.engine.compile_context(
                task=task,
                budget_tokens=budget_tokens,
                mode=mode,  # type: ignore[arg-type]
                scope=scope,
                trace=False,
                client=self.client_name,
            )
            returned_ids = [it.span_id for it in pack.items]
            payload = pack.model_dump(mode="json")
        elif name == "plan_read":
            doc_id = str(args.get("doc_id") or "")
            max_tok = int(args.get("max_tokens_per_chunk") or 3500)
            plan = self.store.plan_document_read(doc_id, max_tokens_per_chunk=max_tok)
            returned_ids = [f"{doc_id}#chunk{c['chunk_index']}" for c in plan]
            payload = {"doc_id": doc_id, "total_chunks": len(plan), "chunks": plan}
        elif name == "read_chunk":
            doc_id = str(args.get("doc_id") or "")
            chunk_idx = int(args.get("chunk_index", 0))
            max_tok = int(args.get("max_tokens_per_chunk") or 3500)
            chunk = self.store.read_document_chunk(doc_id, chunk_idx, max_tokens_per_chunk=max_tok)
            if chunk is None:
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Chunk {chunk_idx} not found for {doc_id}"}],
                }
            returned_ids = list(chunk["span_ids"])
            payload = chunk
        elif name == "diff_documents":
            doc_a = str(args.get("doc_a") or "")
            doc_b = str(args.get("doc_b") or "")
            try:
                payload = diff_documents(self.store, doc_a, doc_b)
            except KeyError as exc:
                return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
            returned_ids = [payload["doc_a"]["doc_id"], payload["doc_b"]["doc_id"]]
        else:
            return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: {name}"}]}

        latency_ms = (time.monotonic() - t0) * 1000.0
        # Avoid double-logging context_pack since compile_context already logs
        if name != "context_pack":
            self.store.log_audit(self.client_name, f"mcp:{name}", args, returned_ids, latency_ms)

        return {
            "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
            "isError": False,
        }

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            client_info = params.get("clientInfo") or {}
            if isinstance(client_info, dict) and client_info.get("name"):
                self.client_name = str(client_info["name"])
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "deeperrag", "version": __version__},
                },
            }
        if method == "notifications/initialized":
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}
        if method == "tools/call":
            name = str(params.get("name") or "")
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Tool arguments must be a JSON object."},
                }
            result = self._call_tool(name, args)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for line in inp:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except Exception:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                out.write(json.dumps(err) + "\n")
                out.flush()
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp) + "\n")
                out.flush()


def serve_mcp_stdio(store: IndexStore, config: AppConfig) -> None:
    engine = AdaptiveRAGEngine(store=store, config=config)
    server = DeeperRAGMCPServer(engine=engine)
    server.serve_stdio()
