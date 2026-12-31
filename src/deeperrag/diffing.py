"""Deterministic clause-level and table-row semantic version diff between two indexed documents."""

from __future__ import annotations

import difflib
import re
from typing import Any

from deeperrag.store import IndexStore

_VAL_UNIT_RE = re.compile(
    r"(?:[$€£]\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:million|billion|thousand|m|b|k))?|"
    r"\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|days?|hours?|minutes?|years?|months?|weeks?|requests\s+per\s+minute|transactions\s+per\s+second|percent))",
    re.IGNORECASE,
)


def _norm_clause_key(
    doc_title: str,
    heading_path: str,
    is_table: bool,
    table_meta: dict[str, Any],
) -> str:
    """Produces a comparable structural key across document versions (stripping repeated doc-title root)."""
    parts = [p.strip() for p in heading_path.split(" > ") if p.strip()]
    title_low = doc_title.strip().lower()
    while len(parts) > 1 and parts[0].lower() == title_low:
        parts = parts[1:]
    if is_table and table_meta.get("rows") and len(table_meta["rows"]) == 1:
        row_label = str(table_meta["rows"][0][0]).strip()
        if row_label:
            return f"table_row::{row_label.lower()}"
    return " > ".join(parts).lower()


def _extract_values(text: str) -> list[str]:
    return [" ".join(m.group(0).split()) for m in _VAL_UNIT_RE.finditer(text)]


def diff_documents(
    store: IndexStore,
    doc_a_ref: str,
    doc_b_ref: str,
) -> dict[str, Any]:
    """Compares two indexed documents by aligned clauses and table rows, extracting numeric deltas."""
    docs = store.list_documents()

    def _resolve(ref: str):
        for d in docs:
            if d.doc_id == ref or d.source_path == ref or d.source_path.endswith(ref) or d.title == ref:
                return d
        return None

    doc_a = _resolve(doc_a_ref)
    doc_b = _resolve(doc_b_ref)
    if doc_a is None:
        raise KeyError(f"Document not found: {doc_a_ref}")
    if doc_b is None:
        raise KeyError(f"Document not found: {doc_b_ref}")

    rows_a = store._conn.execute(
        "SELECT span_id FROM spans WHERE doc_id = ? ORDER BY rowid", (doc_a.doc_id,)
    ).fetchall()
    rows_b = store._conn.execute(
        "SELECT span_id FROM spans WHERE doc_id = ? ORDER BY rowid", (doc_b.doc_id,)
    ).fetchall()
    spans_a = store.read_spans([r["span_id"] for r in rows_a], scope=None, token_limit=10_000_000)
    spans_b = store.read_spans([r["span_id"] for r in rows_b], scope=None, token_limit=10_000_000)

    map_a: dict[str, list[Any]] = {}
    for sp in spans_a:
        k = _norm_clause_key(doc_a.title, sp.heading_path, sp.is_table, sp.table_meta)
        map_a.setdefault(k, []).append(sp)
    map_b: dict[str, list[Any]] = {}
    for sp in spans_b:
        k = _norm_clause_key(doc_b.title, sp.heading_path, sp.is_table, sp.table_meta)
        map_b.setdefault(k, []).append(sp)

    all_keys = list(dict.fromkeys(list(map_a.keys()) + list(map_b.keys())))
    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    unchanged_count = 0

    for key in all_keys:
        list_a = map_a.get(key, [])
        list_b = map_b.get(key, [])
        if not list_a and list_b:
            for sp in list_b:
                added.append(
                    {
                        "clause_key": key,
                        "heading_path": sp.heading_path,
                        "span_id": sp.span_id,
                        "locator": sp.locator,
                        "text": sp.original_text,
                    }
                )
            continue
        if list_a and not list_b:
            for sp in list_a:
                removed.append(
                    {
                        "clause_key": key,
                        "heading_path": sp.heading_path,
                        "span_id": sp.span_id,
                        "locator": sp.locator,
                        "text": sp.original_text,
                    }
                )
            continue

        # Pair corresponding spans within the same clause key
        max_len = max(len(list_a), len(list_b))
        for idx in range(max_len):
            sp_a = list_a[idx] if idx < len(list_a) else None
            sp_b = list_b[idx] if idx < len(list_b) else None
            if sp_a is None and sp_b is not None:
                added.append(
                    {
                        "clause_key": key,
                        "heading_path": sp_b.heading_path,
                        "span_id": sp_b.span_id,
                        "locator": sp_b.locator,
                        "text": sp_b.original_text,
                    }
                )
                continue
            if sp_b is None and sp_a is not None:
                removed.append(
                    {
                        "clause_key": key,
                        "heading_path": sp_a.heading_path,
                        "span_id": sp_a.span_id,
                        "locator": sp_a.locator,
                        "text": sp_a.original_text,
                    }
                )
                continue
            assert sp_a is not None and sp_b is not None
            norm_a = " ".join(sp_a.original_text.split())
            norm_b = " ".join(sp_b.original_text.split())
            if norm_a == norm_b:
                unchanged_count += 1
                continue

            vals_a = _extract_values(norm_a)
            vals_b = _extract_values(norm_b)
            sim = round(difflib.SequenceMatcher(None, norm_a.lower(), norm_b.lower()).ratio(), 3)
            modified.append(
                {
                    "clause_key": key,
                    "similarity": sim,
                    "before": {
                        "span_id": sp_a.span_id,
                        "locator": sp_a.locator,
                        "values": vals_a,
                        "text": sp_a.original_text,
                    },
                    "after": {
                        "span_id": sp_b.span_id,
                        "locator": sp_b.locator,
                        "values": vals_b,
                        "text": sp_b.original_text,
                    },
                    "value_changes": {
                        "removed_values": [v for v in vals_a if v not in vals_b],
                        "added_values": [v for v in vals_b if v not in vals_a],
                    },
                }
            )

    return {
        "doc_a": {
            "doc_id": doc_a.doc_id,
            "title": doc_a.title,
            "version": doc_a.doc_version,
            "effective_date": doc_a.effective_date,
        },
        "doc_b": {
            "doc_id": doc_b.doc_id,
            "title": doc_b.title,
            "version": doc_b.doc_version,
            "effective_date": doc_b.effective_date,
        },
        "summary": {
            "added": len(added),
            "removed": len(removed),
            "modified": len(modified),
            "unchanged": unchanged_count,
        },
        "added": added,
        "removed": removed,
        "modified": modified,
    }
