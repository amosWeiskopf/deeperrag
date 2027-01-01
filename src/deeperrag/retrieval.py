"""Pre-filtered dense/hybrid retrieval, RRF fusion, optional reranking, and slot-first VOI packing."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from deeperrag.budget import BudgetLedger
from deeperrag.cards import select_document_route
from deeperrag.config import AppConfig, QueryMode
from deeperrag.query_enhance import (
    apply_page_boost_and_diversity,
    compute_heading_prior_multiplier,
    compute_statement_table_boost,
    expand_query_with_glossary,
    infer_heading_intents,
    infer_statement_targets,
    is_comparative_or_breakdown_query,
    score_statement_group,
    score_statement_span,
)
from deeperrag.models import (
    EvidenceCheckResult,
    EvidenceSpan,
    PathTaken,
    QueryRequirements,
    ScopeFilter,
)
from deeperrag.providers.base import Reranker
from deeperrag.store import IndexStore
from deeperrag.tokens import TokenCounter


def reciprocal_rank_fusion(
    dense_hits: Sequence[tuple[str, float]],
    bm25_hits: Sequence[tuple[str, float]],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> dict[str, tuple[float, float, float]]:
    """Returns a mapping from node_id to (rrf_score, dense_score, bm25_score)."""
    scores: dict[str, list[float]] = {}
    for rank, (nid, d_score) in enumerate(dense_hits, start=1):
        entry = scores.setdefault(nid, [0.0, 0.0, 0.0])
        entry[0] += dense_weight / (rrf_k + rank)
        entry[1] = d_score
    for rank, (nid, b_score) in enumerate(bm25_hits, start=1):
        entry = scores.setdefault(nid, [0.0, 0.0, 0.0])
        entry[0] += bm25_weight / (rrf_k + rank)
        entry[2] = b_score
    return {nid: (vals[0], vals[1], vals[2]) for nid, vals in scores.items()}


def retrieve_initial_leaves(
    question: str,
    query_vec: np.ndarray,
    mode: QueryMode,
    store: IndexStore,
    scope: ScopeFilter | None,
    config: AppConfig,
    reranker: Reranker | None = None,
    ledger: BudgetLedger | None = None,
    return_routing_meta: bool = False,
) -> list[EvidenceSpan] | tuple[list[EvidenceSpan], list[str], str]:
    """Runs pre-filtered leaf retrieval with optional document-card routing for hybrid/adaptive modes."""
    r = config.retrieval
    cand_k = r.candidates_per_channel

    routed_doc_ids: list[str] = []
    route_decision = "off"
    glossary_expansions: list[str] = []
    card_score_map: dict[str, float] = {}
    effective_scope = scope

    # Domain glossary query expansion for BM25 lexical channel (non-dense modes)
    bm25_query = question
    if mode != "dense" and r.glossary_expansion_enabled:
        bm25_query, glossary_expansions = expand_query_with_glossary(question, r.glossary)
    heading_intents = infer_heading_intents(question) if mode != "dense" else []
    statement_targets = infer_statement_targets(question) if mode != "dense" else []

    # Name/year-aware Document Card routing for multi-document corpora (skip on pure dense baseline)
    if mode != "dense" and r.route_mode != "off" and r.route_docs > 0:
        allowed_docs = store.resolve_allowed_doc_ids(scope)
        total_in_scope = len(allowed_docs) if allowed_docs is not None else len(store.list_documents())
        if total_in_scope > r.route_docs:
            card_hits = store.find_documents(question, scope, k=max(r.route_docs * 2, 6))
            if card_hits:
                routed_doc_ids, route_decision = select_document_route(
                    card_hits,
                    route_mode=r.route_mode,
                    route_docs=r.route_docs,
                    route_sure=r.route_sure,
                )
                top1_card_score = card_hits[0].score
                if top1_card_score > 1e-9:
                    card_score_map = {
                        c.doc_id: (c.score / top1_card_score)
                        for c in card_hits[: r.route_docs]
                    }
                if route_decision == "pinned" and routed_doc_ids:
                    effective_scope = ScopeFilter(
                        doc_ids=routed_doc_ids,
                        path_prefix=scope.path_prefix if scope else None,
                        tags=scope.tags if scope else None,
                        revisions=scope.revisions if scope else None,
                    )

    dense_hits = store.search_dense_nodes(query_vec, effective_scope, {"leaf"}, top_k=cand_k)

    if mode == "dense":
        ranked_nodes = [(nid, d_score, d_score, 0.0) for nid, d_score in dense_hits]
        channel = "dense"
    else:
        bm25_hits = store.search_bm25_nodes(bm25_query, effective_scope, {"leaf"}, top_k=cand_k)
        # Fallback to full user scope if a pinned document produced zero hits
        if route_decision == "pinned" and not dense_hits and not bm25_hits:
            route_decision = "fallback_unpinned"
            effective_scope = scope
            dense_hits = store.search_dense_nodes(query_vec, scope, {"leaf"}, top_k=cand_k)
            bm25_hits = store.search_bm25_nodes(bm25_query, scope, {"leaf"}, top_k=cand_k)
        fused = reciprocal_rank_fusion(
            dense_hits,
            bm25_hits,
            rrf_k=r.rrf_k,
            dense_weight=r.dense_weight,
            bm25_weight=r.bm25_weight,
        )
        ranked_nodes = [
            (nid, vals[0], vals[1], vals[2]) for nid, vals in fused.items()
        ]
        ranked_nodes.sort(key=lambda item: (-item[1], -item[2], item[0]))
        channel = "hybrid"

    node_ids = [item[0] for item in ranked_nodes[: max(cand_k, r.matched_top_k)]]
    spans_by_node = store.get_evidence_spans_for_nodes(node_ids, effective_scope)

    candidates: list[EvidenceSpan] = []
    seen_span_ids: set[str] = set()
    for nid, rrf_s, d_s, b_s in ranked_nodes:
        for sp in spans_by_node.get(nid, []):
            if sp.span_id in seen_span_ids:
                continue
            seen_span_ids.add(sp.span_id)
            boosted_rrf = rrf_s
            if route_decision == "boost" and sp.doc_id in card_score_map:
                boosted_rrf = boosted_rrf * (1.0 + r.route_boost_weight * card_score_map[sp.doc_id])
            if mode != "dense" and heading_intents and r.heading_intent_boost > 0.0:
                boosted_rrf = boosted_rrf * compute_heading_prior_multiplier(
                    sp.heading_path, heading_intents, boost_weight=r.heading_intent_boost
                )
            if mode != "dense" and statement_targets:
                boosted_rrf = boosted_rrf * compute_statement_table_boost(
                    sp, statement_targets, boost_weight=0.45
                )
            candidates.append(
                sp.model_copy(
                    update={
                        "dense_score": d_s,
                        "bm25_score": b_s,
                        "rrf_score": boosted_rrf,
                        "source_channel": channel,
                    }
                )
            )
    if mode != "dense":
        candidates.sort(key=lambda sp: (-sp.rrf_score, -sp.dense_score, sp.span_id))
        # Apply multi-hit page concentration boost and automatic per-page diversity cap on long multi-page PDFs
        distinct_pages = {(sp.doc_id, sp.start_page) for sp in candidates[:24] if sp.start_page is not None}
        eff_page_cap = r.per_page_cap if r.per_page_cap > 0 else (2 if len(distinct_pages) >= 6 else 0)
        candidates = apply_page_boost_and_diversity(
            candidates,
            page_boost_weight=r.page_boost_weight,
            per_page_cap=eff_page_cap,
        )

    # Apply optional reranker consistently across comparable modes
    if reranker is not None and candidates:
        top_n = min(len(candidates), config.reranker.top_n)
        head = candidates[:top_n]
        tail = candidates[top_n:]
        t0 = time.monotonic()
        rerank_scores = reranker.score(
            question, [f"{sp.heading_path}\n{sp.original_text}" for sp in head]
        )
        latency_ms = (time.monotonic() - t0) * 1000.0
        if ledger is not None:
            ledger.record_reranker(reranker.model_name, len(head), latency_ms)
        rescored = [
            sp.model_copy(update={"rerank_score": float(sc)})
            for sp, sc in zip(head, rerank_scores)
        ]
        rescored.sort(key=lambda sp: (-(sp.rerank_score or 0.0), -sp.rrf_score, sp.span_id))
        candidates = rescored + tail

    if return_routing_meta:
        return candidates, routed_doc_ids, route_decision
    return candidates


_HIGH_PRIORITY_TRAV_CHANNELS = {
    "traversal:unresolved_cross_reference",
    "traversal:incoming_amendment_unretrieved",
    "traversal:bridging_clue_unretrieved",
    "traversal:statement_lookup",
    "traversal:next_page_table_continuation",
    "traversal:outline_descent",
    "traversal:attr_lookup",
    "traversal:definition",
    "traversal:table_sibling",
    "traversal:operand_lookup",
    "traversal:clue_chain",
    "traversal:planner",
}


def _candidate_priority_key(sp: EvidenceSpan) -> tuple[float, float, float, str]:
    # Targeted graph/definition/amendment hits outrank generic background chunks,
    # while exploratory deep-mode summary/neighbor fills stay behind strong initial hits.
    trav_bonus = 1.0 if sp.source_channel in _HIGH_PRIORITY_TRAV_CHANNELS else 0.0
    rerank = sp.rerank_score if sp.rerank_score is not None else -1e9
    return (
        -trav_bonus,
        -rerank if sp.rerank_score is not None else 0.0,
        -sp.rrf_score,
        sp.span_id,
    )


def pack_original_spans(
    candidates: Sequence[EvidenceSpan],
    requirements: QueryRequirements,
    check_result: EvidenceCheckResult,
    mode: QueryMode,
    path_taken: PathTaken,
    config: AppConfig,
    token_counter: TokenCounter,
    max_tokens_override: int | None = None,
    disable_elastic: bool = False,
    store: IndexStore | None = None,
    scope: ScopeFilter | None = None,
) -> list[EvidenceSpan]:
    """Slot-first value-of-information context packing with conflict preservation and reading order."""
    if not candidates:
        return []

    r = config.retrieval
    b = config.budget
    if mode == "hybrid_matched":
        max_tokens = b.expanded_context_tokens
        max_spans = r.matched_top_k
    elif path_taken == "escalated" or mode == "deep":
        max_tokens = b.expanded_context_tokens
        max_spans = max(r.matched_top_k, r.fast_top_k + 20, 28)
    else:
        max_tokens = b.fast_context_tokens
        max_spans = r.fast_top_k

    if max_tokens_override is not None:
        max_tokens = min(max_tokens, max_tokens_override)

    # Deduplicate by span_id preserving highest-priority copy
    by_id: dict[str, EvidenceSpan] = {}
    for sp in candidates:
        prev = by_id.get(sp.span_id)
        if prev is None or _candidate_priority_key(sp) < _candidate_priority_key(prev):
            by_id[sp.span_id] = sp

    selected: list[EvidenceSpan] = []
    selected_ids: set[str] = set()
    used_tokens = 0

    def try_add(sp: EvidenceSpan) -> bool:
        nonlocal used_tokens
        if sp.span_id in selected_ids or len(selected) >= max_spans:
            return False
        # Skip exact duplicate verbatim body text already packed
        norm_body = " ".join(sp.original_text.split())
        if any(" ".join(prev.original_text.split()) == norm_body for prev in selected):
            return False
        sp_tok = sp.token_count if sp.token_count > 0 else token_counter.count(sp.original_text)
        if used_tokens + sp_tok > max_tokens:
            if selected:
                return False
            # Never emit empty context if single span exceeds limit: clip cleanly only as last resort
            clipped = token_counter.truncate(sp.original_text, max_tokens)
            sp = sp.model_copy(update={"original_text": clipped, "token_count": token_counter.count(clipped)})
            sp_tok = sp.token_count
        selected.append(sp)
        selected_ids.add(sp.span_id)
        used_tokens += sp_tok
        return True

    # Pass 1: Reserve top bound span per distinct requirement slot
    # On calculation queries, prefer structured table spans carrying numeric periods over narrative prose.
    def _slot_key(sp: EvidenceSpan) -> tuple[int, float, float, float, str]:
        tbl_pref = 0 if (requirements.calc_op is not None and sp.is_table) else 1
        base = _candidate_priority_key(sp)
        return (tbl_pref, base[0], base[1], base[2], base[3])

    for slot in requirements.slots:
        matched_ids = check_result.slot_bindings.get(slot.slot_id, [])
        slot_cands = [by_id[sid] for sid in matched_ids if sid in by_id]
        slot_cands.sort(key=_slot_key)
        for sp in slot_cands[:1]:
            try_add(sp)

    # On two-period calculation queries, guarantee the top table span carrying both periods survives packing
    if requirements.calc_op is not None and len(requirements.periods) >= 2:
        p_pair = [p.lower() for p in requirements.periods[:2]]
        table_cands = [
            sp
            for sp in by_id.values()
            if sp.is_table
            and sp.table_meta
            and all(
                any(p in str(h).lower() for h in sp.table_meta.get("headers", []))
                for p in p_pair
            )
        ]
        table_cands.sort(key=_candidate_priority_key)
        for sp in table_cands[:2]:
            try_add(sp)

    # Pass 1b: Preserve linked definitions, cross-ref targets, and incoming amendments already in pool
    # (Only on adaptive/deep modes so flat dense/hybrid stay clean and fast on large 15k+ node corpora)
    if store is not None and selected and mode in ("adaptive", "adaptive_no_planner", "deep"):
        cands_by_node: dict[str, list[EvidenceSpan]] = {}
        for sp in by_id.values():
            cands_by_node.setdefault(sp.node_id, []).append(sp)
        sel_doc_ids = sorted({sp.doc_id for sp in selected})
        all_defs = store.list_definitions_for_docs(sel_doc_ids, scope)
        # Skip noisy accounting/10-K glossaries (> 25 auto-extracted terms per doc) in passive packing
        defs_by_doc: dict[str, list[Any]] = {}
        for d in all_defs:
            defs_by_doc.setdefault(d.doc_id, []).append(d)
        for sp in list(selected):
            sp_low = sp.original_text.lower()
            doc_defs = defs_by_doc.get(sp.doc_id, [])
            if len(doc_defs) <= 25:
                for defn in doc_defs:
                    if defn.normalized_term in sp_low:
                        for dsp in cands_by_node.get(defn.node_id, []):
                            try_add(dsp)
            resolved_pairs, _ = store.get_links_for_node(sp.node_id, scope, direction="both")
            for lnk, target_meta in resolved_pairs:
                if target_meta is None:
                    continue
                if lnk.link_type in ("overrides_or_amends", "cross_ref"):
                    matched_tsps = list(cands_by_node.get(target_meta.node_id, []))
                    if not matched_tsps and target_meta.node_type != "leaf":
                        for lm in store.get_descendant_leaves(target_meta.node_id, scope, limit=4):
                            matched_tsps.extend(cands_by_node.get(lm.node_id, []))
                    for tsp in matched_tsps:
                        try_add(tsp)

    # Pass 2: Guarantee all conflicting sides survive packing
    for cid in check_result.conflict_span_ids:
        if cid in by_id:
            try_add(by_id[cid])

    # Pass 3: Balance high-precision surgical traversal spans with top initial hybrid hits
    # so broad operand/planner traversal enriches rather than evicts strong hybrid hits.
    ordered_all = sorted(by_id.values(), key=_candidate_priority_key)
    surgical_channels = {
        "traversal:unresolved_cross_reference",
        "traversal:incoming_amendment_unretrieved",
        "traversal:bridging_clue_unretrieved",
        "traversal:clue_chain",
        "traversal:statement_lookup",
        "traversal:next_page_table_continuation",
        "traversal:definition",
    }

    # On adaptive/deep financial-statement queries, complete every matched primary statement table
    # BEFORE prose fills max_spans, scoring whole tables across sibling blocks (up to 8 blocks)
    # so balance sheets, income statements, and cash-flow statements are never truncated mid-table.
    completed_tables: set[str] = set()
    if store is not None and mode in ("adaptive", "adaptive_no_planner", "deep"):
        q_stmt_targets = infer_statement_targets(requirements.question)
        if q_stmt_targets:
            cand_table_groups: dict[str, list[EvidenceSpan]] = {}
            cover_cands: list[EvidenceSpan] = []
            for sp in by_id.values():
                if sp.is_table and sp.table_id:
                    cand_table_groups.setdefault(sp.table_id, []).append(sp)
                elif sp.start_page == 1 and "cover_securities" in q_stmt_targets:
                    cover_cands.append(sp)
            for st_key in q_stmt_targets[:3]:
                if st_key == "cover_securities":
                    cover_scored = [
                        (score_statement_span(sp, "cover_securities"), sp)
                        for sp in cover_cands
                    ]
                    cover_scored.sort(key=lambda item: (-item[0], item[1].order_index))
                    for sc, sp in cover_scored[:2]:
                        if sc >= 2.0:
                            try_add(sp)
                    continue
                best_tid: str | None = None
                best_sc = 0.0
                for tid, grp in cand_table_groups.items():
                    if tid in completed_tables:
                        continue
                    sc = score_statement_group(grp, st_key)
                    if sc > best_sc:
                        best_sc = sc
                        best_tid = tid
                if best_tid is not None and best_sc >= 3.5:
                    completed_tables.add(best_tid)
                    for sib in store.get_table_sibling_spans(best_tid, scope)[:8]:
                        try_add(sib)

    for sp in ordered_all:
        if sp.source_channel in surgical_channels:
            try_add(sp)

    # Preserve up to 6 outline-descent and 4 attr-lookup spans so deep footnote hits stay alongside top hits
    outline_added = 0
    attr_added = 0
    for sp in ordered_all:
        if sp.source_channel == "traversal:outline_descent":
            if outline_added < 6 and try_add(sp):
                outline_added += 1
        elif sp.source_channel == "traversal:attr_lookup":
            if attr_added < 4 and try_add(sp):
                attr_added += 1

    # Preserve top-8 initial retrieval spans before secondary traversal fills
    initial_ranked = [
        sp for sp in by_id.values() if not sp.source_channel.startswith("traversal")
    ]
    initial_ranked.sort(key=lambda s: (-(s.rerank_score or 0.0), -s.rrf_score, s.span_id))

    # Elastic fast-path packing: on clean direct adaptive fast-path hits on short documents,
    # avoid padding with distractors; keep full envelope on multi-page filings (>= 8 pages).
    required_slots = [s for s in requirements.slots if s.required]
    all_required_bound = bool(required_slots) and all(
        bool(check_result.slot_bindings.get(s.slot_id)) for s in required_slots
    )
    is_long_filing = any((sp.start_page or 0) >= 8 for sp in initial_ranked[:8])
    use_elastic = (
        not disable_elastic
        and not is_long_filing
        and mode in ("adaptive", "adaptive_no_planner")
        and path_taken == "fast"
        and r.elastic_fast_pack
        and not check_result.gaps
        and all_required_bound
        and not requirements.is_open_ended
    )

    if use_elastic:
        target_elastic_count = max(
            r.elastic_min_spans, len(selected) + r.elastic_corroboration_spans
        )
        for sp in ordered_all:
            if len(selected) >= min(max_spans, target_elastic_count):
                break
            try_add(sp)
    else:
        for sp in initial_ranked[:8]:
            try_add(sp)
        # On comparative / superlative / breakdown questions, complete top packed tables across all
        # sibling row blocks (bounded per table) so multi-region / multi-segment tables stay whole.
        if (
            store is not None
            and mode in ("adaptive", "adaptive_no_planner", "deep")
            and is_comparative_or_breakdown_query(requirements.question)
        ):
            comp_tables_completed = 0
            for sp in list(selected[:10]):
                if (
                    sp.is_table
                    and sp.table_id
                    and sp.table_id not in completed_tables
                    and comp_tables_completed < 2
                ):
                    completed_tables.add(sp.table_id)
                    comp_tables_completed += 1
                    added_tbl_tok = 0
                    for sib in store.get_table_sibling_spans(sp.table_id, scope)[:8]:
                        if sib.span_id in selected_ids:
                            continue
                        sib_tok = (
                            sib.token_count
                            if sib.token_count > 0
                            else token_counter.count(sib.original_text)
                        )
                        if added_tbl_tok + sib_tok > 1200:
                            break
                        if try_add(sib):
                            added_tbl_tok += sib_tok
        # Bind generic-header tables ("Col 1" / "Col 2") to their immediate preceding same-page lead-in
        # span, and bind matched table lead-in spans to their immediately following same-page table so
        # column names (e.g. Organic sales | Acquisitions | Divestitures) are never separated from data rows.
        if store is not None and mode in ("adaptive", "adaptive_no_planner", "deep"):
            bound_neighbor_tables = 0
            for sp in list(selected[:14]):
                if sp.start_page is None:
                    continue
                if sp.is_table and sp.table_meta:
                    hdrs = [str(h) for h in sp.table_meta.get("headers", [])]
                    has_generic_hdr = any(h.startswith("Col ") for h in hdrs)
                    if has_generic_hdr:
                        for nb in store.get_neighbors(sp.node_id, scope, radius=1):
                            if nb.order_index == sp.order_index - 1:
                                for nb_sp in store.get_evidence_spans_for_nodes([nb.node_id], scope).get(nb.node_id, []):
                                    if (
                                        not nb_sp.is_table
                                        and nb_sp.start_page == sp.start_page
                                        and nb_sp.token_count <= 450
                                    ):
                                        try_add(nb_sp)
                elif not sp.is_table and bound_neighbor_tables < 2:
                    sp_low = sp.original_text.lower()
                    if any(
                        k in sp_low
                        for k in (
                            "worldwide sales change",
                            "organic sales",
                            "reconciliation of non-gaap",
                            "reconciliation of adjusted",
                            "following table",
                            "as follows:",
                        )
                    ):
                        for nb in store.get_neighbors(sp.node_id, scope, radius=1):
                            if nb.order_index == sp.order_index + 1:
                                for nb_sp in store.get_evidence_spans_for_nodes([nb.node_id], scope).get(nb.node_id, []):
                                    if nb_sp.is_table and nb_sp.start_page == sp.start_page and nb_sp.table_id:
                                        bound_neighbor_tables += 1
                                        for sib in store.get_table_sibling_spans(nb_sp.table_id, scope)[:6]:
                                            try_add(sib)

        # Add remaining targeted traversal spans (bounded so noisy split-table siblings do not bloat context)
        secondary_trav_added = 0
        for sp in ordered_all:
            if sp.source_channel in _HIGH_PRIORITY_TRAV_CHANNELS:
                if secondary_trav_added >= 10:
                    break
                if try_add(sp):
                    secondary_trav_added += 1
        # Keep trailing generic prose fallback bounded by token budget (<= 4500 tokens) so escalated
        # queries pack every surgical/statement/outline hit cleanly without bloating to 6,500 tokens of noise,
        # while short multi-hop snippets (< 50 tokens each) still pack cleanly up to max_spans.
        filler_token_cap = min(max_tokens, 4500)
        for sp in ordered_all:
            if len(selected) >= max_spans or used_tokens >= filler_token_cap:
                break
            try_add(sp)

    # Pass 4: Order packed spans by document relevance, then physical reading order within each document
    doc_best_rank: dict[str, float] = {}
    for sp in selected:
        rank_val = sp.rerank_score if sp.rerank_score is not None else sp.rrf_score
        if sp.source_channel.startswith("traversal"):
            rank_val += 1.0
        doc_best_rank[sp.doc_id] = max(doc_best_rank.get(sp.doc_id, -1e9), rank_val)

    selected.sort(
        key=lambda sp: (
            -doc_best_rank.get(sp.doc_id, 0.0),
            sp.doc_id,
            sp.order_index,
            sp.start_page or sp.start_line or 0,
            sp.span_id,
        )
    )
    return selected
