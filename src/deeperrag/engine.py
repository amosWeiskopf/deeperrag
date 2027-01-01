"""Main AdaptiveRAGEngine orchestrator supporting all six retrieval modes."""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Sequence

import numpy as np

from deeperrag.budget import BudgetExceededError, BudgetLedger
from deeperrag.config import AppConfig, QueryMode
from deeperrag.folding import fold_context_spans
from deeperrag.grounding import (
    ANSWER_SYSTEM_PROMPT,
    build_answer_messages,
    parse_and_validate_answer,
    run_pre_generation_calcs,
)
from deeperrag.models import (
    ContextPack,
    ContextPackItem,
    DebugTrace,
    EvidenceSpan,
    PathTaken,
    QueryResponse,
    ScopeFilter,
    StageTimings,
)
from deeperrag.providers import (
    ChatModel,
    Embedder,
    Reranker,
    TokenOverflowError,
    build_chat_model,
    build_embedder,
    build_reranker,
)
from deeperrag.query_enhance import (
    expand_query_with_glossary,
    infer_outline_topics,
    infer_statement_targets,
)
from deeperrag.retrieval import pack_original_spans, retrieve_initial_leaves
from deeperrag.routing import analyze_query, check_evidence
from deeperrag.store import IndexStore
from deeperrag.tokens import BpeTokenCounter, TokenCounter
from deeperrag.traversal import TreeNavigator, expand_locally


class AdaptiveRAGEngine:
    """Single-process cost-bounded adaptive hierarchical RAG engine."""

    def __init__(
        self,
        store: IndexStore,
        config: AppConfig,
        embedder: Embedder | None = None,
        chat_model: ChatModel | None = None,
        reranker: Reranker | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self.token_counter: TokenCounter = token_counter or BpeTokenCounter()
        self.embedder: Embedder = embedder or build_embedder(config)
        self.chat_model: ChatModel = chat_model or build_chat_model(config, self.token_counter)
        self.reranker: Reranker | None = (
            reranker if reranker is not None else build_reranker(config)
        )
        self.navigator = TreeNavigator(self.store, self.embedder, self.config)
        self._query_vec_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.query_cache_hits = 0
        self.query_cache_misses = 0

    def clear_query_cache(self) -> None:
        self._query_vec_cache.clear()
        self.query_cache_hits = 0
        self.query_cache_misses = 0

    def _embed_query_cached(self, text: str) -> np.ndarray:
        cap = self.config.embeddings.query_cache_size
        if cap <= 0:
            self.query_cache_misses += 1
            return self.embedder.embed_query(text)
        cached = self._query_vec_cache.get(text)
        if cached is not None:
            self._query_vec_cache.move_to_end(text)
            self.query_cache_hits += 1
            return cached
        self.query_cache_misses += 1
        vec = self.embedder.embed_query(text)
        self._query_vec_cache[text] = vec
        if len(self._query_vec_cache) > cap:
            self._query_vec_cache.popitem(last=False)
        return vec

    def ask(
        self,
        question: str,
        mode: QueryMode | None = None,
        scope: ScopeFilter | None = None,
        trace: bool = False,
        max_cost_usd: float | None = None,
        initial_evidence_override: Sequence[EvidenceSpan] | None = None,
    ) -> QueryResponse:
        t_total = time.monotonic()
        active_mode: QueryMode = mode or self.config.retrieval.default_mode
        timings = StageTimings()
        ledger = BudgetLedger(
            config=self.config,
            tokenizer_id=self.token_counter.tokenizer_id,
            adapter_type=self.chat_model.adapter_type,
            max_cost_usd_override=max_cost_usd,
        )

        # Compatibility check against persisted index metadata
        self.store.ensure_compatibility(
            embedding_model=self.embedder.model_name,
            embedding_dim=self.embedder.dim,
            tokenizer_id=self.token_counter.tokenizer_id,
            write_if_empty=False,
        )

        extraction_warnings = self.store.get_extraction_warnings(scope)
        debug = DebugTrace() if trace else None

        # 1. Deterministic query requirement analysis
        t0 = time.monotonic()
        requirements = analyze_query(question)
        timings.analyze_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if debug is not None:
            debug.requirements = requirements.model_dump(mode="json")

        # 2. Single query embedding reused across all channels (LRU-cached when enabled)
        t0 = time.monotonic()
        query_vec = self._embed_query_cached(question)
        timings.embed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if debug is not None and active_mode != "dense" and self.config.retrieval.glossary_expansion_enabled:
            _, debug.glossary_expansions = expand_query_with_glossary(
                question, self.config.retrieval.glossary
            )
        ledger.record_embedding(
            model=self.embedder.model_name,
            input_tokens=self.token_counter.count(question),
            latency_ms=timings.embed_ms,
        )

        # 3. Initial retrieval (with document-card routing for hybrid/adaptive/deep)
        t0 = time.monotonic()
        routed_doc_ids: list[str] = []
        route_decision = "off"
        if initial_evidence_override is not None:
            initial_evidence = list(initial_evidence_override)
        else:
            initial_evidence, routed_doc_ids, route_decision = retrieve_initial_leaves(
                question=question,
                query_vec=query_vec,
                mode=active_mode,
                store=self.store,
                scope=scope,
                config=self.config,
                reranker=self.reranker,
                ledger=ledger,
                return_routing_meta=True,
            )  # type: ignore[misc]
        timings.initial_retrieve_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if debug is not None:
            debug.routed_doc_ids = routed_doc_ids
            debug.route_decision = route_decision
            debug.initial_span_ids = [ev.span_id for ev in initial_evidence]

        # Inspect top initial window matching mode's fast-path view for evidence check.
        # Keep uniquely pinned multi-page filings scoped during gap detection and traversal so
        # generic words (e.g. "domestic", "USA") never trigger cross-company clue leakage.
        check_window_k = (
            self.config.retrieval.matched_top_k
            if active_mode == "hybrid_matched"
            else self.config.retrieval.fast_top_k
        )
        is_multipage_initial = any(
            (ev.start_page or 0) >= 8 for ev in initial_evidence[:check_window_k]
        )
        pinned_filing_scope = (
            ScopeFilter(
                doc_ids=routed_doc_ids,
                path_prefix=scope.path_prefix if scope else None,
                tags=scope.tags if scope else None,
                revisions=scope.revisions if scope else None,
            )
            if (route_decision == "pinned" and routed_doc_ids and is_multipage_initial)
            else None
        )
        check_scope = pinned_filing_scope if pinned_filing_scope is not None else scope

        t0 = time.monotonic()
        initial_check = check_evidence(
            requirements, initial_evidence[:check_window_k], self.store, check_scope, self.config
        )
        timings.evidence_check_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if debug is not None:
            debug.initial_gaps = [g.model_dump(mode="json") for g in initial_check.gaps]

        escalation_reasons = list(dict.fromkeys(g.reason_code for g in initial_check.gaps))
        path_taken: PathTaken = "fast"
        stop_reason = "fast_path_sufficient"
        evidence_pool = list(initial_evidence)

        should_expand = (
            (active_mode in ("adaptive", "adaptive_no_planner") and initial_check.has_critical_gap)
            or active_mode == "deep"
        )

        # Skip pointless traversal if the only gap is an already-known missing index target with nothing to traverse
        # (never suppress escalation on multi-page filings that target primary statements or outline topics).
        has_multipage_targets = is_multipage_initial and (
            bool(infer_statement_targets(question)) or bool(infer_outline_topics(question))
        )
        only_unresolvable_missing_target = (
            bool(initial_check.gaps)
            and not has_multipage_targets
            and all(
                g.gap_type.value == "UNRESOLVED_REFERENCE" and g.target_node_id is None
                for g in initial_check.gaps
            )
        )
        if should_expand and not (active_mode != "deep" and only_unresolvable_missing_target):
            path_taken = "escalated"
            t0 = time.monotonic()
            # Reserve final-answer input tokens (static prompt + question + current packed floor)
            est_reserved_answer_in = (
                self.token_counter.count(ANSWER_SYSTEM_PROMPT)
                + self.token_counter.count(question)
                + min(
                    self.config.budget.expanded_context_tokens,
                    sum(ev.token_count for ev in initial_evidence[:check_window_k]) + 1500,
                )
            )
            # Keep traversal pinned to the uniquely identified company+year filing unless a cross-doc clue gap fired
            has_clue_gap = any(g.reason_code == "bridging_clue_unretrieved" for g in initial_check.gaps)
            traversal_scope = (
                pinned_filing_scope
                if pinned_filing_scope is not None
                else (
                    ScopeFilter(
                        doc_ids=routed_doc_ids,
                        path_prefix=scope.path_prefix if scope else None,
                        tags=scope.tags if scope else None,
                        revisions=scope.revisions if scope else None,
                    )
                    if (route_decision == "pinned" and routed_doc_ids and not has_clue_gap)
                    else scope
                )
            )
            expansion = expand_locally(
                question=question,
                query_vec=query_vec,
                requirements=requirements,
                initial_evidence=initial_evidence[:check_window_k],
                initial_gaps=initial_check.gaps,
                navigator=self.navigator,
                store=self.store,
                scope=traversal_scope,
                config=self.config,
                budget=ledger,
                token_counter=self.token_counter,
                chat_model=self.chat_model,
                allow_planner=(active_mode != "adaptive_no_planner"),
                reserved_answer_input_tokens=est_reserved_answer_in,
                force_deep=(active_mode == "deep"),
                routed_doc_ids=routed_doc_ids,
            )
            timings.traversal_ms = round((time.monotonic() - t0) * 1000.0, 2)
            # Merge traversal evidence with initial evidence pool
            merged_by_id = {ev.span_id: ev for ev in evidence_pool}
            for ev in expansion.evidence:
                if ev.span_id not in merged_by_id or ev.source_channel.startswith("traversal"):
                    merged_by_id[ev.span_id] = ev
            evidence_pool = list(merged_by_id.values())
            stop_reason = expansion.stop_reason
            if debug is not None:
                debug.traversal_actions = expansion.actions
                debug.bridging_clues = expansion.bridging_clues
                debug.visited_node_ids = expansion.visited_node_ids
                debug.planner_called = expansion.planner_called
                debug.planner_candidate_ids = expansion.planner_candidate_ids
                debug.planner_selected_ids = expansion.planner_selected_ids
        elif active_mode in ("dense", "hybrid", "hybrid_matched"):
            stop_reason = f"flat_{active_mode}"

        # 4. Pack original spans within mode context budget (and remaining total input budget)
        t0 = time.monotonic()
        pre_pack_check = check_evidence(requirements, evidence_pool, self.store, scope, self.config)
        overhead_tokens = (
            self.token_counter.count(ANSWER_SYSTEM_PROMPT)
            + self.token_counter.count(question)
            + 250
        )
        remaining_gen_in = (
            self.config.budget.total_generation_input_tokens
            - ledger.total_generation_input_tokens
            - overhead_tokens
        )
        if remaining_gen_in <= 0:
            timings.packing_ms = round((time.monotonic() - t0) * 1000.0, 2)
            timings.total_ms = round((time.monotonic() - t_total) * 1000.0, 2)
            return QueryResponse(
                status="budget_exceeded",
                answer="Request declined: serialized prompt exceeds total generation input token cap.",
                mode=active_mode,
                path_taken=path_taken,
                escalation_reasons=escalation_reasons,
                missing_evidence=[],
                stop_reason="total_input_token_limit",
                extraction_warnings=extraction_warnings,
                usage=ledger.to_usage_summary(),
                timings=timings,
                debug_trace=debug,
            )

        packed_spans = pack_original_spans(
            candidates=evidence_pool,
            requirements=requirements,
            check_result=pre_pack_check,
            mode=active_mode,
            path_taken=path_taken,
            config=self.config,
            token_counter=self.token_counter,
            max_tokens_override=remaining_gen_in,
            store=self.store,
            scope=scope,
        )
        # If elastic fast packing inadvertently dropped a span that had satisfied initial checks, repack full fast envelope
        post_check = check_evidence(requirements, packed_spans, self.store, scope, self.config)
        if (
            path_taken == "fast"
            and active_mode in ("adaptive", "adaptive_no_planner")
            and not initial_check.gaps
            and post_check.gaps
        ):
            packed_spans = pack_original_spans(
                candidates=evidence_pool,
                requirements=requirements,
                check_result=pre_pack_check,
                mode=active_mode,
                path_taken=path_taken,
                config=self.config,
                token_counter=self.token_counter,
                max_tokens_override=remaining_gen_in,
                disable_elastic=True,
                store=self.store,
                scope=scope,
            )
            post_check = check_evidence(requirements, packed_spans, self.store, scope, self.config)

        timings.packing_ms = round((time.monotonic() - t0) * 1000.0, 2)
        ledger.packed_span_count = len(packed_spans)
        ledger.packed_context_tokens = sum(
            sp.token_count if sp.token_count > 0 else self.token_counter.count(sp.original_text)
            for sp in packed_spans
        )
        if debug is not None:
            debug.packed_span_ids = [sp.span_id for sp in packed_spans]
            debug.post_pack_gaps = [g.model_dump(mode="json") for g in post_check.gaps]

        if post_check.has_structural_impossibility:
            missing_items = list(dict.fromkeys(post_check.impossibility_reasons))
            timings.total_ms = round((time.monotonic() - t_total) * 1000.0, 2)
            return QueryResponse(
                status="insufficient_evidence",
                answer=f"Insufficient evidence: {'; '.join(missing_items)}",
                mode=active_mode,
                path_taken="abstained_pre_gen" if path_taken == "fast" else "escalated",
                escalation_reasons=escalation_reasons,
                missing_evidence=missing_items,
                stop_reason="structural_impossibility",
                extraction_warnings=extraction_warnings,
                usage=ledger.to_usage_summary(),
                timings=timings,
                debug_trace=debug,
            )

        # 6. Pre-generation deterministic table calculations
        t0 = time.monotonic()
        pre_calcs = run_pre_generation_calcs(requirements, packed_spans)
        timings.pre_calc_ms = round((time.monotonic() - t0) * 1000.0, 2)

        # 7. Single answer generation call with reversible table folding & strict pre-dispatch budget enforcement
        folded_pairs, folded_saved = fold_context_spans(
            packed_spans,
            self.token_counter,
            enabled=self.config.retrieval.fold_repeated_table_headers,
        )
        ledger.folded_tokens_saved = folded_saved
        rendered_bodies = [body for _, body in folded_pairs]
        messages = build_answer_messages(question, packed_spans, pre_calcs, rendered_bodies=rendered_bodies)
        serialized_in = sum(self.token_counter.count(m.content) for m in messages)

        # If exact serialized XML wrapper pushed over remaining cap, trim trailing non-critical spans
        while (
            ledger.total_generation_input_tokens + serialized_in
            > self.config.budget.total_generation_input_tokens
            and len(packed_spans) > 1
        ):
            packed_spans = packed_spans[:-1]
            folded_pairs, folded_saved = fold_context_spans(
                packed_spans,
                self.token_counter,
                enabled=self.config.retrieval.fold_repeated_table_headers,
            )
            ledger.folded_tokens_saved = folded_saved
            rendered_bodies = [body for _, body in folded_pairs]
            messages = build_answer_messages(question, packed_spans, pre_calcs, rendered_bodies=rendered_bodies)
            serialized_in = sum(self.token_counter.count(m.content) for m in messages)
            ledger.packed_span_count = len(packed_spans)
            ledger.packed_context_tokens = sum(sp.token_count for sp in packed_spans)

        t0 = time.monotonic()
        raw_content = ""
        attempts = 0
        max_attempts = 1 + max(0, self.config.models.max_retries)
        overflow_calibrated = False
        last_error: str | None = None

        while attempts < max_attempts:
            is_retry = attempts > 0
            try:
                ledger.check_pre_dispatch(
                    role="answer",
                    model=self.config.models.answer_model,
                    input_tokens=serialized_in,
                    max_output_tokens=self.config.budget.answer_max_output_tokens,
                    is_retry=is_retry,
                )
            except BudgetExceededError as exc:
                timings.generation_ms = round((time.monotonic() - t0) * 1000.0, 2)
                timings.total_ms = round((time.monotonic() - t_total) * 1000.0, 2)
                return QueryResponse(
                    status="budget_exceeded",
                    answer=f"Request stopped by budget ledger: {exc.detail}",
                    mode=active_mode,
                    path_taken=path_taken,
                    escalation_reasons=escalation_reasons,
                    missing_evidence=[],
                    stop_reason=exc.reason,
                    extraction_warnings=extraction_warnings,
                    usage=ledger.to_usage_summary(),
                    timings=timings,
                    debug_trace=debug,
                )

            attempts += 1
            try:
                completion = self.chat_model.complete(
                    messages=messages,
                    model=self.config.models.answer_model,
                    max_output_tokens=self.config.budget.answer_max_output_tokens,
                    temperature=self.config.models.temperature,
                    json_mode=True,
                )
                ledger.record_llm_call(
                    role="answer",
                    model=self.config.models.answer_model,
                    input_tokens=completion.input_tokens if completion.provider_reported else serialized_in,
                    output_tokens=completion.output_tokens,
                    cached_input_tokens=completion.cached_input_tokens,
                    provider_reported=completion.provider_reported,
                    latency_ms=completion.latency_ms,
                    is_retry=is_retry,
                    succeeded=True,
                )
                raw_content = completion.content
                last_error = None
                break
            except TokenOverflowError as exc:
                ledger.record_llm_call(
                    role="answer",
                    model=self.config.models.answer_model,
                    input_tokens=exc.prompt_tokens or serialized_in,
                    output_tokens=0,
                    cached_input_tokens=0,
                    provider_reported=exc.prompt_tokens is not None,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    is_retry=is_retry,
                    succeeded=False,
                )
                last_error = str(exc)
                # Upstream token-overflow self-calibration: shrink packed context using reported ratio and retry once
                if not overflow_calibrated and len(packed_spans) > 1:
                    overflow_calibrated = True
                    if debug is not None:
                        debug.token_overflow_calibrated = True
                    scale = (
                        max(1.05, float(exc.prompt_tokens) / max(1, serialized_in))
                        if exc.prompt_tokens
                        else 1.35
                    )
                    if exc.max_context_tokens:
                        safe_budget = max(
                            200,
                            int(
                                (exc.max_context_tokens - self.config.budget.answer_max_output_tokens - 64)
                                / scale
                            ),
                        )
                    else:
                        safe_budget = max(200, int(serialized_in / scale))
                    while len(packed_spans) > 1 and serialized_in > safe_budget:
                        packed_spans = packed_spans[:-1]
                        folded_pairs, folded_saved = fold_context_spans(
                            packed_spans,
                            self.token_counter,
                            enabled=self.config.retrieval.fold_repeated_table_headers,
                        )
                        ledger.folded_tokens_saved = folded_saved
                        rendered_bodies = [body for _, body in folded_pairs]
                        messages = build_answer_messages(
                            question, packed_spans, pre_calcs, rendered_bodies=rendered_bodies
                        )
                        serialized_in = sum(self.token_counter.count(m.content) for m in messages)
                    ledger.packed_span_count = len(packed_spans)
                    ledger.packed_context_tokens = sum(sp.token_count for sp in packed_spans)
                    max_attempts = max(max_attempts, attempts + 1)
                    continue
            except Exception as exc:
                ledger.record_llm_call(
                    role="answer",
                    model=self.config.models.answer_model,
                    input_tokens=serialized_in,
                    output_tokens=0,
                    cached_input_tokens=0,
                    provider_reported=False,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    is_retry=is_retry,
                    succeeded=False,
                )
                last_error = str(exc)

        timings.generation_ms = round((time.monotonic() - t0) * 1000.0, 2)

        if last_error is not None:
            timings.total_ms = round((time.monotonic() - t_total) * 1000.0, 2)
            return QueryResponse(
                status="error",
                answer=f"Generation failed: {last_error}",
                mode=active_mode,
                path_taken=path_taken,
                escalation_reasons=escalation_reasons,
                missing_evidence=[],
                stop_reason="provider_error",
                extraction_warnings=extraction_warnings,
                usage=ledger.to_usage_summary(),
                timings=timings,
                debug_trace=debug,
            )

        # 8. Programmatic anti-laundering citation & calculation validation
        t0 = time.monotonic()
        (
            status,
            answer_text,
            claims,
            citations,
            calculations,
            missing_ev,
            val_warnings,
        ) = parse_and_validate_answer(raw_content, packed_spans, pre_calcs, requirements)
        timings.validation_ms = round((time.monotonic() - t0) * 1000.0, 2)
        timings.total_ms = round((time.monotonic() - t_total) * 1000.0, 2)

        return QueryResponse(
            status=status,  # type: ignore[arg-type]
            answer=answer_text,
            claims=claims,
            citations=citations,
            calculations=calculations,
            mode=active_mode,
            path_taken=path_taken,
            escalation_reasons=escalation_reasons,
            missing_evidence=missing_ev,
            stop_reason=stop_reason,
            extraction_warnings=extraction_warnings,
            validation_warnings=val_warnings,
            usage=ledger.to_usage_summary(),
            timings=timings,
            debug_trace=debug,
        )

    def compile_context(
        self,
        task: str,
        budget_tokens: int = 3000,
        mode: QueryMode | None = None,
        scope: ScopeFilter | None = None,
        trace: bool = False,
        client: str = "cli",
    ) -> ContextPack:
        """Context Compiler: returns one cited, deduplicated, token-budgeted context pack with zero answer LLM calls."""
        t_total = time.monotonic()
        active_mode: QueryMode = mode or self.config.retrieval.default_mode
        timings = StageTimings()
        ledger = BudgetLedger(
            config=self.config,
            tokenizer_id=self.token_counter.tokenizer_id,
            adapter_type=self.chat_model.adapter_type,
        )
        self.store.ensure_compatibility(
            embedding_model=self.embedder.model_name,
            embedding_dim=self.embedder.dim,
            tokenizer_id=self.token_counter.tokenizer_id,
            write_if_empty=False,
        )
        extraction_warnings = self.store.get_extraction_warnings(scope)
        debug = DebugTrace() if trace else None

        t0 = time.monotonic()
        requirements = analyze_query(task)
        timings.analyze_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if debug is not None:
            debug.requirements = requirements.model_dump(mode="json")

        t0 = time.monotonic()
        query_vec = self._embed_query_cached(task)
        timings.embed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        t0 = time.monotonic()
        initial_evidence, routed_doc_ids, route_decision = retrieve_initial_leaves(
            question=task,
            query_vec=query_vec,
            mode=active_mode,
            store=self.store,
            scope=scope,
            config=self.config,
            reranker=self.reranker,
            ledger=ledger,
            return_routing_meta=True,
        )  # type: ignore[misc]
        timings.initial_retrieve_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if debug is not None:
            debug.routed_doc_ids = routed_doc_ids
            debug.route_decision = route_decision
            debug.initial_span_ids = [ev.span_id for ev in initial_evidence]

        check_window_k = (
            self.config.retrieval.matched_top_k
            if active_mode == "hybrid_matched"
            else self.config.retrieval.fast_top_k
        )
        t0 = time.monotonic()
        initial_check = check_evidence(
            requirements, initial_evidence[:check_window_k], self.store, scope, self.config
        )
        timings.evidence_check_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if debug is not None:
            debug.initial_gaps = [g.model_dump(mode="json") for g in initial_check.gaps]

        escalation_reasons = list(dict.fromkeys(g.reason_code for g in initial_check.gaps))
        path_taken: PathTaken = "fast"
        stop_reason = "fast_path_sufficient"
        evidence_pool = list(initial_evidence)

        should_expand = (
            (active_mode in ("adaptive", "adaptive_no_planner") and initial_check.has_critical_gap)
            or active_mode == "deep"
        )
        if should_expand:
            path_taken = "escalated"
            t0 = time.monotonic()
            expansion = expand_locally(
                question=task,
                query_vec=query_vec,
                requirements=requirements,
                initial_evidence=initial_evidence[:check_window_k],
                initial_gaps=initial_check.gaps,
                navigator=self.navigator,
                store=self.store,
                scope=scope,
                config=self.config,
                budget=ledger,
                token_counter=self.token_counter,
                chat_model=None,
                allow_planner=False,
                force_deep=(active_mode == "deep"),
            )
            timings.traversal_ms = round((time.monotonic() - t0) * 1000.0, 2)
            merged_by_id = {ev.span_id: ev for ev in evidence_pool}
            for ev in expansion.evidence:
                if ev.span_id not in merged_by_id or ev.source_channel.startswith("traversal"):
                    merged_by_id[ev.span_id] = ev
            evidence_pool = list(merged_by_id.values())
            stop_reason = expansion.stop_reason
            if debug is not None:
                debug.traversal_actions = expansion.actions
                debug.bridging_clues = expansion.bridging_clues
                debug.visited_node_ids = expansion.visited_node_ids

        t0 = time.monotonic()
        pre_pack_check = check_evidence(requirements, evidence_pool, self.store, scope, self.config)
        packed = pack_original_spans(
            candidates=evidence_pool,
            requirements=requirements,
            check_result=pre_pack_check,
            mode=active_mode,
            path_taken=path_taken,
            config=self.config,
            token_counter=self.token_counter,
            max_tokens_override=budget_tokens,
            store=self.store,
            scope=scope,
        )
        post_check = check_evidence(requirements, packed, self.store, scope, self.config)
        if (
            path_taken == "fast"
            and active_mode in ("adaptive", "adaptive_no_planner")
            and not initial_check.gaps
            and post_check.gaps
        ):
            packed = pack_original_spans(
                candidates=evidence_pool,
                requirements=requirements,
                check_result=pre_pack_check,
                mode=active_mode,
                path_taken=path_taken,
                config=self.config,
                token_counter=self.token_counter,
                max_tokens_override=budget_tokens,
                disable_elastic=True,
                store=self.store,
                scope=scope,
            )
            post_check = check_evidence(requirements, packed, self.store, scope, self.config)
        timings.packing_ms = round((time.monotonic() - t0) * 1000.0, 2)

        folded_pairs, folded_saved = fold_context_spans(
            packed,
            self.token_counter,
            enabled=self.config.retrieval.fold_repeated_table_headers,
        )
        items: list[ContextPackItem] = []
        rendered_blocks: list[str] = []
        total_tok = 0
        for sp, folded_text in folded_pairs:
            tok = self.token_counter.count(folded_text)
            total_tok += tok
            items.append(
                ContextPackItem(
                    span_id=sp.span_id,
                    node_id=sp.node_id,
                    doc_id=sp.doc_id,
                    doc_title=sp.doc_title,
                    revision=sp.revision,
                    heading_path=sp.heading_path,
                    locator=sp.locator,
                    bbox=sp.bbox,
                    token_count=tok,
                    source_channel=sp.source_channel,
                    original_text=sp.original_text,
                )
            )
            bbox_str = f" bbox={sp.bbox}" if sp.bbox else ""
            rendered_blocks.append(
                f"[{sp.span_id}] {sp.doc_title} (rev {sp.revision}, {sp.locator}{bbox_str}) | {sp.heading_path}\n"
                f"{folded_text}"
            )

        if debug is not None:
            debug.packed_span_ids = [it.span_id for it in items]
            debug.post_pack_gaps = [g.model_dump(mode="json") for g in post_check.gaps]

        timings.total_ms = round((time.monotonic() - t_total) * 1000.0, 2)
        self.store.log_audit(
            client=client,
            tool="context_pack",
            params={"task": task[:120], "mode": active_mode, "budget_tokens": budget_tokens},
            returned_ids=[it.span_id for it in items],
            latency_ms=timings.total_ms,
        )

        return ContextPack(
            task=task,
            mode=active_mode,
            path_taken=path_taken,
            budget_tokens=budget_tokens,
            token_count=total_tok,
            folded_tokens_saved=folded_saved,
            span_count=len(items),
            routed_doc_ids=routed_doc_ids,
            route_decision=route_decision,
            escalation_reasons=escalation_reasons,
            missing_evidence=[g.description for g in post_check.gaps if g.is_structural_impossibility],
            extraction_warnings=extraction_warnings,
            stop_reason=stop_reason,
            items=items,
            rendered_text="\n\n---\n\n".join(rendered_blocks),
            timings=timings,
            debug_trace=debug,
        )
