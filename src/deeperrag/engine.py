"""Main AdaptiveRAGEngine orchestrator supporting all six retrieval modes."""

from __future__ import annotations

import time
from typing import Sequence

from deeperrag.budget import BudgetExceededError, BudgetLedger
from deeperrag.config import AppConfig, QueryMode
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
    build_chat_model,
    build_embedder,
    build_reranker,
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

        # 2. Single query embedding reused across all channels
        t0 = time.monotonic()
        query_vec = self.embedder.embed_query(question)
        timings.embed_ms = round((time.monotonic() - t0) * 1000.0, 2)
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

        # Inspect top initial window matching mode's fast-path view for evidence check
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

        # Skip pointless traversal if the only gap is an already-known missing index target with nothing to traverse
        only_unresolvable_missing_target = (
            bool(initial_check.gaps)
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
            expansion = expand_locally(
                question=question,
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
                chat_model=self.chat_model,
                allow_planner=(active_mode != "adaptive_no_planner"),
                reserved_answer_input_tokens=est_reserved_answer_in,
                force_deep=(active_mode == "deep"),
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

        # 7. Single answer generation call with strict pre-dispatch budget enforcement
        messages = build_answer_messages(question, packed_spans, pre_calcs)
        serialized_in = sum(self.token_counter.count(m.content) for m in messages)

        # If exact serialized XML wrapper pushed over remaining cap, trim trailing non-critical spans
        while (
            ledger.total_generation_input_tokens + serialized_in
            > self.config.budget.total_generation_input_tokens
            and len(packed_spans) > 1
        ):
            packed_spans = packed_spans[:-1]
            messages = build_answer_messages(question, packed_spans, pre_calcs)
            serialized_in = sum(self.token_counter.count(m.content) for m in messages)
            ledger.packed_span_count = len(packed_spans)
            ledger.packed_context_tokens = sum(sp.token_count for sp in packed_spans)

        t0 = time.monotonic()
        raw_content = ""
        attempts = 0
        max_attempts = 1 + max(0, self.config.models.max_retries)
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
        query_vec = self.embedder.embed_query(task)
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

        items: list[ContextPackItem] = []
        rendered_blocks: list[str] = []
        total_tok = 0
        for sp in packed:
            tok = sp.token_count if sp.token_count > 0 else self.token_counter.count(sp.original_text)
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
                f"{sp.original_text}"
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
