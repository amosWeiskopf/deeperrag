"""Research-grade evaluation harness with failure taxonomy, paired stats, cold/warm latency, and offline honesty."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from deeperrag.config import ALL_MODES, AppConfig, QueryMode
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.models import QueryResponse
from deeperrag.providers import CassetteChatModel, build_chat_model, build_embedder, build_reranker
from deeperrag.store import IndexStore
from deeperrag.tokens import BpeTokenCounter


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_corpus(store: IndexStore) -> str:
    docs = store.list_documents()
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda x: x.source_path):
        h.update(f"{d.doc_id}:{d.content_hash}:{d.revision}\n".encode("utf-8"))
    return h.hexdigest()


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), pct)), 2)


def load_eval_dataset(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rows.append(json.loads(ln))
    return rows


def _norm_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _span_matches_requirement(
    span_text: str,
    span_locator: str,
    span_doc: str,
    req: dict[str, Any],
    start_page: int | None = None,
    end_page: int | None = None,
) -> bool:
    """Checks whether a packed span satisfies a single required evidence item."""
    doc_sub = str(req.get("doc_contains") or "").lower()
    if doc_sub and doc_sub not in span_doc.lower():
        return False
    req_page = req.get("page")
    if req_page is not None:
        rp = int(req_page)
        if start_page is None:
            return False
        ep = end_page if end_page is not None else start_page
        if not (start_page <= rp <= ep):
            return False
    loc_sub = str(req.get("locator_contains") or "").lower()
    if loc_sub and loc_sub not in span_locator.lower():
        return False
    phrase = str(req.get("phrase") or "").strip()
    if phrase:
        if _norm_ws(phrase) not in _norm_ws(span_text):
            return False
    return True


def _evaluate_evidence_coverage(
    item: dict[str, Any],
    packed_span_ids: Sequence[str],
    initial_span_ids: Sequence[str],
    store: IndexStore,
) -> dict[str, Any]:
    """Deterministically checks evidence recall and complete evidence coverage on real packed spans."""
    required_ev = item.get("required_evidence") or []
    expect_abstain = bool(item.get("expect_abstain", False))
    if not required_ev:
        return {
            "required_count": 0,
            "packed_hits": 0,
            "evidence_recall": 1.0 if expect_abstain else 0.0,
            "complete_coverage": True if expect_abstain else False,
            "had_in_initial_or_pool": False,
        }

    packed_spans = store.read_spans(list(packed_span_ids), scope=None, token_limit=100_000)
    initial_spans = store.read_spans(list(initial_span_ids), scope=None, token_limit=100_000)

    packed_matched = 0
    initial_matched = 0
    for req in required_ev:
        if any(
            _span_matches_requirement(
                sp.original_text,
                sp.locator,
                f"{sp.doc_title} {sp.source_path}",
                req,
                start_page=sp.start_page,
                end_page=sp.end_page,
            )
            for sp in packed_spans
        ):
            packed_matched += 1
        if any(
            _span_matches_requirement(
                sp.original_text,
                sp.locator,
                f"{sp.doc_title} {sp.source_path}",
                req,
                start_page=sp.start_page,
                end_page=sp.end_page,
            )
            for sp in initial_spans
        ):
            initial_matched += 1

    total = len(required_ev)
    return {
        "required_count": total,
        "packed_hits": packed_matched,
        "evidence_recall": round(packed_matched / total, 4),
        "complete_coverage": packed_matched == total,
        "had_in_initial_or_pool": initial_matched == total,
    }


def _fact_present(combined: str, combined_nocomma: str, fact: str | Sequence[str]) -> bool:
    """Checks whether a required fact (or any alias in a list) appears in the answer/calculations."""
    if isinstance(fact, (list, tuple)):
        return any(_fact_present(combined, combined_nocomma, alt) for alt in fact)
    f_norm = _norm_ws(str(fact))
    if not f_norm:
        return True
    if f_norm in combined or bool(re.search(rf"\b{re.escape(f_norm)}\b", combined)):
        return True
    f_nocomma = f_norm.replace(",", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", f_nocomma):
        if re.search(rf"(?<![0-9.]){re.escape(f_nocomma)}(?![0-9])", combined_nocomma):
            return True
    return False


def _grade_live_answer(item: dict[str, Any], resp: QueryResponse) -> dict[str, Any]:
    """Deterministic grading for live model answers (never applied to offline_test runs as real accuracy)."""
    expect_abstain = bool(item.get("expect_abstain", False))
    expected_facts: list[Any] = list(item.get("expected_facts") or [])

    citations_valid = bool(resp.citations) if resp.status == "answered" else True
    if expect_abstain:
        correct_abstention = resp.status == "insufficient_evidence"
        false_answer = resp.status == "answered"
        return {
            "supported_correct": False,
            "correct_abstention": correct_abstention,
            "false_answer": false_answer,
            "citation_valid": citations_valid,
            "subjective_review": False,
        }

    if resp.status != "answered" or not resp.citations:
        return {
            "supported_correct": False,
            "correct_abstention": False,
            "false_answer": False,
            "citation_valid": False if resp.status == "answered" else True,
            "subjective_review": False,
        }

    ans_norm = _norm_ws(resp.answer)
    calc_blob = _norm_ws(" ".join(f"{c.result} {c.unit}" for c in resp.calculations if c.verified))
    combined = f"{ans_norm} {calc_blob}"
    combined_nocomma = re.sub(r"(?<=\d),(?=\d)", "", combined)
    all_facts_found = all(_fact_present(combined, combined_nocomma, f) for f in expected_facts)
    return {
        "supported_correct": bool(all_facts_found and citations_valid),
        "correct_abstention": False,
        "false_answer": False,
        "citation_valid": citations_valid,
        "subjective_review": bool(item.get("subjective", False)),
    }


def _classify_failure_bucket(
    item: dict[str, Any],
    resp: QueryResponse,
    ev_metrics: dict[str, Any],
    live_grade: dict[str, Any] | None,
) -> str | None:
    """Assigns one of the 8 root-cause failure buckets when retrieval or answering misses."""
    expect_abstain = bool(item.get("expect_abstain", False))
    if expect_abstain:
        if live_grade is not None and live_grade["false_answer"]:
            return "false_answer_on_unanswerable"
        if resp.status == "answered":
            return "false_answer_on_unanswerable"
        return None

    # Answerable question
    if not ev_metrics["complete_coverage"]:
        if ev_metrics["had_in_initial_or_pool"]:
            return "packing_drop"
        if resp.mode in ("adaptive", "adaptive_no_planner") and resp.path_taken == "fast":
            return "missed_escalation"
        if resp.path_taken == "escalated":
            return "traversal_stall"
        return "retrieval_miss"

    # Evidence was completely covered in packed context
    if live_grade is not None and not live_grade["supported_correct"]:
        if any("validation" in w.lower() or "stripped" in w.lower() or "rejected" in w.lower() for w in resp.validation_warnings):
            return "citation_validation_reject"
        if resp.status == "insufficient_evidence":
            return "false_abstention"
        if item.get("category") == "calculations":
            return "calculation_error"
        return "citation_validation_reject"

    if live_grade is None and resp.status == "insufficient_evidence":
        return "false_abstention"

    return None


def _simulate_cost_from_tokens(
    resp: QueryResponse,
    config: AppConfig,
) -> float:
    """Quarantined synthetic token-based projection using real measured prompt/output tokens."""
    ans_pricing = config.resolve_pricing(config.models.answer_model)
    pln_pricing = config.resolve_pricing(config.models.planner_model)
    usd = 0.0
    if ans_pricing is not None:
        usd += (
            resp.usage.answer_input_tokens * ans_pricing.input_per_1m
            + resp.usage.answer_output_tokens * ans_pricing.output_per_1m
        ) / 1_000_000.0
    if pln_pricing is not None:
        usd += (
            resp.usage.planner_input_tokens * pln_pricing.input_per_1m
            + resp.usage.planner_output_tokens * pln_pricing.output_per_1m
        ) / 1_000_000.0
    return usd


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Computes paired mean difference (A - B) with 95% bootstrap confidence interval and win/loss counts."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    n = len(a)
    if n == 0 or len(b) != n:
        return {"n": 0, "diff": 0.0, "ci_95_low": 0.0, "ci_95_high": 0.0, "won": 0, "lost": 0, "tied": 0}
    diffs = a - b
    obs = float(np.mean(diffs))
    won = int(np.sum(diffs > 1e-12))
    lost = int(np.sum(diffs < -1e-12))
    tied = int(n - won - lost)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "diff": round(obs, 4),
        "ci_95_low": round(float(lo), 4),
        "ci_95_high": round(float(hi), 4),
        "won": won,
        "lost": lost,
        "tied": tied,
    }


def run_evaluation(
    dataset_path: str | Path,
    store: IndexStore,
    config: AppConfig,
    modes: Sequence[QueryMode] | None = None,
    out_dir: str | Path = "./eval/results",
    max_eval_usd: float | None = None,
    cold_sample_size: int = 6,
    record_cassettes: str | Path | None = None,
    replay_cassettes: str | Path | None = None,
) -> dict[str, Any]:
    """Runs identical held-out evaluation across modes with paired bootstrap CIs and cassette replay."""
    active_modes: list[QueryMode] = list(modes) if modes else list(ALL_MODES)
    ds_path = Path(dataset_path).resolve()
    dataset = load_eval_dataset(ds_path)
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    token_counter = BpeTokenCounter()
    embedder = build_embedder(config)
    if not embedder.is_real_model:
        raise RuntimeError(
            "Benchmarks must run with a real CPU embedding model, never a test/hash embedder."
        )
    reranker = build_reranker(config)

    cassette_wrapper: CassetteChatModel | None = None
    cassette_mode = "none"
    if replay_cassettes is not None:
        cassette_wrapper = CassetteChatModel(replay_cassettes, mode="replay")
        chat_model = cassette_wrapper
        cassette_mode = "replay"
    else:
        base_chat = build_chat_model(config, token_counter)
        if record_cassettes is not None:
            cassette_wrapper = CassetteChatModel(record_cassettes, mode="record", upstream=base_chat)
            chat_model = cassette_wrapper
            cassette_mode = "record"
        else:
            chat_model = base_chat

    is_live = chat_model.adapter_type == "live"
    is_local_live = is_live and (
        cassette_mode == "replay"
        or config.models.base_url.startswith("http://127.0.0.1")
        or config.models.base_url.startswith("http://localhost")
    )
    env_cap = float(os.environ.get("RAG_EVAL_MAX_USD", "0.0") or "0.0")
    effective_eval_cap = max_eval_usd if max_eval_usd is not None else env_cap
    if is_live and not is_local_live and effective_eval_cap <= 0.0:
        raise RuntimeError(
            "Refusing remote live evaluation without an explicit positive spend cap. "
            "Pass --max-eval-usd <float> or set RAG_EVAL_MAX_USD > 0."
        )

    # Warm up embedder once before warm timing, measure cold IndexStore loads separately
    _ = embedder.embed_query("warmup probe")

    cold_latencies: dict[QueryMode, list[float]] = {m: [] for m in active_modes}
    for m in active_modes:
        for item in dataset[: min(cold_sample_size, len(dataset))]:
            t0 = time.monotonic()
            cold_store = IndexStore(store.db_path, config)
            try:
                cold_engine = AdaptiveRAGEngine(
                    store=cold_store,
                    config=config,
                    embedder=embedder,
                    chat_model=chat_model,
                    reranker=reranker,
                    token_counter=token_counter,
                )
                cold_engine.ask(item["question"], mode=m, trace=False)
            finally:
                cold_store.close()
            cold_latencies[m].append((time.monotonic() - t0) * 1000.0)

    # Warm steady-state run across ALL modes on identical queries (response caching strictly disabled)
    store.ensure_vectors_loaded()
    engine = AdaptiveRAGEngine(
        store=store,
        config=config,
        embedder=embedder,
        chat_model=chat_model,
        reranker=reranker,
        token_counter=token_counter,
    )

    per_query_records: list[dict[str, Any]] = []
    by_mode_records: dict[QueryMode, list[dict[str, Any]]] = {m: [] for m in active_modes}
    cumulative_live_usd = 0.0

    for m in active_modes:
        # Clear query-embedding cache before each mode so warm benchmark latency stays strictly fair
        engine.clear_query_cache()
        for item in dataset:
            if is_live and not is_local_live and cumulative_live_usd >= effective_eval_cap:
                raise RuntimeError(
                    f"Cumulative live evaluation spend ${cumulative_live_usd:.4f} reached cap ${effective_eval_cap:.4f}."
                )
            resp = engine.ask(item["question"], mode=m, trace=True)
            if is_live and resp.usage.total_cost_usd is not None:
                cumulative_live_usd += resp.usage.total_cost_usd

            packed_ids = resp.debug_trace.packed_span_ids if resp.debug_trace else []
            initial_ids = resp.debug_trace.initial_span_ids if resp.debug_trace else []
            ev_metrics = _evaluate_evidence_coverage(item, packed_ids, initial_ids, store)
            live_grade = _grade_live_answer(item, resp) if is_live else None
            failure_bucket = _classify_failure_bucket(item, resp, ev_metrics, live_grade)
            sim_cost = _simulate_cost_from_tokens(resp, config)

            rec = {
                "id": item["id"],
                "family": item.get("family", "unknown"),
                "category": item.get("category", "unknown"),
                "question": item["question"],
                "expect_abstain": bool(item.get("expect_abstain", False)),
                "mode": m,
                "adapter_type": chat_model.adapter_type,
                "status": resp.status,
                "path_taken": resp.path_taken,
                "stop_reason": resp.stop_reason,
                "escalation_reasons": resp.escalation_reasons,
                "evidence_recall": ev_metrics["evidence_recall"],
                "complete_coverage": ev_metrics["complete_coverage"],
                "packed_context_tokens": resp.usage.packed_context_tokens,
                "packed_span_count": resp.usage.packed_span_count,
                "planner_calls": resp.usage.planner_calls,
                "answer_calls": resp.usage.answer_calls,
                "total_generation_input_tokens": resp.usage.total_generation_input_tokens,
                "total_generation_output_tokens": resp.usage.total_generation_output_tokens,
                "total_cached_input_tokens": resp.usage.total_cached_input_tokens,
                "kv_cache_hit_rate_pct": resp.usage.kv_cache_hit_rate_pct,
                "folded_tokens_saved": resp.usage.folded_tokens_saved,
                "live_cost_usd": resp.usage.total_cost_usd if is_live else None,
                "simulated_cost_usd": round(sim_cost, 8),
                "warm_latency_ms": resp.timings.total_ms,
                "retrieval_and_traversal_ms": round(
                    resp.timings.analyze_ms
                    + resp.timings.embed_ms
                    + resp.timings.initial_retrieve_ms
                    + resp.timings.evidence_check_ms
                    + resp.timings.traversal_ms
                    + resp.timings.packing_ms,
                    2,
                ),
                "failure_bucket": failure_bucket,
                "live_grade": live_grade,
                "live_answer": resp.answer if is_live else None,
                "citation_count": len(resp.citations),
                "validation_warnings": resp.validation_warnings,
            }
            per_query_records.append(rec)
            by_mode_records[m].append(rec)

    # Aggregate metrics per mode and per category
    mode_summaries: dict[str, dict[str, Any]] = {}
    for m in active_modes:
        recs = by_mode_records[m]
        answerable = [r for r in recs if not r["expect_abstain"]]
        unanswerable = [r for r in recs if r["expect_abstain"]]
        direct = [r for r in recs if r["category"] == "direct_lookup"]
        hard = [
            r
            for r in answerable
            if r["category"]
            in (
                "cross_reference",
                "backward_amendment",
                "defined_term",
                "multi_section_comparison",
                "calculations",
                "borderless_table",
                "multi_doc_routing",
                "clue_chain_multihop",
                "glossary_synonym",
                "multi_format_office",
                "metrics-generated",
                "domain-relevant",
                "novel-generated",
            )
        ]

        escalated = [r for r in recs if r["path_taken"] == "escalated"]
        fast = [r for r in recs if r["path_taken"] != "escalated"]
        p_esc = len(escalated) / max(1, len(recs))

        cov_count = sum(1 for r in answerable if r["complete_coverage"])
        hard_cov_count = sum(1 for r in hard if r["complete_coverage"])
        direct_fast_count = sum(1 for r in direct if r["path_taken"] == "fast")

        # Quarantined synthetic cost projection + exact decomposition check
        mean_sim_cost = sum(r["simulated_cost_usd"] for r in recs) / max(1, len(recs))
        mean_fast_sim = (
            sum(r["simulated_cost_usd"] for r in fast) / len(fast) if fast else 0.0
        )
        mean_esc_sim = (
            sum(r["simulated_cost_usd"] for r in escalated) / len(escalated) if escalated else 0.0
        )
        decomp_sim = (1.0 - p_esc) * mean_fast_sim + p_esc * mean_esc_sim

        # Live-only metrics (strictly None when offline!)
        if is_live:
            supp_ok = sum(
                1 for r in answerable if r["live_grade"] and r["live_grade"]["supported_correct"]
            )
            hard_supp_ok = sum(
                1 for r in hard if r["live_grade"] and r["live_grade"]["supported_correct"]
            )
            false_ans = sum(
                1 for r in unanswerable if r["live_grade"] and r["live_grade"]["false_answer"]
            )
            corr_abs = sum(
                1 for r in unanswerable if r["live_grade"] and r["live_grade"]["correct_abstention"]
            )
            cit_valid_n = sum(
                1 for r in recs if r["live_grade"] and r["live_grade"]["citation_valid"]
            )
            total_live_usd = sum((r["live_cost_usd"] or 0.0) for r in recs)
            mean_live_usd = total_live_usd / max(1, len(recs))
            mean_fast_live = (
                sum((r["live_cost_usd"] or 0.0) for r in fast) / len(fast) if fast else 0.0
            )
            mean_esc_live = (
                sum((r["live_cost_usd"] or 0.0) for r in escalated) / len(escalated)
                if escalated
                else 0.0
            )
            cost_per_correct = (total_live_usd / supp_ok) if supp_ok > 0 else None
            live_block: dict[str, Any] = {
                "supported_accuracy_count": supp_ok,
                "supported_accuracy_pct": round(100.0 * supp_ok / max(1, len(answerable)), 2),
                "hard_supported_accuracy_count": hard_supp_ok,
                "hard_supported_accuracy_pct": round(100.0 * hard_supp_ok / max(1, len(hard)), 2),
                "false_answers_count": false_ans,
                "false_answers_pct": round(100.0 * false_ans / max(1, len(unanswerable)), 2),
                "correct_abstentions_count": corr_abs,
                "correct_abstentions_pct": round(100.0 * corr_abs / max(1, len(unanswerable)), 2),
                "citation_validity_pct": round(100.0 * cit_valid_n / max(1, len(recs)), 2),
                "mean_live_cost_usd": round(mean_live_usd, 8),
                "mean_fast_live_cost_usd": round(mean_fast_live, 8),
                "mean_escalated_live_cost_usd": round(mean_esc_live, 8),
                "cost_per_correct_supported_usd": (
                    round(cost_per_correct, 8) if cost_per_correct is not None else None
                ),
            }
        else:
            live_block = {
                "status": "unmeasured_offline",
                "supported_accuracy_pct": None,
                "hard_supported_accuracy_pct": None,
                "false_answers_pct": None,
                "correct_abstentions_pct": None,
                "citation_validity_pct": None,
                "mean_live_cost_usd": None,
                "cost_per_correct_supported_usd": None,
            }

        # Category breakdown
        cat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            cat_groups[r["category"]].append(r)
        by_category: dict[str, dict[str, Any]] = {}
        for cat, crecs in sorted(cat_groups.items()):
            c_ans = [r for r in crecs if not r["expect_abstain"]]
            c_cov = sum(1 for r in c_ans if r["complete_coverage"])
            c_esc = sum(1 for r in crecs if r["path_taken"] == "escalated")
            by_category[cat] = {
                "n": len(crecs),
                "answerable_n": len(c_ans),
                "complete_coverage_count": c_cov,
                "complete_coverage_pct": (
                    round(100.0 * c_cov / len(c_ans), 1) if c_ans else None
                ),
                "mean_evidence_recall": round(
                    sum(r["evidence_recall"] for r in c_ans) / len(c_ans), 4
                )
                if c_ans
                else None,
                "escalation_count": c_esc,
                "escalation_pct": round(100.0 * c_esc / len(crecs), 1),
                "mean_packed_tokens": round(
                    sum(r["packed_context_tokens"] for r in crecs) / len(crecs), 1
                ),
            }

        failure_counts = Counter(r["failure_bucket"] for r in recs if r["failure_bucket"] is not None)

        mode_summaries[m] = {
            "sample_size": len(recs),
            "answerable_n": len(answerable),
            "unanswerable_n": len(unanswerable),
            "hard_n": len(hard),
            "evidence_recall_mean": round(
                sum(r["evidence_recall"] for r in answerable) / max(1, len(answerable)), 4
            ),
            "complete_coverage_count": cov_count,
            "complete_coverage_pct": round(100.0 * cov_count / max(1, len(answerable)), 2),
            "hard_complete_coverage_count": hard_cov_count,
            "hard_complete_coverage_pct": round(100.0 * hard_cov_count / max(1, len(hard)), 2),
            "escalation_count": len(escalated),
            "escalation_rate_pct": round(100.0 * p_esc, 2),
            "direct_fast_path_count": direct_fast_count,
            "direct_fast_path_pct": round(100.0 * direct_fast_count / max(1, len(direct)), 2),
            "mean_packed_tokens": round(
                sum(r["packed_context_tokens"] for r in recs) / max(1, len(recs)), 1
            ),
            "mean_input_tokens": round(
                sum(r["total_generation_input_tokens"] for r in recs) / max(1, len(recs)), 1
            ),
            "mean_output_tokens": round(
                sum(r["total_generation_output_tokens"] for r in recs) / max(1, len(recs)), 1
            ),
            "kv_cache_hit_rate_pct": round(
                100.0
                * sum(r["total_cached_input_tokens"] for r in recs)
                / max(1, sum(r["total_generation_input_tokens"] for r in recs)),
                2,
            ),
            "total_folded_tokens_saved": sum(r.get("folded_tokens_saved", 0) for r in recs),
            "mean_llm_calls": round(
                sum((r["planner_calls"] + r["answer_calls"]) for r in recs) / max(1, len(recs)), 3
            ),
            "warm_p50_ms": _percentile([r["warm_latency_ms"] for r in recs], 50),
            "warm_p95_ms": _percentile([r["warm_latency_ms"] for r in recs], 95),
            "retrieval_p50_ms": _percentile([r["retrieval_and_traversal_ms"] for r in recs], 50),
            "retrieval_p95_ms": _percentile([r["retrieval_and_traversal_ms"] for r in recs], 95),
            "cold_sample_size": len(cold_latencies[m]),
            "cold_p50_ms": _percentile(cold_latencies[m], 50),
            "cold_p95_ms": _percentile(cold_latencies[m], 95),
            "failure_taxonomy": dict(sorted(failure_counts.items())),
            "live_metrics": live_block,
            "simulated_cost_estimate": {
                "note": "Quarantined token-based synthetic projection using configured model rates, not live billing.",
                "pricing_model": config.models.answer_model,
                "mean_usd": round(mean_sim_cost, 8),
                "mean_fast_usd": round(mean_fast_sim, 8),
                "mean_escalated_usd": round(mean_esc_sim, 8),
                "decomposition_check_usd": round(decomp_sim, 8),
                "decomposition_delta_usd": round(abs(mean_sim_cost - decomp_sim), 10),
            },
            "by_category": by_category,
        }

    # Paired hybrid vs adaptive comparison & break-even escalation math
    paired: dict[str, Any] = {}
    if "hybrid" in by_mode_records and "adaptive" in by_mode_records:
        h_map = {r["id"]: r for r in by_mode_records["hybrid"]}
        a_map = {r["id"]: r for r in by_mode_records["adaptive"]}
        fixed = regressed = both_ok = both_fail = missed_esc = wasted_esc = 0
        for qid, hr in h_map.items():
            ar = a_map[qid]
            if hr["expect_abstain"]:
                continue
            h_ok = (
                bool(hr["live_grade"]["supported_correct"])
                if is_live and hr["live_grade"]
                else bool(hr["complete_coverage"])
            )
            a_ok = (
                bool(ar["live_grade"]["supported_correct"])
                if is_live and ar["live_grade"]
                else bool(ar["complete_coverage"])
            )
            if not h_ok and a_ok:
                fixed += 1
            elif h_ok and not a_ok:
                regressed += 1
            elif h_ok and a_ok:
                both_ok += 1
            else:
                both_fail += 1
            if not h_ok and ar["path_taken"] == "fast":
                missed_esc += 1
            if ar["path_taken"] == "escalated" and (h_ok or not a_ok):
                wasted_esc += 1

        # Compute cost ratio & break-even escalation rate p for 1.0x and 1.5x flat hybrid
        h_sum = mode_summaries["hybrid"]
        a_sum = mode_summaries["adaptive"]
        h_cost = (
            h_sum["live_metrics"]["mean_live_cost_usd"]
            if is_live
            else h_sum["simulated_cost_estimate"]["mean_usd"]
        )
        a_cost = (
            a_sum["live_metrics"]["mean_live_cost_usd"]
            if is_live
            else a_sum["simulated_cost_estimate"]["mean_usd"]
        )
        a_fast = (
            a_sum["live_metrics"]["mean_fast_live_cost_usd"]
            if is_live
            else a_sum["simulated_cost_estimate"]["mean_fast_usd"]
        )
        a_esc = (
            a_sum["live_metrics"]["mean_escalated_live_cost_usd"]
            if is_live
            else a_sum["simulated_cost_estimate"]["mean_escalated_usd"]
        )
        ratio = round(a_cost / h_cost, 3) if (h_cost and h_cost > 0 and a_cost is not None) else None
        denom = (a_esc - a_fast) if (a_esc is not None and a_fast is not None) else 0.0
        be_1_0 = (
            round(max(0.0, min(1.0, (h_cost - a_fast) / denom)), 4)
            if (denom > 1e-12 and h_cost is not None and a_fast is not None)
            else None
        )
        be_1_5 = (
            round(max(0.0, min(1.0, (1.5 * h_cost - a_fast) / denom)), 4)
            if (denom > 1e-12 and h_cost is not None and a_fast is not None)
            else None
        )
        paired = {
            "basis": "live_supported_accuracy" if is_live else "complete_evidence_coverage",
            "fixed": fixed,
            "regressed": regressed,
            "both_ok": both_ok,
            "both_fail": both_fail,
            "missed_escalations": missed_esc,
            "wasted_escalations": wasted_esc,
            "cost_basis": "live_usd" if is_live else "simulated_token_projection",
            "adaptive_vs_hybrid_cost_ratio": ratio,
            "within_1_5x_target": (ratio <= 1.5) if ratio is not None else None,
            "break_even_p_for_1_0x_hybrid": be_1_0,
            "break_even_p_for_1_5x_hybrid": be_1_5,
        }

    # Build Pareto summary across modes
    pareto_rows = []
    for m in active_modes:
        ms = mode_summaries[m]
        pareto_rows.append(
            {
                "mode": m,
                "complete_coverage_pct": ms["complete_coverage_pct"],
                "hard_complete_coverage_pct": ms["hard_complete_coverage_pct"],
                "supported_accuracy_pct": ms["live_metrics"]["supported_accuracy_pct"],
                "mean_packed_tokens": ms["mean_packed_tokens"],
                "mean_cost_usd": (
                    ms["live_metrics"]["mean_live_cost_usd"]
                    if is_live
                    else ms["simulated_cost_estimate"]["mean_usd"]
                ),
                "cost_basis": "live_usd" if is_live else "simulated_token_projection",
                "warm_p95_ms": ms["warm_p95_ms"],
            }
        )

    # Paired bootstrap 95% confidence intervals (5,000 resamples) for adaptive vs key baselines
    bootstrap_comparisons: dict[str, Any] = {}
    if "adaptive" in by_mode_records:
        a_recs = {r["id"]: r for r in by_mode_records["adaptive"]}
        for baseline in ("dense", "hybrid", "hybrid_matched", "deep"):
            if baseline not in by_mode_records:
                continue
            b_recs = {r["id"]: r for r in by_mode_records[baseline]}
            ans_ids = [qid for qid, rec in a_recs.items() if not rec["expect_abstain"]]
            all_ids = list(a_recs.keys())
            comp: dict[str, Any] = {
                "complete_coverage": paired_bootstrap_ci(
                    [1.0 if a_recs[q]["complete_coverage"] else 0.0 for q in ans_ids],
                    [1.0 if b_recs[q]["complete_coverage"] else 0.0 for q in ans_ids],
                ),
                "evidence_recall": paired_bootstrap_ci(
                    [float(a_recs[q]["evidence_recall"]) for q in ans_ids],
                    [float(b_recs[q]["evidence_recall"]) for q in ans_ids],
                ),
                "packed_tokens": paired_bootstrap_ci(
                    [float(a_recs[q]["packed_context_tokens"]) for q in all_ids],
                    [float(b_recs[q]["packed_context_tokens"]) for q in all_ids],
                ),
            }
            if is_live:
                comp["supported_accuracy"] = paired_bootstrap_ci(
                    [1.0 if (a_recs[q]["live_grade"] and a_recs[q]["live_grade"]["supported_correct"]) else 0.0 for q in ans_ids],
                    [1.0 if (b_recs[q]["live_grade"] and b_recs[q]["live_grade"]["supported_correct"]) else 0.0 for q in ans_ids],
                )
            bootstrap_comparisons[f"adaptive_vs_{baseline}"] = comp

    try:
        ds_display = str(ds_path.relative_to(Path.cwd().resolve()))
    except ValueError:
        ds_display = ds_path.name
    example_provider = (
        "anthropic" if "claude" in config.models.answer_model.lower() else "openai_compatible"
    )
    live_command = (
        f"RAG_LLM_PROVIDER={example_provider} RAG_LLM_MODEL={config.models.answer_model} "
        f"RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./{ds_display} --db {store.db_path} "
        f"--modes {','.join(active_modes)}"
    )

    summary: dict[str, Any] = {
        "metadata": {
            "dataset_path": f"./{ds_display}",
            "dataset_sha256": _sha256_file(ds_path),
            "config_sha256": config.canonical_sha256(),
            "corpus_sha256": _sha256_corpus(store),
            "embedding_model": embedder.model_name,
            "tokenizer_id": token_counter.tokenizer_id,
            "adapter_type": chat_model.adapter_type,
            "cassette_mode": cassette_mode,
            "cassette_hits": cassette_wrapper.hits if cassette_wrapper else 0,
            "cassette_misses": cassette_wrapper.misses if cassette_wrapper else 0,
            "answer_model": config.models.answer_model,
            "planner_model": config.models.planner_model,
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "response_cache_enabled": False,
        },
        "modes": mode_summaries,
        "paired_hybrid_vs_adaptive": paired,
        "bootstrap_95_ci": bootstrap_comparisons,
        "pareto_frontier": pareto_rows,
        "live_eval_command": live_command,
    }

    # Write machine-readable artifacts and Markdown report
    per_q_file = out_path / "per_query.jsonl"
    with per_q_file.open("w", encoding="utf-8") as fh:
        for r in per_query_records:
            fh.write(json.dumps(r) + "\n")

    summary_file = out_path / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_file = out_path / "report.md"
    md_file.write_text(_render_markdown_report(summary, active_modes, is_live), encoding="utf-8")
    return summary


def _render_markdown_report(
    summary: dict[str, Any],
    modes: Sequence[QueryMode],
    is_live: bool,
) -> str:
    meta = summary["metadata"]
    lines = [
        "# Adaptive Hierarchical RAG Evaluation Report",
        "",
        f"- Adapter type: `{meta['adapter_type']}` (`{'live chat model' if is_live else 'offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline'}`)",
        f"- Embedding model: `{meta['embedding_model']}`",
        f"- Tokenizer: `{meta['tokenizer_id']}`",
        f"- Config SHA-256: `{meta['config_sha256'][:16]}`",
        f"- Dataset SHA-256: `{meta['dataset_sha256'][:16]}`",
        f"- Corpus SHA-256: `{meta['corpus_sha256'][:16]}`",
        "",
        "## Overall Retrieval, Routing, and Latency Comparison",
        "",
        "| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in modes:
        ms = summary["modes"][m]
        lines.append(
            f"| `{m}` | {ms['sample_size']} | {ms['evidence_recall_mean']:.3f} | "
            f"{ms['complete_coverage_count']}/{ms['answerable_n']} ({ms['complete_coverage_pct']:.1f}%) | "
            f"{ms['hard_complete_coverage_count']}/{ms['hard_n']} ({ms['hard_complete_coverage_pct']:.1f}%) | "
            f"{ms['escalation_count']}/{ms['sample_size']} ({ms['escalation_rate_pct']:.1f}%) | "
            f"{ms['direct_fast_path_count']} ({ms['direct_fast_path_pct']:.1f}%) | "
            f"{ms['mean_packed_tokens']:.1f} | {ms['warm_p50_ms']:.1f} | {ms['warm_p95_ms']:.1f} | {ms['cold_p95_ms']:.1f} |"
        )

    lines.extend(["", "## Category Complete-Coverage Breakdown", ""])
    first_cats = sorted(summary["modes"][modes[0]]["by_category"].keys())
    header = "| Category | " + " | ".join(f"`{m}`" for m in modes) + " |"
    sep = "|---|" + "|".join("---:" for _ in modes) + "|"
    lines.extend([header, sep])
    for cat in first_cats:
        cells = []
        for m in modes:
            cb = summary["modes"][m]["by_category"].get(cat, {})
            if cb.get("answerable_n", 0) > 0:
                cells.append(f"{cb['complete_coverage_count']}/{cb['answerable_n']} ({cb['complete_coverage_pct']:.1f}%)")
            else:
                cells.append(f"n={cb.get('n', 0)} (abstain)")
        lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## Root-Cause Failure Taxonomy", ""])
    lines.append("| Mode | Failure buckets |")
    lines.append("|---|---|")
    for m in modes:
        ft = summary["modes"][m]["failure_taxonomy"]
        ft_str = ", ".join(f"{k}: {v}" for k, v in ft.items()) if ft else "none"
        lines.append(f"| `{m}` | {ft_str} |")

    if summary.get("paired_hybrid_vs_adaptive"):
        p = summary["paired_hybrid_vs_adaptive"]
        lines.extend(
            [
                "",
                f"## Paired Comparison: `hybrid` vs `adaptive` (basis: `{p['basis']}`)",
                "",
                f"- Fixed (hybrid miss, adaptive hit): **{p['fixed']}**",
                f"- Regressed (hybrid hit, adaptive miss): **{p['regressed']}**",
                f"- Both hit: **{p['both_ok']}**",
                f"- Both missed: **{p['both_fail']}**",
                f"- Missed escalations: **{p['missed_escalations']}**",
                f"- Wasted escalations: **{p['wasted_escalations']}**",
                f"- Cost ratio (`adaptive / hybrid`, basis `{p['cost_basis']}`): **{p['adaptive_vs_hybrid_cost_ratio']}x** (within 1.5x target: `{p['within_1_5x_target']}`)",
                f"- Empirical break-even escalation rate `p` for 1.0x hybrid: `{p['break_even_p_for_1_0x_hybrid']}`",
                f"- Empirical break-even escalation rate `p` for 1.5x hybrid: `{p['break_even_p_for_1_5x_hybrid']}`",
            ]
        )

    if summary.get("bootstrap_95_ci"):
        lines.extend(
            [
                "",
                "## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)",
                "",
                "| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |",
                "|---|---|---:|---|---|",
            ]
        )
        for comp_name, metrics_map in summary["bootstrap_95_ci"].items():
            for metric_name, stats in metrics_map.items():
                lines.append(
                    f"| `{comp_name}` | `{metric_name}` | {stats['diff']:+.4f} | "
                    f"[{stats['ci_95_low']:+.4f}, {stats['ci_95_high']:+.4f}] | "
                    f"{stats['won']} / {stats['lost']} / {stats['tied']} |"
                )

    lines.extend(["", "## Generation Accuracy and Cost Accounting", ""])
    if is_live:
        lines.append("| Mode | Supported accuracy | Hard accuracy | False answers | Correct abstentions | Citation validity | Mean USD | Cost per correct USD |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in modes:
            lm = summary["modes"][m]["live_metrics"]
            lines.append(
                f"| `{m}` | {lm['supported_accuracy_count']} ({lm['supported_accuracy_pct']:.1f}%) | "
                f"{lm['hard_supported_accuracy_pct']:.1f}% | {lm['false_answers_pct']:.1f}% | "
                f"{lm['correct_abstentions_pct']:.1f}% | {lm['citation_validity_pct']:.1f}% | "
                f"${lm['mean_live_cost_usd']:.6f} | {lm['cost_per_correct_supported_usd']} |"
            )
    else:
        lines.extend(
            [
                "Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.",
                "",
                "### Quarantined Synthetic Token-Cost Projection (Not Live Billing)",
                "",
                "| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for m in modes:
            sc = summary["modes"][m]["simulated_cost_estimate"]
            lines.append(
                f"| `{m}` | `{sc['pricing_model']}` | ${sc['mean_usd']:.6f} | "
                f"${sc['mean_fast_usd']:.6f} | ${sc['mean_escalated_usd']:.6f} | ${sc['decomposition_check_usd']:.6f} |"
            )
        lines.extend(
            [
                "",
                "Run a real live-model evaluation with an explicit spend cap:",
                "",
                "```bash",
                summary["live_eval_command"],
                "```",
            ]
        )

    return "\n".join(lines) + "\n"
