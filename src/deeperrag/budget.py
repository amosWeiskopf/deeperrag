"""Enforceable per-request budget ledger and provider-aware cost accounting."""

from __future__ import annotations

import time
from typing import Literal

from deeperrag.config import AppConfig, ModelPricing
from deeperrag.models import CallUsage, UsageSummary


class BudgetExceededError(Exception):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


class BudgetLedger:
    """Enforces token, call, round, node-read, deadline, and USD caps prior to dispatch."""

    def __init__(
        self,
        config: AppConfig,
        tokenizer_id: str,
        adapter_type: Literal["live", "offline_test"],
        max_cost_usd_override: float | None = None,
    ) -> None:
        self.config = config
        self.budget = config.budget
        self.tokenizer_id = tokenizer_id
        self.adapter_type = adapter_type
        self.max_cost_usd = (
            max_cost_usd_override
            if max_cost_usd_override is not None
            else config.effective_max_cost_usd()
        )
        self.start_monotonic = time.monotonic()

        self.rounds_used = 0
        self.additional_node_reads = 0
        self.planner_calls = 0
        self.answer_calls = 0
        self.total_generation_input_tokens = 0
        self.total_generation_output_tokens = 0
        self.packed_context_tokens = 0
        self.packed_span_count = 0
        self.folded_tokens_saved = 0

        self._known_cost_usd = 0.0
        self._has_unknown_cost = False
        self._has_estimated_counts = False
        self.calls: list[CallUsage] = []

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_monotonic

    def check_deadline(self) -> None:
        if self.budget.deadline_seconds > 0 and self.elapsed_seconds() > self.budget.deadline_seconds:
            raise BudgetExceededError(
                "deadline_exceeded",
                f"Request exceeded deadline of {self.budget.deadline_seconds:.1f}s.",
            )

    def can_start_round(self) -> tuple[bool, str]:
        try:
            self.check_deadline()
        except BudgetExceededError as exc:
            return False, exc.reason
        if self.rounds_used >= self.budget.max_rounds:
            return False, "round_limit"
        if self.additional_node_reads >= self.budget.max_additional_node_reads:
            return False, "node_read_limit"
        return True, "ok"

    def consume_round(self) -> None:
        ok, reason = self.can_start_round()
        if not ok:
            raise BudgetExceededError(reason, f"Cannot start expansion round: {reason}")
        self.rounds_used += 1

    def remaining_node_reads(self) -> int:
        return max(0, self.budget.max_additional_node_reads - self.additional_node_reads)

    def consume_node_reads(self, count: int) -> int:
        self.check_deadline()
        allowed = min(max(0, count), self.remaining_node_reads())
        self.additional_node_reads += allowed
        return allowed

    def _compute_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> float | None:
        pricing: ModelPricing | None = self.config.resolve_pricing(model)
        if pricing is None:
            return None
        cached = min(max(0, cached_input_tokens), max(0, input_tokens))
        uncached = max(0, input_tokens - cached)
        cached_rate = (
            pricing.cached_input_per_1m
            if pricing.cached_input_per_1m is not None
            else pricing.input_per_1m
        )
        usd = (
            (uncached * pricing.input_per_1m)
            + (cached * cached_rate)
            + (max(0, output_tokens) * pricing.output_per_1m)
        ) / 1_000_000.0
        return usd

    def _worst_case_cost(self, model: str, input_tokens: int, max_output_tokens: int) -> float | None:
        return self._compute_cost(model, input_tokens, max_output_tokens, cached_input_tokens=0)

    def can_afford_planner(
        self,
        planner_input_tokens: int,
        reserved_answer_input_tokens: int,
        planner_model: str,
        answer_model: str,
    ) -> tuple[bool, str]:
        try:
            self.check_deadline()
        except BudgetExceededError as exc:
            return False, exc.reason

        if self.planner_calls >= self.budget.planner_max_calls:
            return False, "planner_call_limit"
        if planner_input_tokens > self.budget.planner_max_input_tokens:
            return False, "planner_input_limit"

        projected_total_input = (
            self.total_generation_input_tokens + planner_input_tokens + reserved_answer_input_tokens
        )
        if projected_total_input > self.budget.total_generation_input_tokens:
            return False, "budget_reserved_for_answer"

        if self.max_cost_usd is not None:
            planner_worst = self._worst_case_cost(
                planner_model, planner_input_tokens, self.budget.planner_max_output_tokens
            )
            answer_worst = self._worst_case_cost(
                answer_model, reserved_answer_input_tokens, self.budget.answer_max_output_tokens
            )
            if planner_worst is None or answer_worst is None:
                return False, "unpriced_model_under_cost_cap"
            if self._known_cost_usd + planner_worst + answer_worst > self.max_cost_usd:
                return False, "budget_reserved_for_answer"

        return True, "ok"

    def check_pre_dispatch(
        self,
        role: Literal["planner", "answer"],
        model: str,
        input_tokens: int,
        max_output_tokens: int,
        is_retry: bool = False,
    ) -> None:
        self.check_deadline()
        if role == "planner":
            if not is_retry and self.planner_calls >= self.budget.planner_max_calls:
                raise BudgetExceededError("planner_call_limit", "Planner call cap reached.")
            if input_tokens > self.budget.planner_max_input_tokens:
                raise BudgetExceededError(
                    "planner_input_limit",
                    f"Planner input {input_tokens} exceeds cap {self.budget.planner_max_input_tokens}.",
                )
            if max_output_tokens > self.budget.planner_max_output_tokens:
                raise BudgetExceededError(
                    "planner_output_limit",
                    f"Planner output {max_output_tokens} exceeds cap {self.budget.planner_max_output_tokens}.",
                )
        else:
            if not is_retry and self.answer_calls >= self.budget.answer_max_calls:
                raise BudgetExceededError("answer_call_limit", "Answer call cap reached.")
            if max_output_tokens > self.budget.answer_max_output_tokens:
                raise BudgetExceededError(
                    "answer_output_limit",
                    f"Answer output {max_output_tokens} exceeds cap {self.budget.answer_max_output_tokens}.",
                )

        if self.total_generation_input_tokens + input_tokens > self.budget.total_generation_input_tokens:
            raise BudgetExceededError(
                "total_input_token_limit",
                (
                    f"Projected total generation input "
                    f"{self.total_generation_input_tokens + input_tokens} exceeds cap "
                    f"{self.budget.total_generation_input_tokens}."
                ),
            )

        if self.max_cost_usd is not None:
            worst = self._worst_case_cost(model, input_tokens, max_output_tokens)
            if worst is None:
                raise BudgetExceededError(
                    "unpriced_model_under_cost_cap",
                    f"Refused unpriced call for model '{model}' while hard cost cap is active.",
                )
            if self._known_cost_usd + worst > self.max_cost_usd:
                raise BudgetExceededError(
                    "max_cost_usd_exceeded",
                    (
                        f"Projected spend ${self._known_cost_usd + worst:.6f} exceeds "
                        f"hard cap ${self.max_cost_usd:.6f}."
                    ),
                )

    def record_embedding(self, model: str, input_tokens: int, latency_ms: float) -> None:
        cost = self._compute_cost(model, input_tokens, 0)
        if cost is None:
            self._has_unknown_cost = True
        else:
            self._known_cost_usd += cost
        self.calls.append(
            CallUsage(
                role="embedding",
                model=model,
                input_tokens=input_tokens,
                output_tokens=0,
                provider_reported=False,
                cost_usd=cost,
                latency_ms=latency_ms,
                succeeded=True,
            )
        )

    def record_reranker(self, model: str, pairs_count: int, latency_ms: float) -> None:
        self.calls.append(
            CallUsage(
                role="reranker",
                model=model,
                input_tokens=pairs_count,
                output_tokens=0,
                provider_reported=False,
                cost_usd=0.0,
                latency_ms=latency_ms,
                succeeded=True,
            )
        )

    def record_llm_call(
        self,
        role: Literal["planner", "answer"],
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int,
        provider_reported: bool,
        latency_ms: float,
        is_retry: bool = False,
        succeeded: bool = True,
    ) -> None:
        if role == "planner":
            self.planner_calls += 1
        else:
            self.answer_calls += 1

        self.total_generation_input_tokens += max(0, input_tokens)
        self.total_generation_output_tokens += max(0, output_tokens)
        if not provider_reported:
            self._has_estimated_counts = True

        cost = self._compute_cost(model, input_tokens, output_tokens, cached_input_tokens)
        if cost is None:
            self._has_unknown_cost = True
        else:
            self._known_cost_usd += cost

        self.calls.append(
            CallUsage(
                role=role,
                model=model,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                provider_reported=provider_reported,
                cost_usd=cost,
                latency_ms=latency_ms,
                is_retry=is_retry,
                succeeded=succeeded,
            )
        )

    def to_usage_summary(self) -> UsageSummary:
        emb_calls = [c for c in self.calls if c.role == "embedding"]
        rer_calls = [c for c in self.calls if c.role == "reranker"]
        pln_calls = [c for c in self.calls if c.role == "planner"]
        ans_calls = [c for c in self.calls if c.role == "answer"]

        def _sum_cost(items: list[CallUsage]) -> float | None:
            if any(c.cost_usd is None for c in items):
                return None
            return round(sum(c.cost_usd or 0.0 for c in items), 8)

        total_cached = sum(c.cached_input_tokens for c in pln_calls + ans_calls)
        total_gen_in = sum(c.input_tokens for c in pln_calls + ans_calls)
        kv_hit_pct = round(100.0 * total_cached / total_gen_in, 2) if total_gen_in > 0 else 0.0
        total_cost = None if self._has_unknown_cost else round(self._known_cost_usd, 8)

        return UsageSummary(
            adapter_type=self.adapter_type,
            tokenizer_id=self.tokenizer_id,
            embedding_calls=len(emb_calls),
            embedding_tokens=sum(c.input_tokens for c in emb_calls),
            embedding_cost_usd=_sum_cost(emb_calls),
            reranker_calls=len(rer_calls),
            planner_calls=len(pln_calls),
            planner_input_tokens=sum(c.input_tokens for c in pln_calls),
            planner_output_tokens=sum(c.output_tokens for c in pln_calls),
            planner_cost_usd=_sum_cost(pln_calls),
            answer_calls=len(ans_calls),
            answer_input_tokens=sum(c.input_tokens for c in ans_calls),
            answer_cached_input_tokens=sum(c.cached_input_tokens for c in ans_calls),
            answer_output_tokens=sum(c.output_tokens for c in ans_calls),
            answer_cost_usd=_sum_cost(ans_calls),
            total_generation_input_tokens=total_gen_in,
            total_generation_output_tokens=sum(c.output_tokens for c in pln_calls + ans_calls),
            total_cached_input_tokens=total_cached,
            total_uncached_input_tokens=max(0, total_gen_in - total_cached),
            kv_cache_hit_rate_pct=kv_hit_pct,
            folded_tokens_saved=self.folded_tokens_saved,
            total_cost_usd=total_cost,
            has_estimated_counts=self._has_estimated_counts,
            has_unknown_cost=self._has_unknown_cost,
            rounds_used=self.rounds_used,
            additional_node_reads=self.additional_node_reads,
            packed_context_tokens=self.packed_context_tokens,
            packed_span_count=self.packed_span_count,
            calls=list(self.calls),
        )
