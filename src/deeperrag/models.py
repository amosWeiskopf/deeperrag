"""Typed domain models for indexing, retrieval, routing, traversal, grounding, and traces."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from deeperrag.config import QueryMode

ExtractionFlag = Literal[
    "ok",
    "image_only",
    "low_text_with_image",
    "garbled_encoding",
    "unreliable_table",
    "ocr_fallback",
]

NodeType = Literal["document", "section", "subsection", "table", "leaf"]

LinkType = Literal[
    "parent",
    "child",
    "sibling",
    "cross_ref",
    "overrides_or_amends",
    "footnote_of",
    "table_continuation",
]

ResponseStatus = Literal["answered", "insufficient_evidence", "budget_exceeded", "error"]
PathTaken = Literal["fast", "escalated", "abstained_pre_gen"]


class GapType(str, Enum):
    MISSING_SLOT = "MISSING_SLOT"
    UNRESOLVED_REFERENCE = "UNRESOLVED_REFERENCE"
    MISSING_DEFINITION = "MISSING_DEFINITION"
    INCOMPLETE_TABLE_OR_BOUNDARY = "INCOMPLETE_TABLE_OR_BOUNDARY"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    UNCERTAIN_RANKING = "UNCERTAIN_RANKING"


class DocumentRecord(BaseModel):
    doc_id: str
    source_path: str
    title: str
    file_type: Literal["pdf", "markdown", "text", "docx", "pptx", "html", "csv"]
    content_hash: str
    revision: int = 1
    doc_version: str | None = None
    effective_date: str | None = None
    tags: list[str] = Field(default_factory=list)
    page_count: int = 0
    flagged_pages: dict[str, list[int]] = Field(default_factory=dict)
    extraction_warnings: list[str] = Field(default_factory=list)


class TreeNode(BaseModel):
    node_id: str
    doc_id: str
    revision: int
    node_type: NodeType
    title: str
    heading_path: str
    parent_id: str | None = None
    order_index: int = 0
    start_locator: str
    end_locator: str
    start_page: int | None = None
    end_page: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    printed_page: str | None = None
    summary: str = ""
    search_text: str = ""
    entity_tags: str = ""
    token_count: int = 0
    extraction_flags: list[ExtractionFlag] = Field(default_factory=lambda: ["ok"])


class DocumentCard(BaseModel):
    doc_id: str
    title: str
    filename_words: str = ""
    top_headings: str = ""
    cover_text: str = ""
    covered_years: list[int] = Field(default_factory=list)
    card_text: str = ""


class SpanRecord(BaseModel):
    span_id: str
    node_id: str
    doc_id: str
    revision: int
    original_text: str
    locator: str
    start_page: int | None = None
    end_page: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    bbox: list[float] | None = None
    token_count: int = 0
    is_table: bool = False
    table_id: str | None = None
    table_meta: dict[str, Any] = Field(default_factory=dict)


class LinkRecord(BaseModel):
    link_id: str
    source_node_id: str
    target_node_id: str | None = None
    doc_id: str
    revision: int
    link_type: LinkType
    raw_target: str = ""
    context_clause: str = ""
    resolved: bool = True


class DefinitionRecord(BaseModel):
    def_id: str
    doc_id: str
    revision: int
    term: str
    normalized_term: str
    node_id: str
    span_id: str
    definition_text: str


class ScopeFilter(BaseModel):
    doc_ids: list[str] | None = None
    path_prefix: str | None = None
    tags: list[str] | None = None
    revisions: list[int] | None = None

    def is_empty(self) -> bool:
        return not (self.doc_ids or self.path_prefix or self.tags or self.revisions)


class NodeMeta(BaseModel):
    node_id: str
    doc_id: str
    doc_title: str
    revision: int
    node_type: NodeType
    title: str
    heading_path: str
    parent_id: str | None = None
    order_index: int = 0
    locator: str
    summary: str
    token_count: int
    span_ids: list[str] = Field(default_factory=list)
    score: float = 0.0
    extraction_flags: list[str] = Field(default_factory=list)


class EvidenceSpan(BaseModel):
    span_id: str
    node_id: str
    doc_id: str
    doc_title: str
    source_path: str
    revision: int
    doc_version: str | None = None
    effective_date: str | None = None
    heading_path: str
    locator: str
    start_page: int | None = None
    end_page: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    bbox: list[float] | None = None
    original_text: str
    token_count: int
    is_table: bool = False
    table_id: str | None = None
    table_meta: dict[str, Any] = Field(default_factory=dict)
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None
    source_channel: str = "hybrid"
    order_index: int = 0


class RequirementSlot(BaseModel):
    slot_id: str
    kind: Literal["entity", "period", "version", "attribute", "operand", "section_target"]
    value: str
    normalized: str
    required: bool = True


class QueryRequirements(BaseModel):
    question: str
    query_type: Literal["lookup", "comparison", "calculation", "boolean_or_existence", "synthesis"]
    entities: list[str] = Field(default_factory=list)
    attributes: list[str] = Field(default_factory=list)
    periods: list[str] = Field(default_factory=list)
    versions: list[str] = Field(default_factory=list)
    operands: list[str] = Field(default_factory=list)
    calc_op: str | None = None
    target_unit: str | None = None
    explicit_targets: list[str] = Field(default_factory=list)
    slots: list[RequirementSlot] = Field(default_factory=list)
    is_open_ended: bool = False


class Gap(BaseModel):
    gap_type: GapType
    reason_code: str
    description: str
    missing_item: str
    source_node_id: str | None = None
    target_node_id: str | None = None
    raw_target: str | None = None
    is_structural_impossibility: bool = False
    conflicting_span_ids: list[str] = Field(default_factory=list)


class EvidenceCheckResult(BaseModel):
    gaps: list[Gap] = Field(default_factory=list)
    slot_bindings: dict[str, list[str]] = Field(default_factory=dict)
    bound_span_ids: list[str] = Field(default_factory=list)
    conflict_span_ids: list[str] = Field(default_factory=list)
    has_critical_gap: bool = False
    has_structural_impossibility: bool = False
    impossibility_reasons: list[str] = Field(default_factory=list)


class CalculationInput(BaseModel):
    name: str
    value: str
    unit: str = ""
    span_id: str
    quote: str


class CalculationResult(BaseModel):
    label: str
    op: str
    inputs: list[CalculationInput]
    result: str
    unit: str = ""
    verified: bool = True
    error: str | None = None


class CitationEvidence(BaseModel):
    span_id: str
    quote: str


class Claim(BaseModel):
    text: str
    evidence: list[CitationEvidence] = Field(default_factory=list)


class VerifiedCitation(BaseModel):
    span_id: str
    node_id: str
    doc_id: str
    doc_title: str
    revision: int
    locator: str
    bbox: list[float] | None = None
    quote: str
    char_start: int
    char_end: int


class CallUsage(BaseModel):
    role: Literal["embedding", "reranker", "planner", "answer"]
    model: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    provider_reported: bool = False
    cost_usd: float | None = None
    latency_ms: float = 0.0
    is_retry: bool = False
    succeeded: bool = True


class UsageSummary(BaseModel):
    adapter_type: Literal["live", "offline_test"] = "offline_test"
    tokenizer_id: str = ""
    embedding_calls: int = 0
    embedding_tokens: int = 0
    embedding_cost_usd: float | None = 0.0
    reranker_calls: int = 0
    planner_calls: int = 0
    planner_input_tokens: int = 0
    planner_output_tokens: int = 0
    planner_cost_usd: float | None = 0.0
    answer_calls: int = 0
    answer_input_tokens: int = 0
    answer_cached_input_tokens: int = 0
    answer_output_tokens: int = 0
    answer_cost_usd: float | None = 0.0
    total_generation_input_tokens: int = 0
    total_generation_output_tokens: int = 0
    total_cached_input_tokens: int = 0
    total_uncached_input_tokens: int = 0
    kv_cache_hit_rate_pct: float = 0.0
    folded_tokens_saved: int = 0
    total_cost_usd: float | None = 0.0
    has_estimated_counts: bool = False
    has_unknown_cost: bool = False
    rounds_used: int = 0
    additional_node_reads: int = 0
    packed_context_tokens: int = 0
    packed_span_count: int = 0
    calls: list[CallUsage] = Field(default_factory=list)


class StageTimings(BaseModel):
    analyze_ms: float = 0.0
    embed_ms: float = 0.0
    initial_retrieve_ms: float = 0.0
    evidence_check_ms: float = 0.0
    traversal_ms: float = 0.0
    packing_ms: float = 0.0
    pre_calc_ms: float = 0.0
    generation_ms: float = 0.0
    validation_ms: float = 0.0
    total_ms: float = 0.0


class DebugTrace(BaseModel):
    requirements: dict[str, Any] = Field(default_factory=dict)
    routed_doc_ids: list[str] = Field(default_factory=list)
    route_decision: str = "off"
    glossary_expansions: list[str] = Field(default_factory=list)
    token_overflow_calibrated: bool = False
    initial_span_ids: list[str] = Field(default_factory=list)
    initial_gaps: list[dict[str, Any]] = Field(default_factory=list)
    traversal_actions: list[dict[str, Any]] = Field(default_factory=list)
    bridging_clues: list[str] = Field(default_factory=list)
    visited_node_ids: list[str] = Field(default_factory=list)
    planner_called: bool = False
    planner_candidate_ids: list[str] = Field(default_factory=list)
    planner_selected_ids: list[str] = Field(default_factory=list)
    packed_span_ids: list[str] = Field(default_factory=list)
    post_pack_gaps: list[dict[str, Any]] = Field(default_factory=list)


class ContextPackItem(BaseModel):
    span_id: str
    node_id: str
    doc_id: str
    doc_title: str
    revision: int
    heading_path: str
    locator: str
    bbox: list[float] | None = None
    token_count: int
    source_channel: str
    original_text: str


class ContextPack(BaseModel):
    task: str
    mode: QueryMode
    path_taken: PathTaken
    budget_tokens: int
    token_count: int
    folded_tokens_saved: int = 0
    span_count: int
    routed_doc_ids: list[str] = Field(default_factory=list)
    route_decision: str = "off"
    escalation_reasons: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    stop_reason: str = "fast_path_sufficient"
    items: list[ContextPackItem] = Field(default_factory=list)
    rendered_text: str = ""
    timings: StageTimings = Field(default_factory=StageTimings)
    debug_trace: DebugTrace | None = None


class AuditEntry(BaseModel):
    audit_id: int
    timestamp_utc: str
    client: str
    tool: str
    params: dict[str, Any] = Field(default_factory=dict)
    returned_ids: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class QueryResponse(BaseModel):
    status: ResponseStatus
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    citations: list[VerifiedCitation] = Field(default_factory=list)
    calculations: list[CalculationResult] = Field(default_factory=list)
    mode: QueryMode
    path_taken: PathTaken
    escalation_reasons: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    stop_reason: str = "fast_path_sufficient"
    extraction_warnings: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    usage: UsageSummary = Field(default_factory=UsageSummary)
    timings: StageTimings = Field(default_factory=StageTimings)
    debug_trace: DebugTrace | None = None


class IngestReport(BaseModel):
    docs_added: int = 0
    docs_updated: int = 0
    docs_unchanged: int = 0
    docs_deleted: int = 0
    nodes_created: int = 0
    spans_created: int = 0
    links_created: int = 0
    definitions_created: int = 0
    embedding_tokens: int = 0
    vectors_reused: int = 0
    vectors_embedded: int = 0
    embedding_ms: float = 0.0
    total_ms: float = 0.0
    extraction_warnings: list[str] = Field(default_factory=list)
    index_summary_llm_cost_usd: float = 0.0
