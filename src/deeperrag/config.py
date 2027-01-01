"""Typed configuration, pricing table, and deterministic config hashing."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

QueryMode = Literal[
    "dense",
    "hybrid",
    "hybrid_matched",
    "adaptive",
    "adaptive_no_planner",
    "deep",
]

ALL_MODES: tuple[QueryMode, ...] = (
    "dense",
    "hybrid",
    "hybrid_matched",
    "adaptive",
    "adaptive_no_planner",
    "deep",
)


class StorageConfig(BaseModel):
    db_path: str = "./.rag/index.sqlite3"
    sqlite_journal_mode: Literal["AUTO", "WAL", "DELETE"] = "AUTO"
    vector_backend: Literal["auto", "numpy", "int8", "usearch"] = "auto"
    ann_threshold: int = 50_000


class ChunkingConfig(BaseModel):
    target_min_tokens: int = 350
    target_max_tokens: int = 600
    hard_max_tokens: int = 750
    overlap_tokens: int = 40
    parent_lead_max_tokens: int = 40
    header_footer_page_ratio: float = 0.60
    llm_summaries_enabled: bool = False
    row_level_tables: bool = True
    row_level_min_rows: int = 4
    row_level_max_rows: int = 10
    large_table_row_group_size: int = 12
    ocr_enabled: bool = False
    ocr_backend: Literal["docling", "tesseract", "auto"] = "docling"
    ocr_docling_engine: Literal["auto", "rapidocr", "easyocr", "tesseract"] = "auto"
    ocr_force_full_page: bool = True
    ocr_languages: list[str] = Field(default_factory=lambda: ["en"])


class EmbeddingsConfig(BaseModel):
    provider: Literal["fastembed", "openai_compatible", "voyage", "test_deterministic"] = "fastembed"
    model_name: str = "BAAI/bge-small-en-v1.5"
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = 45.0
    cache_dir: str = "~/.cache/deeperrag/models"
    batch_size: int = 32
    query_cache_size: int = 256


class RerankerConfig(BaseModel):
    enabled: bool = False
    provider: Literal["fastembed", "lexical"] = "fastembed"
    model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    top_n: int = 16


class RetrievalConfig(BaseModel):
    default_mode: QueryMode = "adaptive"
    candidates_per_channel: int = 30
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    fast_top_k: int = 8
    matched_top_k: int = 16
    fts_weight_title: float = 10.0
    fts_weight_heading: float = 5.0
    fts_weight_entities: float = 4.0
    fts_weight_body: float = 1.0
    elastic_fast_pack: bool = True
    elastic_min_spans: int = 2
    elastic_corroboration_spans: int = 1
    route_mode: Literal["auto", "boost", "filter", "off"] = "auto"
    route_docs: int = 3
    route_sure: float = 0.75
    route_boost_weight: float = 0.35
    card_name_bonus: float = 2.0
    card_year_bonus: float = 1.0
    glossary_expansion_enabled: bool = True
    glossary: dict[str, list[str]] = Field(default_factory=dict)
    heading_intent_boost: float = 0.12
    page_boost_weight: float = 0.08
    per_page_cap: int = 0
    fold_repeated_table_headers: bool = True


class RoutingConfig(BaseModel):
    enable_secondary_heuristics: bool = True
    min_top1_rrf_score: float = 0.012
    min_rank_margin_ratio: float = 0.05
    min_entity_coverage: float = 0.50
    max_boundary_sentences: int = 2


class TraversalConfig(BaseModel):
    max_rounds: int = 2
    max_additional_node_reads: int = 22
    search_nodes_k: int = 6
    children_limit: int = 6
    neighbor_radius: int = 1
    planner_enabled: bool = True
    planner_max_candidates: int = 8
    planner_max_selections: int = 3
    clue_chaining_enabled: bool = True
    max_bridging_clues: int = 3


class BudgetConfig(BaseModel):
    fast_context_tokens: int = 3000
    expanded_context_tokens: int = 6500
    max_rounds: int = 2
    max_additional_node_reads: int = 22
    planner_max_calls: int = 1
    planner_max_input_tokens: int = 800
    planner_max_output_tokens: int = 128
    answer_max_calls: int = 1
    answer_max_output_tokens: int = 3600
    total_generation_input_tokens: int = 9500
    deadline_seconds: float = 30.0
    max_cost_usd: float | None = None


class ModelsConfig(BaseModel):
    provider: Literal["offline", "openai_compatible", "anthropic"] = "offline"
    answer_model: str = "gpt-4o-mini"
    planner_model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 45.0
    temperature: float = 0.0
    max_retries: int = 1


class ModelPricing(BaseModel):
    input_per_1m: float
    cached_input_per_1m: float | None = None
    output_per_1m: float = 0.0


def default_pricing_table() -> dict[str, ModelPricing]:
    return {
        "gpt-4o-mini": ModelPricing(
            input_per_1m=0.15, cached_input_per_1m=0.075, output_per_1m=0.60
        ),
        "gpt-4.1-mini": ModelPricing(
            input_per_1m=0.40, cached_input_per_1m=0.10, output_per_1m=1.60
        ),
        "gpt-4.1-nano": ModelPricing(
            input_per_1m=0.10, cached_input_per_1m=0.025, output_per_1m=0.40
        ),
        "claude-haiku-5-5": ModelPricing(
            input_per_1m=1.00, cached_input_per_1m=0.10, output_per_1m=5.00
        ),
        "claude-haiku-4-5-20251001": ModelPricing(
            input_per_1m=1.00, cached_input_per_1m=0.10, output_per_1m=5.00
        ),
        "claude-sonnet-5-6": ModelPricing(
            input_per_1m=3.00, cached_input_per_1m=0.30, output_per_1m=15.00
        ),
        "claude-3-5-haiku-latest": ModelPricing(
            input_per_1m=0.80, cached_input_per_1m=0.08, output_per_1m=4.00
        ),
        "local-ollama": ModelPricing(
            input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0
        ),
        "BAAI/bge-small-en-v1.5": ModelPricing(
            input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0
        ),
        "BAAI/bge-base-en-v1.5": ModelPricing(
            input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0
        ),
        "BAAI/bge-large-en-v1.5": ModelPricing(
            input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0
        ),
        "BAAI/bge-m3": ModelPricing(
            input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0
        ),
        "voyage-finance-2": ModelPricing(
            input_per_1m=0.12, cached_input_per_1m=0.12, output_per_1m=0.0
        ),
        "voyage-3.5": ModelPricing(
            input_per_1m=0.06, cached_input_per_1m=0.06, output_per_1m=0.0
        ),
        "voyage-3.5-lite": ModelPricing(
            input_per_1m=0.02, cached_input_per_1m=0.02, output_per_1m=0.0
        ),
        "text-embedding-3-small": ModelPricing(
            input_per_1m=0.02, cached_input_per_1m=0.02, output_per_1m=0.0
        ),
        "text-embedding-3-large": ModelPricing(
            input_per_1m=0.13, cached_input_per_1m=0.13, output_per_1m=0.0
        ),
        "offline-test": ModelPricing(
            input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0
        ),
    }


class AppConfig(BaseModel):
    storage: StorageConfig = Field(default_factory=StorageConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    traversal: TraversalConfig = Field(default_factory=TraversalConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    pricing: dict[str, ModelPricing] = Field(default_factory=default_pricing_table)

    def resolve_pricing(self, model_name: str) -> ModelPricing | None:
        return self.pricing.get(model_name)

    def canonical_sha256(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def effective_max_cost_usd(self) -> float | None:
        if self.budget.max_cost_usd is None or self.budget.max_cost_usd <= 0.0:
            return None
        return self.budget.max_cost_usd


def resolve_sqlite_journal_mode(db_path: str | Path, configured: str) -> str:
    if configured in ("WAL", "DELETE"):
        return configured
    resolved = str(Path(db_path).expanduser().resolve())
    if resolved.startswith("/mnt/"):
        return "DELETE"
    return "WAL"


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        cfg = AppConfig()
    else:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        # Normalize 0.0 in TOML to None for unset optional max_cost_usd
        budget = raw.get("budget")
        if isinstance(budget, dict) and budget.get("max_cost_usd") == 0.0:
            budget["max_cost_usd"] = None
        cfg = AppConfig.model_validate(raw)

    # Environment overrides for provider configuration without storing secrets in config files
    if env_provider := os.environ.get("RAG_LLM_PROVIDER"):
        if env_provider in ("offline", "openai_compatible", "anthropic"):
            cfg.models.provider = env_provider  # type: ignore[assignment]
    if env_base := os.environ.get("RAG_LLM_BASE_URL"):
        cfg.models.base_url = env_base
    if env_model := os.environ.get("RAG_LLM_MODEL"):
        cfg.models.answer_model = env_model
    if env_planner := os.environ.get("RAG_PLANNER_MODEL"):
        cfg.models.planner_model = env_planner
    if env_key_var := os.environ.get("RAG_LLM_API_KEY_ENV"):
        cfg.models.api_key_env = env_key_var
    if env_emb_provider := os.environ.get("RAG_EMBED_PROVIDER"):
        if env_emb_provider in ("fastembed", "openai_compatible", "voyage", "test_deterministic"):
            cfg.embeddings.provider = env_emb_provider  # type: ignore[assignment]
    if env_emb_model := os.environ.get("RAG_EMBED_MODEL"):
        cfg.embeddings.model_name = env_emb_model
    if env_emb_base := os.environ.get("RAG_EMBED_BASE_URL"):
        cfg.embeddings.base_url = env_emb_base
    if env_emb_key := os.environ.get("RAG_EMBED_API_KEY_ENV"):
        cfg.embeddings.api_key_env = env_emb_key
    if env_vec_backend := os.environ.get("RAG_VECTOR_BACKEND"):
        if env_vec_backend in ("auto", "numpy", "int8", "usearch"):
            cfg.storage.vector_backend = env_vec_backend  # type: ignore[assignment]
    return cfg
