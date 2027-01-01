"""High-level Python SDK facade for deeperrag."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

from deeperrag.cards import RoutedDocument
from deeperrag.config import AppConfig, QueryMode, load_config
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.models import (
    ContextPack,
    IngestReport,
    QueryResponse,
    ScopeFilter,
)
from deeperrag.providers import build_chat_model, build_embedder, build_reranker
from deeperrag.providers.base import ChatModel, Embedder, Reranker
from deeperrag.store import IndexStore
from deeperrag.tokens import BpeTokenCounter


class DeeperRAG:
    """Three-line Python SDK wrapping local SQLite storage, ingestion, retrieval, and grounded QA.

    Example:
        with DeeperRAG("./index.sqlite3", provider="anthropic", model="claude-haiku-5-5") as rag:
            rag.ingest("./docs")
            pack = rag.context("How long are Enterprise logs kept?", budget=1200)
            resp = rag.ask("What was FY2022 operating income?")
    """

    def __init__(
        self,
        db_path: str | Path = "./.rag/index.sqlite3",
        *,
        config: AppConfig | str | Path | None = None,
        provider: Literal["offline", "anthropic", "openai_compatible"] | None = None,
        model: str | None = None,
        planner_model: str | None = None,
        embed_provider: Literal["fastembed", "openai_compatible", "voyage", "test_deterministic"] | None = None,
        embed_model: str | None = None,
        vector_backend: Literal["auto", "numpy", "int8", "usearch"] | None = None,
        read_only: bool = False,
        rerank: bool | None = None,
        ocr: bool | None = None,
        embedder: Embedder | None = None,
        chat_model: ChatModel | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        if isinstance(config, AppConfig):
            cfg = config.model_copy(deep=True)
        elif config is not None:
            cfg = load_config(config)
        else:
            cfg = load_config(None)

        cfg.storage.db_path = str(Path(db_path))
        if vector_backend is not None:
            cfg.storage.vector_backend = vector_backend
        if provider is not None:
            cfg.models.provider = provider
        if model is not None:
            cfg.models.answer_model = model
            if planner_model is None:
                cfg.models.planner_model = model
        if planner_model is not None:
            cfg.models.planner_model = planner_model
        if embed_provider is not None:
            cfg.embeddings.provider = embed_provider
        if embed_model is not None:
            cfg.embeddings.model_name = embed_model
        if rerank is not None:
            cfg.reranker.enabled = rerank
        if ocr is not None:
            cfg.chunking.ocr_enabled = ocr

        self.config = cfg
        self.token_counter = BpeTokenCounter()
        self.store = IndexStore(cfg.storage.db_path, cfg, read_only=read_only)
        self.embedder: Embedder = embedder if embedder is not None else build_embedder(cfg)
        self.chat_model: ChatModel = (
            chat_model if chat_model is not None else build_chat_model(cfg, self.token_counter)
        )
        self.reranker: Reranker | None = reranker if reranker is not None else build_reranker(cfg)
        self.engine = AdaptiveRAGEngine(
            store=self.store,
            config=cfg,
            embedder=self.embedder,
            chat_model=self.chat_model,
            reranker=self.reranker,
            token_counter=self.token_counter,
        )

    def __enter__(self) -> DeeperRAG:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        close_emb = getattr(self.embedder, "close", None)
        if callable(close_emb):
            close_emb()
        self.store.close()

    def _resolve_doc_id(self, doc_id_or_path: str | Path) -> str:
        ref = str(doc_id_or_path)
        resolved_path = ""
        try:
            resolved_path = str(Path(ref).expanduser().resolve())
        except Exception:
            pass
        for d in self.store.list_documents():
            if (
                d.doc_id == ref
                or d.source_path == ref
                or (resolved_path and d.source_path == resolved_path)
                or d.source_path.endswith(ref)
                or d.title == ref
            ):
                return d.doc_id
        return ref

    def ingest(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        tags: Sequence[str] | None = None,
        rebuild: bool = False,
        ocr: bool | None = None,
    ) -> IngestReport:
        from deeperrag.ingest import ingest_paths

        cfg = self.config
        if ocr is not None and ocr != cfg.chunking.ocr_enabled:
            cfg = cfg.model_copy(deep=True)
            cfg.chunking.ocr_enabled = ocr
        targets: list[str | Path] = [paths] if isinstance(paths, (str, Path)) else list(paths)
        combined = IngestReport()
        for idx, target in enumerate(targets):
            rep = ingest_paths(
                target_path=target,
                store=self.store,
                embedder=self.embedder,
                token_counter=self.token_counter,
                config=cfg,
                tags=list(tags) if tags else None,
                rebuild=rebuild if idx == 0 else False,
            )
            combined.docs_added += rep.docs_added
            combined.docs_updated += rep.docs_updated
            combined.docs_unchanged += rep.docs_unchanged
            combined.docs_deleted += rep.docs_deleted
            combined.nodes_created += rep.nodes_created
            combined.spans_created += rep.spans_created
            combined.links_created += rep.links_created
            combined.definitions_created += rep.definitions_created
            combined.embedding_tokens += rep.embedding_tokens
            combined.vectors_reused += rep.vectors_reused
            combined.vectors_embedded += rep.vectors_embedded
            combined.embedding_ms += rep.embedding_ms
            combined.total_ms += rep.total_ms
            combined.extraction_warnings.extend(rep.extraction_warnings)
            combined.index_summary_llm_cost_usd += rep.index_summary_llm_cost_usd
        return combined

    def ask(
        self,
        question: str,
        *,
        mode: QueryMode | None = None,
        scope: ScopeFilter | None = None,
        trace: bool = False,
        max_cost_usd: float | None = None,
    ) -> QueryResponse:
        return self.engine.ask(
            question=question,
            mode=mode,
            scope=scope,
            trace=trace,
            max_cost_usd=max_cost_usd,
        )

    def context(
        self,
        question: str,
        *,
        budget: int = 2400,
        mode: QueryMode = "adaptive",
        scope: ScopeFilter | None = None,
        client_name: str = "sdk",
    ) -> ContextPack:
        return self.engine.compile_context(
            task=question,
            budget_tokens=budget,
            mode=mode,
            scope=scope,
            client=client_name,
        )

    def find_docs(
        self,
        query: str,
        *,
        k: int = 5,
        scope: ScopeFilter | None = None,
    ) -> list[RoutedDocument]:
        return self.store.find_documents(query, scope=scope, k=k)

    def plan_read(
        self,
        doc_id_or_path: str | Path,
        *,
        chunk_tokens: int = 3500,
        scope: ScopeFilter | None = None,
    ) -> list[dict[str, Any]]:
        doc_id = self._resolve_doc_id(doc_id_or_path)
        return self.store.plan_document_read(
            doc_id, max_tokens_per_chunk=chunk_tokens, scope=scope
        )

    def read_chunk(
        self,
        doc_id_or_path: str | Path,
        chunk_index: int,
        *,
        chunk_tokens: int = 3500,
        scope: ScopeFilter | None = None,
    ) -> dict[str, Any] | None:
        doc_id = self._resolve_doc_id(doc_id_or_path)
        return self.store.read_document_chunk(
            doc_id,
            chunk_index=chunk_index,
            max_tokens_per_chunk=chunk_tokens,
            scope=scope,
        )

    def diff(
        self,
        old_doc: str | Path,
        new_doc: str | Path,
    ) -> dict[str, Any]:
        from deeperrag.diffing import diff_documents

        return diff_documents(
            self.store,
            self._resolve_doc_id(old_doc),
            self._resolve_doc_id(new_doc),
        )

    def status(self, *, health: bool = False) -> dict[str, Any]:
        self.store.ensure_vectors_loaded()
        st = self.store.status_summary()
        st["vector_backend"] = self.store._vector_index.backend_name
        if health:
            st["health"] = self.store.health_audit()
        return st

    def delete(self, doc_id_or_path: str | Path) -> bool:
        return self.store.delete_document(self._resolve_doc_id(doc_id_or_path))
