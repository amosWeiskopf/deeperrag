"""Transactional SQLite + multi-column weighted FTS5 + exact NumPy vector storage."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from deeperrag.cards import RoutedDocument, rank_document_cards
from deeperrag.config import AppConfig, resolve_sqlite_journal_mode
from deeperrag.models import (
    AuditEntry,
    DefinitionRecord,
    DocumentCard,
    DocumentRecord,
    EvidenceSpan,
    LinkRecord,
    NodeMeta,
    ScopeFilter,
    SpanRecord,
    TreeNode,
)

SCHEMA_VERSION = "2"
_FTS_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FTS_OPERATORS = {"and", "or", "not", "near"}
_FTS_STOPWORDS = frozenset(
    """
    a an the is are was were be been being have has had do does did will would
    should could can may might must shall of to in for on at by from with about
    as into like through after over between out against during without before
    under around among this that these those it its they them their we our you
    your he she his her who whom whose what which when where why how all any
    both each few more most other some such no nor not only own same so than
    too very just also then now here there please give tell show explain answer
    following question assume analyst using primarily details shown based data
    relying response information
    """.split()
)
_BOILERPLATE_PREFIX_RE = re.compile(
    r"(?:assume\s+that\s+you\s+are\s+[^.?!:]+[.?!:]?\s*|"
    r"answer\s+the\s+following\s+question\s+(?:by\s+)?(?:primarily\s+)?(?:using\s+|relying\s+on\s+)?[^:?]+[:?]\s*|"
    r"give\s+a\s+response\s+to\s+the\s+question\s+by\s+relying\s+on\s+[^.?!]+[.?!]?\s*|"
    r"if\s+[a-z\s]+is\s+not\s+a\s+useful\s+metric[^.?!]+[.?!]?\s*)",
    re.IGNORECASE,
)


class IndexCompatibilityError(RuntimeError):
    """Raised when the stored index metadata conflicts with the active embedder/tokenizer."""


from deeperrag.vector_index import (
    Int8QuantizedVectorIndex,
    NumpyVectorIndex,
    USearchHnswVectorIndex,
    VectorIndex,
    VectorIndexDimensionError,
    build_vector_index,
)


def sanitize_fts_query(raw_query: str) -> str:
    stripped = _BOILERPLATE_PREFIX_RE.sub(" ", raw_query)
    tokens = _FTS_TOKEN_RE.findall(stripped.lower())
    seen: set[str] = set()
    cleaned: list[str] = []
    fallback: list[str] = []
    for tok in tokens:
        if tok in _FTS_OPERATORS or tok in seen:
            continue
        seen.add(tok)
        fallback.append(f'"{tok}"')
        if tok in _FTS_STOPWORDS or (len(tok) == 1 and not tok.isdigit()):
            continue
        cleaned.append(f'"{tok}"')
    final = cleaned if cleaned else fallback
    if not final:
        return ""
    return " OR ".join(final[:32])


class IndexStore:
    """Single-file SQLite store with transactional vectors, links, definitions, and weighted FTS5."""

    def __init__(self, db_path: str | Path, config: AppConfig, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path).expanduser()
        self.config = config
        self.read_only = bool(read_only)
        self._vector_index: VectorIndex = NumpyVectorIndex()
        if self.read_only:
            resolved = self.db_path.resolve()
            self._journal_mode = "RO"
            self._conn = sqlite3.connect(
                f"file:{resolved}?mode=ro&immutable=1",
                uri=True,
                check_same_thread=False,
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA query_only=ON;")
            self._conn.execute("PRAGMA cache_size=-6000;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._journal_mode = resolve_sqlite_journal_mode(
                self.db_path, config.storage.sqlite_journal_mode
            )
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute(f"PRAGMA journal_mode={self._journal_mode};")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    doc_version TEXT,
                    effective_date TEXT,
                    tags_json TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    flagged_pages_json TEXT NOT NULL,
                    extraction_warnings_json TEXT NOT NULL,
                    ingested_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nodes (
                    fts_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    node_id TEXT NOT NULL UNIQUE,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL,
                    node_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    heading_path TEXT NOT NULL,
                    parent_id TEXT,
                    order_index INTEGER NOT NULL,
                    start_locator TEXT NOT NULL,
                    end_locator TEXT NOT NULL,
                    start_page INTEGER,
                    end_page INTEGER,
                    start_line INTEGER,
                    end_line INTEGER,
                    printed_page TEXT,
                    summary TEXT NOT NULL,
                    search_text TEXT NOT NULL,
                    entity_tags TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    extraction_flags_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_nodes_doc ON nodes(doc_id);
                CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);
                CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);

                CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL,
                    original_text TEXT NOT NULL,
                    locator TEXT NOT NULL,
                    start_page INTEGER,
                    end_page INTEGER,
                    start_line INTEGER,
                    end_line INTEGER,
                    bbox_json TEXT,
                    token_count INTEGER NOT NULL,
                    is_table INTEGER NOT NULL,
                    table_id TEXT,
                    table_meta_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_spans_node ON spans(node_id);
                CREATE INDEX IF NOT EXISTS idx_spans_doc ON spans(doc_id);
                CREATE INDEX IF NOT EXISTS idx_spans_table ON spans(table_id);

                CREATE TABLE IF NOT EXISTS links (
                    link_id TEXT PRIMARY KEY,
                    source_node_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
                    target_node_id TEXT,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL,
                    link_type TEXT NOT NULL,
                    raw_target TEXT NOT NULL,
                    context_clause TEXT NOT NULL,
                    resolved INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_links_source ON links(source_node_id);
                CREATE INDEX IF NOT EXISTS idx_links_target ON links(target_node_id);
                CREATE INDEX IF NOT EXISTS idx_links_doc ON links(doc_id);

                CREATE TABLE IF NOT EXISTS definitions (
                    def_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL,
                    term TEXT NOT NULL,
                    normalized_term TEXT NOT NULL,
                    node_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
                    span_id TEXT NOT NULL REFERENCES spans(span_id) ON DELETE CASCADE,
                    definition_text TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_defs_norm ON definitions(normalized_term);
                CREATE INDEX IF NOT EXISTS idx_defs_doc ON definitions(doc_id);

                CREATE TABLE IF NOT EXISTS vectors (
                    node_id TEXT PRIMARY KEY REFERENCES nodes(node_id) ON DELETE CASCADE,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    node_type TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_vectors_doc ON vectors(doc_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                    title,
                    heading_path,
                    entity_tags,
                    body,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS document_cards (
                    card_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL UNIQUE REFERENCES documents(doc_id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    filename_words TEXT NOT NULL,
                    top_headings TEXT NOT NULL,
                    cover_text TEXT NOT NULL,
                    covered_years_json TEXT NOT NULL,
                    card_text TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts USING fts5(
                    title,
                    filename_words,
                    top_headings,
                    cover_text,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    client TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    returned_ids_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                );
                """
            )
            # Idempotent schema v1 to v2 migration for existing SQLite indexes
            span_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(spans)").fetchall()
            }
            if "bbox_json" not in span_cols:
                self._conn.execute("ALTER TABLE spans ADD COLUMN bbox_json TEXT")
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('generation', '0')"
            )

    def reset(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM cards_fts")
            self._conn.execute("DELETE FROM document_cards")
            self._conn.execute("DELETE FROM nodes_fts")
            self._conn.execute("DELETE FROM vectors")
            self._conn.execute("DELETE FROM definitions")
            self._conn.execute("DELETE FROM links")
            self._conn.execute("DELETE FROM spans")
            self._conn.execute("DELETE FROM nodes")
            self._conn.execute("DELETE FROM documents")
            self._conn.execute("DELETE FROM meta")
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,)
            )
            self._conn.execute("INSERT INTO meta(key, value) VALUES ('generation', '1')")
        self._vector_index = NumpyVectorIndex()

    def get_meta(self) -> dict[str, str]:
        rows = self._conn.execute("SELECT key, value FROM meta").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def _bump_generation(self) -> int:
        meta = self.get_meta()
        gen = int(meta.get("generation", "0")) + 1
        self._conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('generation', ?)", (str(gen),)
        )
        return gen

    def ensure_compatibility(
        self,
        embedding_model: str,
        embedding_dim: int,
        tokenizer_id: str,
        write_if_empty: bool = False,
    ) -> None:
        meta = self.get_meta()
        doc_count = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise IndexCompatibilityError(
                f"Index schema_version '{meta.get('schema_version')}' != '{SCHEMA_VERSION}'. Run with --rebuild."
            )
        if doc_count == 0 and "embedding_model" not in meta:
            if write_if_empty:
                with self._conn:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_model', ?)",
                        (embedding_model,),
                    )
                    self._conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_dim', ?)",
                        (str(embedding_dim),),
                    )
                    self._conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('tokenizer_id', ?)",
                        (tokenizer_id,),
                    )
            return

        stored_model = meta.get("embedding_model")
        stored_dim = meta.get("embedding_dim")
        stored_tok = meta.get("tokenizer_id")
        if stored_model and stored_model != embedding_model:
            raise IndexCompatibilityError(
                f"Index embedding_model '{stored_model}' != '{embedding_model}'. Run with --rebuild."
            )
        if stored_dim and int(stored_dim) != embedding_dim:
            raise IndexCompatibilityError(
                f"Index embedding_dim '{stored_dim}' != '{embedding_dim}'. Run with --rebuild."
            )
        if stored_tok and stored_tok != tokenizer_id:
            raise IndexCompatibilityError(
                f"Index tokenizer_id '{stored_tok}' != '{tokenizer_id}'. Run with --rebuild."
            )

    def get_document_by_path(self, source_path: str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE source_path = ?", (source_path,)
        ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document_by_id(self, doc_id: str) -> DocumentRecord | None:
        row = self._conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        rows = self._conn.execute("SELECT * FROM documents ORDER BY source_path ASC").fetchall()
        return [self._row_to_document(r) for r in rows]

    def _row_to_document(self, row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=str(row["doc_id"]),
            source_path=str(row["source_path"]),
            title=str(row["title"]),
            file_type=row["file_type"],
            content_hash=str(row["content_hash"]),
            revision=int(row["revision"]),
            doc_version=row["doc_version"],
            effective_date=row["effective_date"],
            tags=json.loads(row["tags_json"]),
            page_count=int(row["page_count"]),
            flagged_pages=json.loads(row["flagged_pages_json"]),
            extraction_warnings=json.loads(row["extraction_warnings_json"]),
        )

    def _delete_doc_in_tx(self, doc_id: str) -> None:
        self._conn.execute(
            """
            UPDATE links
            SET target_node_id = NULL, resolved = 0
            WHERE target_node_id IN (SELECT node_id FROM nodes WHERE doc_id = ?)
            """,
            (doc_id,),
        )
        rowids = [
            int(r[0])
            for r in self._conn.execute(
                "SELECT fts_rowid FROM nodes WHERE doc_id = ?", (doc_id,)
            ).fetchall()
        ]
        for rid in rowids:
            self._conn.execute("DELETE FROM nodes_fts WHERE rowid = ?", (rid,))
        card_rowids = [
            int(r[0])
            for r in self._conn.execute(
                "SELECT card_rowid FROM document_cards WHERE doc_id = ?", (doc_id,)
            ).fetchall()
        ]
        for crid in card_rowids:
            self._conn.execute("DELETE FROM cards_fts WHERE rowid = ?", (crid,))
        self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def upsert_document_atomic(
        self,
        document: DocumentRecord,
        nodes: Sequence[TreeNode],
        spans: Sequence[SpanRecord],
        links: Sequence[LinkRecord],
        definitions: Sequence[DefinitionRecord],
        vectors: dict[str, np.ndarray],
        embedding_model: str,
        embedding_dim: int,
        tokenizer_id: str,
        card: DocumentCard | None = None,
    ) -> str:
        """Atomically insert or replace a document, returning 'added', 'updated', or 'unchanged'."""
        self.ensure_compatibility(embedding_model, embedding_dim, tokenizer_id, write_if_empty=True)
        existing = self.get_document_by_path(document.source_path)
        if existing is not None and existing.content_hash == document.content_hash:
            return "unchanged"

        action = "updated" if existing is not None else "added"
        next_revision = (existing.revision + 1) if existing is not None else document.revision
        doc_to_write = document.model_copy(update={"revision": next_revision})

        with self._conn:
            if existing is not None:
                self._delete_doc_in_tx(existing.doc_id)

            self._conn.execute(
                """
                INSERT INTO documents(
                    doc_id, source_path, title, file_type, content_hash, revision,
                    doc_version, effective_date, tags_json, page_count,
                    flagged_pages_json, extraction_warnings_json, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_to_write.doc_id,
                    doc_to_write.source_path,
                    doc_to_write.title,
                    doc_to_write.file_type,
                    doc_to_write.content_hash,
                    doc_to_write.revision,
                    doc_to_write.doc_version,
                    doc_to_write.effective_date,
                    json.dumps(doc_to_write.tags),
                    doc_to_write.page_count,
                    json.dumps(doc_to_write.flagged_pages),
                    json.dumps(doc_to_write.extraction_warnings),
                    time.time(),
                ),
            )

            for node in nodes:
                cur = self._conn.execute(
                    """
                    INSERT INTO nodes(
                        node_id, doc_id, revision, node_type, title, heading_path,
                        parent_id, order_index, start_locator, end_locator,
                        start_page, end_page, start_line, end_line, printed_page,
                        summary, search_text, entity_tags, token_count, extraction_flags_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node.node_id,
                        doc_to_write.doc_id,
                        doc_to_write.revision,
                        node.node_type,
                        node.title,
                        node.heading_path,
                        node.parent_id,
                        node.order_index,
                        node.start_locator,
                        node.end_locator,
                        node.start_page,
                        node.end_page,
                        node.start_line,
                        node.end_line,
                        node.printed_page,
                        node.summary,
                        node.search_text,
                        node.entity_tags,
                        node.token_count,
                        json.dumps(node.extraction_flags),
                    ),
                )
                fts_rowid = cur.lastrowid
                self._conn.execute(
                    """
                    INSERT INTO nodes_fts(rowid, title, heading_path, entity_tags, body)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (fts_rowid, node.title, node.heading_path, node.entity_tags, node.search_text),
                )
                vec = vectors.get(node.node_id)
                if vec is not None:
                    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                    self._conn.execute(
                        """
                        INSERT INTO vectors(node_id, doc_id, node_type, dim, vec)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (node.node_id, doc_to_write.doc_id, node.node_type, int(arr.shape[0]), arr.tobytes()),
                    )

            for span in spans:
                self._conn.execute(
                    """
                    INSERT INTO spans(
                        span_id, node_id, doc_id, revision, original_text, locator,
                        start_page, end_page, start_line, end_line, bbox_json, token_count,
                        is_table, table_id, table_meta_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        span.span_id,
                        span.node_id,
                        doc_to_write.doc_id,
                        doc_to_write.revision,
                        span.original_text,
                        span.locator,
                        span.start_page,
                        span.end_page,
                        span.start_line,
                        span.end_line,
                        json.dumps(span.bbox) if span.bbox is not None else None,
                        span.token_count,
                        1 if span.is_table else 0,
                        span.table_id,
                        json.dumps(span.table_meta),
                    ),
                )

            for link in links:
                self._conn.execute(
                    """
                    INSERT INTO links(
                        link_id, source_node_id, target_node_id, doc_id, revision,
                        link_type, raw_target, context_clause, resolved
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        link.link_id,
                        link.source_node_id,
                        link.target_node_id,
                        doc_to_write.doc_id,
                        doc_to_write.revision,
                        link.link_type,
                        link.raw_target,
                        link.context_clause,
                        1 if link.resolved else 0,
                    ),
                )

            for defn in definitions:
                self._conn.execute(
                    """
                    INSERT INTO definitions(
                        def_id, doc_id, revision, term, normalized_term,
                        node_id, span_id, definition_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        defn.def_id,
                        doc_to_write.doc_id,
                        doc_to_write.revision,
                        defn.term,
                        defn.normalized_term,
                        defn.node_id,
                        defn.span_id,
                        defn.definition_text,
                    ),
                )

            if card is not None:
                cur_card = self._conn.execute(
                    """
                    INSERT INTO document_cards(
                        doc_id, title, filename_words, top_headings, cover_text,
                        covered_years_json, card_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_to_write.doc_id,
                        card.title,
                        card.filename_words,
                        card.top_headings,
                        card.cover_text,
                        json.dumps(card.covered_years),
                        card.card_text,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO cards_fts(rowid, title, filename_words, top_headings, cover_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        cur_card.lastrowid,
                        card.title,
                        card.filename_words,
                        card.top_headings,
                        card.cover_text,
                    ),
                )

            self._bump_generation()
        return action

    def delete_document(self, doc_id_or_path: str) -> bool:
        row = self._conn.execute(
            "SELECT doc_id FROM documents WHERE doc_id = ? OR source_path = ?",
            (doc_id_or_path, doc_id_or_path),
        ).fetchone()
        if row is None:
            return False
        doc_id = str(row["doc_id"])
        with self._conn:
            self._delete_doc_in_tx(doc_id)
            self._bump_generation()
        return True

    def ensure_vectors_loaded(self) -> VectorIndex:
        meta = self.get_meta()
        gen = int(meta.get("generation", "0"))
        if self._vector_index.generation == gen:
            return self._vector_index
        dim = int(meta.get("embedding_dim", "0"))
        cnt_row = self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()
        total_count = int(cnt_row[0]) if cnt_row else 0
        self._vector_index = build_vector_index(
            backend=self.config.storage.vector_backend,
            node_count=total_count,
            ann_threshold=self.config.storage.ann_threshold,
            sidecar_base_path=self.db_path,
        )
        if isinstance(self._vector_index, Int8QuantizedVectorIndex):
            cur = self._conn.execute(
                "SELECT node_id, doc_id, node_type, vec FROM vectors ORDER BY node_id ASC"
            )

            def _batches() -> Any:
                while True:
                    chunk = cur.fetchmany(2048)
                    if not chunk:
                        break
                    yield [
                        (str(r["node_id"]), str(r["doc_id"]), str(r["node_type"]), bytes(r["vec"]))
                        for r in chunk
                    ]

            self._vector_index.load_stream(gen, dim, total_count, _batches())
        else:
            rows = self._conn.execute(
                "SELECT node_id, doc_id, node_type, vec FROM vectors ORDER BY node_id ASC"
            ).fetchall()
            raw_rows = [
                (str(r["node_id"]), str(r["doc_id"]), str(r["node_type"]), bytes(r["vec"]))
                for r in rows
            ]
            del rows
            self._vector_index.load(gen, dim, raw_rows)
        return self._vector_index

    def resolve_allowed_doc_ids(self, scope: ScopeFilter | None) -> set[str] | None:
        if scope is None or scope.is_empty():
            return None
        docs = self.list_documents()
        allowed: set[str] = set()
        for doc in docs:
            if scope.doc_ids and doc.doc_id not in scope.doc_ids:
                continue
            if scope.path_prefix and not doc.source_path.startswith(scope.path_prefix):
                continue
            if scope.revisions and doc.revision not in scope.revisions:
                continue
            if scope.tags and not (set(scope.tags) & set(doc.tags)):
                continue
            allowed.add(doc.doc_id)
        return allowed

    def search_dense_nodes(
        self,
        query_vec: np.ndarray,
        scope: ScopeFilter | None,
        node_types: set[str] | None,
        top_k: int,
    ) -> list[tuple[str, float]]:
        vidx = self.ensure_vectors_loaded()
        allowed = self.resolve_allowed_doc_ids(scope)
        try:
            return vidx.search(query_vec, allowed, node_types, top_k)
        except VectorIndexDimensionError as exc:
            raise IndexCompatibilityError(str(exc)) from exc

    def search_bm25_nodes(
        self,
        query: str,
        scope: ScopeFilter | None,
        node_types: set[str] | None,
        top_k: int,
    ) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []
        fts_query = sanitize_fts_query(query)
        if not fts_query:
            return []
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return []

        r = self.config.retrieval
        where_parts = ["nodes_fts MATCH ?"]
        params: list[Any] = [
            r.fts_weight_title,
            r.fts_weight_heading,
            r.fts_weight_entities,
            r.fts_weight_body,
            fts_query,
        ]
        if allowed is not None:
            placeholders = ",".join("?" for _ in allowed)
            where_parts.append(f"n.doc_id IN ({placeholders})")
            params.extend(sorted(allowed))
        if node_types:
            placeholders = ",".join("?" for _ in node_types)
            where_parts.append(f"n.node_type IN ({placeholders})")
            params.extend(sorted(node_types))

        params.append(top_k)
        sql = f"""
            SELECT n.node_id, bm25(nodes_fts, ?, ?, ?, ?) AS raw_bm25
            FROM nodes_fts
            JOIN nodes n ON n.fts_rowid = nodes_fts.rowid
            WHERE {' AND '.join(where_parts)}
            ORDER BY raw_bm25 ASC, n.node_id ASC
            LIMIT ?
        """
        rows = self._conn.execute(sql, params).fetchall()
        # SQLite FTS5 bm25() returns negative values (more negative = stronger match).
        return [(str(row["node_id"]), float(-row["raw_bm25"])) for row in rows]

    def get_evidence_spans_for_nodes(
        self,
        node_ids: Sequence[str],
        scope: ScopeFilter | None = None,
    ) -> dict[str, list[EvidenceSpan]]:
        if not node_ids:
            return {}
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return {}
        placeholders = ",".join("?" for _ in node_ids)
        params: list[Any] = list(node_ids)
        scope_sql = ""
        if allowed is not None:
            ap = ",".join("?" for _ in allowed)
            scope_sql = f" AND s.doc_id IN ({ap})"
            params.extend(sorted(allowed))
        rows = self._conn.execute(
            f"""
            SELECT
                s.*, n.heading_path, n.order_index,
                d.title AS doc_title, d.source_path, d.doc_version, d.effective_date
            FROM spans s
            JOIN nodes n ON n.node_id = s.node_id
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE s.node_id IN ({placeholders}){scope_sql}
            ORDER BY n.order_index ASC, s.span_id ASC
            """,
            params,
        ).fetchall()
        grouped: dict[str, list[EvidenceSpan]] = {}
        for row in rows:
            ev = self._row_to_evidence_span(row)
            grouped.setdefault(ev.node_id, []).append(ev)
        return grouped

    def read_spans(
        self,
        span_ids: Sequence[str],
        scope: ScopeFilter | None,
        token_limit: int,
    ) -> list[EvidenceSpan]:
        if not span_ids or token_limit <= 0:
            return []
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return []
        unique_ids = list(dict.fromkeys(span_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        params: list[Any] = list(unique_ids)
        scope_sql = ""
        if allowed is not None:
            ap = ",".join("?" for _ in allowed)
            scope_sql = f" AND s.doc_id IN ({ap})"
            params.extend(sorted(allowed))
        rows = self._conn.execute(
            f"""
            SELECT
                s.*, n.heading_path, n.order_index,
                d.title AS doc_title, d.source_path, d.doc_version, d.effective_date
            FROM spans s
            JOIN nodes n ON n.node_id = s.node_id
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE s.span_id IN ({placeholders}){scope_sql}
            """,
            params,
        ).fetchall()
        by_id = {str(r["span_id"]): self._row_to_evidence_span(r) for r in rows}
        selected: list[EvidenceSpan] = []
        used = 0
        for sid in unique_ids:
            ev = by_id.get(sid)
            if ev is None:
                continue
            if used + ev.token_count > token_limit and selected:
                break
            if ev.token_count <= token_limit or not selected:
                selected.append(ev)
                used += ev.token_count
        return selected

    def list_statement_candidate_spans(
        self,
        doc_ids: Sequence[str],
        scope: ScopeFilter | None = None,
        include_cover: bool = False,
        limit_per_doc: int = 400,
    ) -> list[EvidenceSpan]:
        """Returns table spans (and optionally cover-page spans) for specific documents for fast statement matching."""
        if not doc_ids:
            return []
        allowed = self.resolve_allowed_doc_ids(scope)
        target_ids = [d for d in doc_ids if allowed is None or d in allowed]
        if not target_ids:
            return []
        cond = "(s.is_table = 1 OR s.start_page = 1)" if include_cover else "s.is_table = 1"
        results: list[EvidenceSpan] = []
        for did in target_ids:
            rows = self._conn.execute(
                f"""
                SELECT
                    s.*, n.heading_path, n.order_index,
                    d.title AS doc_title, d.source_path, d.doc_version, d.effective_date
                FROM spans s
                JOIN nodes n ON n.node_id = s.node_id
                JOIN documents d ON d.doc_id = s.doc_id
                WHERE s.doc_id = ? AND {cond}
                ORDER BY n.order_index ASC
                LIMIT ?
                """,
                (did, limit_per_doc),
            ).fetchall()
            results.extend(self._row_to_evidence_span(row) for row in rows)
        return results

    def list_document_outline_nodes(
        self,
        doc_ids: Sequence[str],
        scope: ScopeFilter | None = None,
        limit_per_doc: int = 350,
    ) -> list[NodeMeta]:
        """Returns section, subsection, and table outline nodes for fast zero-LLM tree navigation."""
        if not doc_ids:
            return []
        allowed = self.resolve_allowed_doc_ids(scope)
        target_ids = [d for d in doc_ids if allowed is None or d in allowed]
        if not target_ids:
            return []
        out: list[NodeMeta] = []
        for did in target_ids:
            rows = self._conn.execute(
                """
                SELECT node_id FROM nodes
                WHERE doc_id = ? AND node_type IN ('section', 'subsection', 'table')
                ORDER BY order_index ASC
                LIMIT ?
                """,
                (did, limit_per_doc),
            ).fetchall()
            for r in rows:
                meta = self.get_node_meta(str(r["node_id"]), scope)
                if meta is not None:
                    out.append(meta)
        return out

    def list_page_table_spans(
        self,
        doc_id: str,
        page: int,
        scope: ScopeFilter | None = None,
        limit: int = 8,
    ) -> list[EvidenceSpan]:
        """Returns table spans on a specific physical page of a document (for cross-page table continuations)."""
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and doc_id not in allowed:
            return []
        rows = self._conn.execute(
            """
            SELECT s.*, n.heading_path, n.order_index,
                   d.title AS doc_title, d.source_path, d.doc_version, d.effective_date
            FROM spans s
            JOIN nodes n ON n.node_id = s.node_id
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE s.doc_id = ? AND s.start_page = ? AND s.is_table = 1
            ORDER BY n.order_index ASC
            LIMIT ?
            """,
            (doc_id, page, limit),
        ).fetchall()
        return [self._row_to_evidence_span(r) for r in rows]

    def _row_to_evidence_span(self, row: sqlite3.Row) -> EvidenceSpan:
        return EvidenceSpan(
            span_id=str(row["span_id"]),
            node_id=str(row["node_id"]),
            doc_id=str(row["doc_id"]),
            doc_title=str(row["doc_title"]),
            source_path=str(row["source_path"]),
            revision=int(row["revision"]),
            doc_version=row["doc_version"],
            effective_date=row["effective_date"],
            heading_path=str(row["heading_path"]),
            locator=str(row["locator"]),
            start_page=row["start_page"],
            end_page=row["end_page"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            bbox=json.loads(row["bbox_json"]) if row["bbox_json"] else None,
            original_text=str(row["original_text"]),
            token_count=int(row["token_count"]),
            is_table=bool(row["is_table"]),
            table_id=row["table_id"],
            table_meta=json.loads(row["table_meta_json"]),
            order_index=int(row["order_index"]),
        )

    def _build_node_meta(self, row: sqlite3.Row, score: float = 0.0) -> NodeMeta:
        span_rows = self._conn.execute(
            "SELECT span_id FROM spans WHERE node_id = ? ORDER BY span_id ASC",
            (row["node_id"],),
        ).fetchall()
        locator = (
            str(row["start_locator"])
            if row["start_locator"] == row["end_locator"]
            else f"{row['start_locator']} to {row['end_locator']}"
        )
        return NodeMeta(
            node_id=str(row["node_id"]),
            doc_id=str(row["doc_id"]),
            doc_title=str(row["doc_title"]),
            revision=int(row["revision"]),
            node_type=row["node_type"],
            title=str(row["title"]),
            heading_path=str(row["heading_path"]),
            parent_id=row["parent_id"],
            order_index=int(row["order_index"]),
            locator=locator,
            summary=str(row["summary"]),
            token_count=int(row["token_count"]),
            span_ids=[str(r["span_id"]) for r in span_rows],
            score=score,
            extraction_flags=json.loads(row["extraction_flags_json"]),
        )

    def get_node_meta(self, node_id: str, scope: ScopeFilter | None = None) -> NodeMeta | None:
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return None
        row = self._conn.execute(
            """
            SELECT n.*, d.title AS doc_title
            FROM nodes n
            JOIN documents d ON d.doc_id = n.doc_id
            WHERE n.node_id = ?
            """,
            (node_id,),
        ).fetchone()
        if row is None:
            return None
        if allowed is not None and str(row["doc_id"]) not in allowed:
            return None
        return self._build_node_meta(row)

    def get_parent(self, node_id: str, scope: ScopeFilter | None = None) -> NodeMeta | None:
        node = self.get_node_meta(node_id, scope)
        if node is None or not node.parent_id:
            return None
        return self.get_node_meta(node.parent_id, scope)

    def get_children(
        self,
        node_id: str,
        scope: ScopeFilter | None = None,
        limit: int = 10,
    ) -> list[NodeMeta]:
        node = self.get_node_meta(node_id, scope)
        if node is None or limit <= 0:
            return []
        rows = self._conn.execute(
            """
            SELECT n.*, d.title AS doc_title
            FROM nodes n
            JOIN documents d ON d.doc_id = n.doc_id
            WHERE n.parent_id = ? AND n.doc_id = ? AND n.revision = ?
            ORDER BY n.order_index ASC, n.node_id ASC
            LIMIT ?
            """,
            (node_id, node.doc_id, node.revision, limit),
        ).fetchall()
        return [self._build_node_meta(r) for r in rows]

    def get_neighbors(
        self,
        node_id: str,
        scope: ScopeFilter | None = None,
        radius: int = 1,
    ) -> list[NodeMeta]:
        node = self.get_node_meta(node_id, scope)
        if node is None or radius <= 0:
            return []
        rows = self._conn.execute(
            """
            SELECT n.*, d.title AS doc_title
            FROM nodes n
            JOIN documents d ON d.doc_id = n.doc_id
            WHERE n.doc_id = ? AND n.revision = ? AND n.node_type = ?
              AND n.order_index BETWEEN ? AND ?
              AND n.node_id != ?
            ORDER BY n.order_index ASC
            """,
            (
                node.doc_id,
                node.revision,
                node.node_type,
                node.order_index - radius,
                node.order_index + radius,
                node_id,
            ),
        ).fetchall()
        return [self._build_node_meta(r) for r in rows]

    def get_links_for_node(
        self,
        node_id: str,
        scope: ScopeFilter | None = None,
        direction: str = "both",
    ) -> tuple[list[tuple[LinkRecord, NodeMeta | None]], list[LinkRecord]]:
        """Returns (resolved_links_with_target_meta, unresolved_outgoing_links)."""
        node = self.get_node_meta(node_id, scope)
        if node is None:
            return [], []
        allowed = self.resolve_allowed_doc_ids(scope)
        resolved_pairs: list[tuple[LinkRecord, NodeMeta | None]] = []
        unresolved: list[LinkRecord] = []

        if direction in ("out", "both"):
            rows = self._conn.execute(
                "SELECT * FROM links WHERE source_node_id = ? ORDER BY link_id ASC", (node_id,)
            ).fetchall()
            for r in rows:
                link = self._row_to_link(r)
                if not link.resolved or not link.target_node_id:
                    unresolved.append(link)
                    continue
                target_meta = self.get_node_meta(link.target_node_id, scope)
                if target_meta is not None:
                    resolved_pairs.append((link, target_meta))

        if direction in ("in", "both"):
            # Include incoming links to this node OR to its direct parent section
            target_candidates = [node_id]
            if node.parent_id:
                target_candidates.append(node.parent_id)
            placeholders = ",".join("?" for _ in target_candidates)
            rows = self._conn.execute(
                f"SELECT * FROM links WHERE target_node_id IN ({placeholders}) ORDER BY link_id ASC",
                target_candidates,
            ).fetchall()
            for r in rows:
                link = self._row_to_link(r)
                if link.source_node_id == node_id:
                    continue
                if allowed is not None and link.doc_id not in allowed:
                    continue
                src_meta = self.get_node_meta(link.source_node_id, scope)
                if src_meta is not None:
                    resolved_pairs.append((link, src_meta))

        return resolved_pairs, unresolved

    def _row_to_link(self, row: sqlite3.Row) -> LinkRecord:
        return LinkRecord(
            link_id=str(row["link_id"]),
            source_node_id=str(row["source_node_id"]),
            target_node_id=row["target_node_id"],
            doc_id=str(row["doc_id"]),
            revision=int(row["revision"]),
            link_type=row["link_type"],
            raw_target=str(row["raw_target"]),
            context_clause=str(row["context_clause"]),
            resolved=bool(row["resolved"]),
        )

    def lookup_definitions(
        self,
        terms: Sequence[str],
        scope: ScopeFilter | None = None,
    ) -> list[tuple[DefinitionRecord, NodeMeta]]:
        if not terms:
            return []
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return []
        norms = list(dict.fromkeys(t.strip().lower() for t in terms if t.strip()))
        if not norms:
            return []
        placeholders = ",".join("?" for _ in norms)
        params: list[Any] = list(norms)
        scope_sql = ""
        if allowed is not None:
            ap = ",".join("?" for _ in allowed)
            scope_sql = f" AND doc_id IN ({ap})"
            params.extend(sorted(allowed))
        rows = self._conn.execute(
            f"SELECT * FROM definitions WHERE normalized_term IN ({placeholders}){scope_sql}",
            params,
        ).fetchall()
        results: list[tuple[DefinitionRecord, NodeMeta]] = []
        for r in rows:
            defn = DefinitionRecord(
                def_id=str(r["def_id"]),
                doc_id=str(r["doc_id"]),
                revision=int(r["revision"]),
                term=str(r["term"]),
                normalized_term=str(r["normalized_term"]),
                node_id=str(r["node_id"]),
                span_id=str(r["span_id"]),
                definition_text=str(r["definition_text"]),
            )
            meta = self.get_node_meta(defn.node_id, scope)
            if meta is not None:
                results.append((defn, meta))
        return results

    def list_definitions_for_docs(
        self, doc_ids: Sequence[str], scope: ScopeFilter | None = None
    ) -> list[DefinitionRecord]:
        unique_ids = sorted(set(doc_ids))
        if not unique_ids:
            return []
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None:
            unique_ids = [d for d in unique_ids if d in allowed]
            if not unique_ids:
                return []
        ap = ",".join("?" for _ in unique_ids)
        rows = self._conn.execute(
            f"SELECT * FROM definitions WHERE doc_id IN ({ap})", unique_ids
        ).fetchall()
        return [
            DefinitionRecord(
                def_id=str(r["def_id"]),
                doc_id=str(r["doc_id"]),
                revision=int(r["revision"]),
                term=str(r["term"]),
                normalized_term=str(r["normalized_term"]),
                node_id=str(r["node_id"]),
                span_id=str(r["span_id"]),
                definition_text=str(r["definition_text"]),
            )
            for r in rows
        ]

    def list_all_definitions(self, scope: ScopeFilter | None = None) -> list[DefinitionRecord]:
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return []
        if allowed is None:
            rows = self._conn.execute("SELECT * FROM definitions").fetchall()
        else:
            ap = ",".join("?" for _ in allowed)
            rows = self._conn.execute(
                f"SELECT * FROM definitions WHERE doc_id IN ({ap})", sorted(allowed)
            ).fetchall()
        return [
            DefinitionRecord(
                def_id=str(r["def_id"]),
                doc_id=str(r["doc_id"]),
                revision=int(r["revision"]),
                term=str(r["term"]),
                normalized_term=str(r["normalized_term"]),
                node_id=str(r["node_id"]),
                span_id=str(r["span_id"]),
                definition_text=str(r["definition_text"]),
            )
            for r in rows
        ]

    def get_table_sibling_spans(
        self,
        table_id: str,
        scope: ScopeFilter | None = None,
    ) -> list[EvidenceSpan]:
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return []
        params: list[Any] = [table_id]
        scope_sql = ""
        if allowed is not None:
            ap = ",".join("?" for _ in allowed)
            scope_sql = f" AND s.doc_id IN ({ap})"
            params.extend(sorted(allowed))
        rows = self._conn.execute(
            f"""
            SELECT
                s.*, n.heading_path, n.order_index,
                d.title AS doc_title, d.source_path, d.doc_version, d.effective_date
            FROM spans s
            JOIN nodes n ON n.node_id = s.node_id
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE s.table_id = ?{scope_sql}
            ORDER BY n.order_index ASC, s.span_id ASC
            """,
            params,
        ).fetchall()
        return [self._row_to_evidence_span(r) for r in rows]

    def get_extraction_warnings(self, scope: ScopeFilter | None = None) -> list[str]:
        allowed = self.resolve_allowed_doc_ids(scope)
        docs = self.list_documents()
        warnings: list[str] = []
        for doc in docs:
            if allowed is not None and doc.doc_id not in allowed:
                continue
            warnings.extend(doc.extraction_warnings)
        return warnings

    def get_descendant_leaves(
        self,
        node_id: str,
        scope: ScopeFilter | None = None,
        limit: int = 12,
    ) -> list[NodeMeta]:
        root = self.get_node_meta(node_id, scope)
        if root is None:
            return []
        if root.node_type == "leaf":
            return [root]
        leaves: list[NodeMeta] = []
        queue: list[str] = [node_id]
        seen: set[str] = {node_id}
        while queue and len(leaves) < limit:
            curr = queue.pop(0)
            children = self.get_children(curr, scope, limit=50)
            for child in children:
                if child.node_id in seen:
                    continue
                seen.add(child.node_id)
                if child.node_type == "leaf":
                    leaves.append(child)
                    if len(leaves) >= limit:
                        break
                else:
                    queue.append(child.node_id)
        return leaves

    def list_document_cards(self, scope: ScopeFilter | None = None) -> list[DocumentCard]:
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return []
        if allowed is None:
            rows = self._conn.execute("SELECT * FROM document_cards ORDER BY doc_id ASC").fetchall()
        else:
            ap = ",".join("?" for _ in allowed)
            rows = self._conn.execute(
                f"SELECT * FROM document_cards WHERE doc_id IN ({ap}) ORDER BY doc_id ASC",
                sorted(allowed),
            ).fetchall()
        return [
            DocumentCard(
                doc_id=str(r["doc_id"]),
                title=str(r["title"]),
                filename_words=str(r["filename_words"]),
                top_headings=str(r["top_headings"]),
                cover_text=str(r["cover_text"]),
                covered_years=json.loads(r["covered_years_json"]),
                card_text=str(r["card_text"]),
            )
            for r in rows
        ]

    def search_document_cards_bm25(
        self,
        query: str,
        scope: ScopeFilter | None = None,
        top_k: int = 20,
    ) -> dict[str, float]:
        fts_query = sanitize_fts_query(query)
        if not fts_query or top_k <= 0:
            return {}
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and len(allowed) == 0:
            return {}
        where_parts = ["cards_fts MATCH ?"]
        params: list[Any] = [6.0, 5.0, 3.0, 1.0, fts_query]
        if allowed is not None:
            ap = ",".join("?" for _ in allowed)
            where_parts.append(f"c.doc_id IN ({ap})")
            params.extend(sorted(allowed))
        params.append(top_k)
        rows = self._conn.execute(
            f"""
            SELECT c.doc_id, bm25(cards_fts, ?, ?, ?, ?) AS raw_bm25
            FROM cards_fts
            JOIN document_cards c ON c.card_rowid = cards_fts.rowid
            WHERE {' AND '.join(where_parts)}
            ORDER BY raw_bm25 ASC, c.doc_id ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return {str(r["doc_id"]): float(-r["raw_bm25"]) for r in rows}

    def find_documents(
        self,
        query: str,
        scope: ScopeFilter | None = None,
        k: int = 5,
    ) -> list[RoutedDocument]:
        cards = self.list_document_cards(scope)
        if not cards:
            return []
        bm25_scores = self.search_document_cards_bm25(query, scope, top_k=max(k * 4, 20))
        r = self.config.retrieval
        ranked = rank_document_cards(
            query=query,
            cards=cards,
            bm25_scores=bm25_scores,
            name_bonus=r.card_name_bonus,
            year_bonus=r.card_year_bonus,
        )
        return ranked[:k]

    def get_outline(self, doc_id: str, scope: ScopeFilter | None = None) -> list[dict[str, Any]]:
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and doc_id not in allowed:
            return []
        rows = self._conn.execute(
            """
            SELECT node_id, node_type, title, heading_path, parent_id, order_index,
                   start_locator, end_locator, token_count
            FROM nodes
            WHERE doc_id = ? AND node_type != 'leaf'
            ORDER BY order_index ASC, node_id ASC
            """,
            (doc_id,),
        ).fetchall()
        return [
            {
                "node_id": str(r["node_id"]),
                "node_type": str(r["node_type"]),
                "title": str(r["title"]),
                "heading_path": str(r["heading_path"]),
                "parent_id": r["parent_id"],
                "locator": (
                    str(r["start_locator"])
                    if r["start_locator"] == r["end_locator"]
                    else f"{r['start_locator']} to {r['end_locator']}"
                ),
                "token_count": int(r["token_count"]),
            }
            for r in rows
        ]

    def get_full_table(self, table_id: str, scope: ScopeFilter | None = None) -> dict[str, Any] | None:
        siblings = self.get_table_sibling_spans(table_id, scope)
        if not siblings:
            return None
        first = siblings[0]
        meta = first.table_meta or {}
        headers = [str(h) for h in meta.get("headers", [])]
        caption = str(meta.get("caption", ""))
        units = str(meta.get("units", ""))
        footnotes = list(dict.fromkeys(str(fn) for sp in siblings for fn in (sp.table_meta or {}).get("footnotes", [])))
        all_rows: list[list[str]] = []
        for sp in siblings:
            for row in (sp.table_meta or {}).get("rows", []):
                all_rows.append([str(c) for c in row])
        clean_h = [c.replace("|", "\\|").strip() for c in headers]
        md_lines = []
        if caption:
            md_lines.append(caption)
        if units and units not in caption:
            md_lines.append(f"Units: {units}")
        if clean_h:
            md_lines.append("| " + " | ".join(clean_h) + " |")
            md_lines.append("| " + " | ".join("---" for _ in clean_h) + " |")
            for row in all_rows:
                padded = list(row[: len(clean_h)]) + [""] * max(0, len(clean_h) - len(row))
                md_lines.append("| " + " | ".join(c.replace("|", "\\|").strip() for c in padded) + " |")
        md_lines.extend(footnotes)
        return {
            "table_id": table_id,
            "doc_id": first.doc_id,
            "doc_title": first.doc_title,
            "revision": first.revision,
            "locator": first.locator,
            "bbox": first.bbox,
            "caption": caption,
            "units": units,
            "headers": headers,
            "rows": all_rows,
            "footnotes": footnotes,
            "span_ids": [sp.span_id for sp in siblings],
            "markdown": "\n".join(md_lines),
        }

    def log_audit(
        self,
        client: str,
        tool: str,
        params: dict[str, Any],
        returned_ids: Sequence[str],
        latency_ms: float,
    ) -> None:
        if self.read_only:
            return
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_log(timestamp_utc, client, tool, params_json, returned_ids_json, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    client,
                    tool,
                    json.dumps(params, sort_keys=True),
                    json.dumps(list(returned_ids)),
                    round(float(latency_ms), 2),
                ),
            )

    def read_audit_log(self, limit: int = 50) -> list[AuditEntry]:
        rows = self._conn.execute(
            "SELECT * FROM audit_log ORDER BY audit_id DESC LIMIT ?", (max(1, limit),)
        ).fetchall()
        return [
            AuditEntry(
                audit_id=int(r["audit_id"]),
                timestamp_utc=str(r["timestamp_utc"]),
                client=str(r["client"]),
                tool=str(r["tool"]),
                params=json.loads(r["params_json"]),
                returned_ids=json.loads(r["returned_ids_json"]),
                latency_ms=float(r["latency_ms"]),
            )
            for r in rows
        ]

    def get_document_vector_cache(
        self,
        doc_id: str,
        expected_dim: int,
    ) -> dict[str, np.ndarray]:
        """Returns {sha256(search_text): float32 vector} for leaf-level incremental re-indexing."""
        rows = self._conn.execute(
            """
            SELECT n.search_text, v.dim, v.vec
            FROM nodes n
            JOIN vectors v ON v.node_id = n.node_id
            WHERE n.doc_id = ?
            """,
            (doc_id,),
        ).fetchall()
        cache: dict[str, np.ndarray] = {}
        for r in rows:
            if int(r["dim"]) != expected_dim:
                continue
            th = hashlib.sha256(str(r["search_text"]).encode("utf-8")).hexdigest()
            cache[th] = np.frombuffer(r["vec"], dtype=np.float32).copy()
        return cache

    def plan_document_read(
        self,
        doc_id: str,
        max_tokens_per_chunk: int = 3500,
        scope: ScopeFilter | None = None,
    ) -> list[dict[str, Any]]:
        """Plans lossless section-aligned chunks covering 100% of a document for whole-doc synthesis."""
        allowed = self.resolve_allowed_doc_ids(scope)
        if allowed is not None and doc_id not in allowed:
            return []
        rows = self._conn.execute(
            """
            SELECT s.span_id, s.locator, s.token_count, n.heading_path, n.order_index
            FROM spans s
            JOIN nodes n ON n.node_id = s.node_id
            WHERE s.doc_id = ?
            ORDER BY n.order_index ASC, s.span_id ASC
            """,
            (doc_id,),
        ).fetchall()
        if not rows:
            return []

        # Group spans by top-level section heading first so chunks stay section-aligned
        sections: list[tuple[str, list[sqlite3.Row]]] = []
        for r in rows:
            hparts = [p.strip() for p in str(r["heading_path"]).split(" > ") if p.strip()]
            sec_key = hparts[1] if len(hparts) > 1 else (hparts[0] if hparts else "Body")
            if sections and sections[-1][0] == sec_key:
                sections[-1][1].append(r)
            else:
                sections.append((sec_key, [r]))

        chunks: list[dict[str, Any]] = []
        curr_spans: list[sqlite3.Row] = []
        curr_secs: list[str] = []
        curr_tok = 0

        def flush_chunk() -> None:
            nonlocal curr_spans, curr_secs, curr_tok
            if not curr_spans:
                return
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "doc_id": doc_id,
                    "sections": list(dict.fromkeys(curr_secs)),
                    "span_ids": [str(r["span_id"]) for r in curr_spans],
                    "span_count": len(curr_spans),
                    "token_count": curr_tok,
                    "start_locator": str(curr_spans[0]["locator"]),
                    "end_locator": str(curr_spans[-1]["locator"]),
                }
            )
            curr_spans = []
            curr_secs = []
            curr_tok = 0

        cap = max(200, max_tokens_per_chunk)
        for sec_name, sec_rows in sections:
            sec_tok = sum(int(r["token_count"]) for r in sec_rows)
            if curr_spans and curr_tok + sec_tok > cap:
                flush_chunk()
            if sec_tok <= cap:
                curr_spans.extend(sec_rows)
                curr_secs.append(sec_name)
                curr_tok += sec_tok
            else:
                # Single oversized section splits cleanly along span boundaries
                for r in sec_rows:
                    rt = int(r["token_count"])
                    if curr_spans and curr_tok + rt > cap:
                        flush_chunk()
                    curr_spans.append(r)
                    curr_secs.append(sec_name)
                    curr_tok += rt
                flush_chunk()
        flush_chunk()
        return chunks

    def read_document_chunk(
        self,
        doc_id: str,
        chunk_index: int,
        max_tokens_per_chunk: int = 3500,
        scope: ScopeFilter | None = None,
    ) -> dict[str, Any] | None:
        """Returns verbatim spans for one planned lossless whole-document chunk."""
        plan = self.plan_document_read(doc_id, max_tokens_per_chunk=max_tokens_per_chunk, scope=scope)
        if chunk_index < 0 or chunk_index >= len(plan):
            return None
        chunk_meta = plan[chunk_index]
        spans = self.read_spans(chunk_meta["span_ids"], scope=scope, token_limit=max_tokens_per_chunk * 2 + 1000)
        return {
            **chunk_meta,
            "total_chunks": len(plan),
            "spans": [
                {
                    "span_id": sp.span_id,
                    "node_id": sp.node_id,
                    "heading_path": sp.heading_path,
                    "locator": sp.locator,
                    "bbox": sp.bbox,
                    "token_count": sp.token_count,
                    "original_text": sp.original_text,
                }
                for sp in spans
            ],
        }

    def health_audit(self) -> dict[str, Any]:
        """Computes a 0 to 100 deterministic graph, OCR, table, and card index health audit."""
        summary = self.status_summary()
        docs = self.list_documents()
        total_docs = len(docs)
        total_cards = int(self._conn.execute("SELECT COUNT(*) FROM document_cards").fetchone()[0])
        total_links = int(summary["links"])
        unresolved_links = int(summary["unresolved_links"])
        total_pages = sum(max(0, d.page_count) for d in docs if d.file_type == "pdf")
        image_only_pages = sum(len(d.flagged_pages.get("image_only", [])) for d in docs)
        unreliable_table_pages = sum(len(d.flagged_pages.get("unreliable_table", [])) for d in docs)
        garbled_pages = sum(len(d.flagged_pages.get("garbled_encoding", [])) for d in docs)

        orphan_sections = int(
            self._conn.execute(
                """
                SELECT COUNT(*) FROM nodes n
                WHERE n.node_type IN ('section', 'subsection')
                  AND NOT EXISTS (SELECT 1 FROM nodes c WHERE c.parent_id = n.node_id)
                """
            ).fetchone()[0]
        )

        link_resolution_pct = (
            round(100.0 * (total_links - unresolved_links) / total_links, 1)
            if total_links > 0
            else 100.0
        )
        card_coverage_pct = round(100.0 * total_cards / total_docs, 1) if total_docs > 0 else 100.0
        scan_page_pct = round(100.0 * image_only_pages / total_pages, 1) if total_pages > 0 else 0.0

        score = 100.0
        issues: list[str] = []
        if total_docs == 0:
            score = 0.0
            issues.append("Index contains zero documents.")
        else:
            if unresolved_links > 0:
                penalty = min(25.0, (unresolved_links / max(1, total_links)) * 40.0)
                score -= penalty
                issues.append(f"{unresolved_links} of {total_links} links are unresolved.")
            if image_only_pages > 0:
                penalty = min(20.0, scan_page_pct * 0.8)
                score -= penalty
                issues.append(f"{image_only_pages} of {total_pages} PDF pages are image-only scans ({scan_page_pct}%).")
            if unreliable_table_pages > 0:
                score -= min(15.0, unreliable_table_pages * 4.0)
                issues.append(f"{unreliable_table_pages} PDF page(s) have unreliable table flags.")
            if garbled_pages > 0:
                score -= min(15.0, garbled_pages * 5.0)
                issues.append(f"{garbled_pages} PDF page(s) have garbled encoding flags.")
            if orphan_sections > 0:
                score -= min(10.0, orphan_sections * 1.5)
                issues.append(f"{orphan_sections} section node(s) have no child spans.")
            if card_coverage_pct < 100.0:
                score -= 10.0
                issues.append(f"Document card coverage is {card_coverage_pct}% ({total_cards}/{total_docs}).")

        return {
            "health_score": max(0, min(100, round(score))),
            "documents": total_docs,
            "card_coverage_pct": card_coverage_pct,
            "links_total": total_links,
            "links_unresolved": unresolved_links,
            "link_resolution_pct": link_resolution_pct,
            "orphan_sections": orphan_sections,
            "pdf_pages_total": total_pages,
            "image_only_pages": image_only_pages,
            "scan_page_pct": scan_page_pct,
            "unreliable_table_pages": unreliable_table_pages,
            "garbled_pages": garbled_pages,
            "issues": issues,
        }

    def status_summary(self) -> dict[str, Any]:
        meta = self.get_meta()
        docs = self.list_documents()
        node_counts = dict(
            self._conn.execute(
                "SELECT node_type, COUNT(*) FROM nodes GROUP BY node_type"
            ).fetchall()
        )
        span_count = int(self._conn.execute("SELECT COUNT(*) FROM spans").fetchone()[0])
        link_count = int(self._conn.execute("SELECT COUNT(*) FROM links").fetchone()[0])
        unresolved_links = int(
            self._conn.execute("SELECT COUNT(*) FROM links WHERE resolved = 0").fetchone()[0]
        )
        def_count = int(self._conn.execute("SELECT COUNT(*) FROM definitions").fetchone()[0])
        vec_count = int(self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])
        dim = int(meta.get("embedding_dim", "0"))
        est_ram_bytes = vec_count * dim * 4
        return {
            "db_path": str(self.db_path),
            "journal_mode": self._journal_mode,
            "schema_version": meta.get("schema_version"),
            "embedding_model": meta.get("embedding_model"),
            "embedding_dim": dim,
            "tokenizer_id": meta.get("tokenizer_id"),
            "generation": int(meta.get("generation", "0")),
            "documents": len(docs),
            "node_counts": node_counts,
            "spans": span_count,
            "links": link_count,
            "unresolved_links": unresolved_links,
            "definitions": def_count,
            "vectors": vec_count,
            "estimated_vector_ram_mb": round(est_ram_bytes / (1024 * 1024), 3),
            "flagged_documents": [
                {"doc_id": d.doc_id, "title": d.title, "warnings": d.extraction_warnings}
                for d in docs
                if d.extraction_warnings
            ],
        }
