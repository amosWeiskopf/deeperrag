"""End-to-end idempotent document ingestion pipeline."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Sequence

from deeperrag.cards import build_document_card
from deeperrag.config import AppConfig
from deeperrag.ingest.chunker import build_tree_and_spans
from deeperrag.ingest.graph_extractor import extract_graph_and_definitions
from deeperrag.ingest.pdf_parser import ParsedDocument, parse_pdf
from deeperrag.ingest.text_parser import parse_markdown_or_text
from deeperrag.models import DocumentRecord, IngestReport
from deeperrag.providers.base import Embedder
from deeperrag.store import IndexStore
from deeperrag.tokens import TokenCounter

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _doc_id_for_path(canonical_path: str) -> str:
    return f"doc_{hashlib.blake2b(canonical_path.encode('utf-8'), digest_size=8).hexdigest()}"


def _discover_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target] if target.suffix.lower() in SUPPORTED_SUFFIXES else []
    files = [
        p
        for p in sorted(target.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
    ]
    return files


def _parse_file(path: Path, config: AppConfig) -> ParsedDocument:
    if path.suffix.lower() == ".pdf":
        return parse_pdf(path, header_footer_page_ratio=config.chunking.header_footer_page_ratio)
    return parse_markdown_or_text(path)


def ingest_paths(
    target_path: str | Path,
    store: IndexStore,
    embedder: Embedder,
    token_counter: TokenCounter,
    config: AppConfig,
    tags: Sequence[str] | None = None,
    rebuild: bool = False,
) -> IngestReport:
    t0 = time.monotonic()
    if rebuild:
        store.reset()

    target = Path(target_path).expanduser().resolve()
    files = _discover_files(target)
    report = IngestReport()

    base_tags = list(tags or [])
    for fpath in files:
        canonical = str(fpath)
        content_hash = _sha256_file(fpath)
        existing = store.get_document_by_path(canonical)
        if existing is not None and existing.content_hash == content_hash and not rebuild:
            report.docs_unchanged += 1
            continue

        parsed = _parse_file(fpath, config)
        doc_id = existing.doc_id if existing is not None else _doc_id_for_path(canonical)
        next_rev = (existing.revision + 1) if existing is not None else 1

        # Infer optional family tag from immediate parent folder name for scope filtering
        auto_tags = list(dict.fromkeys(base_tags + [fpath.parent.name, parsed.file_type]))
        doc_record = DocumentRecord(
            doc_id=doc_id,
            source_path=canonical,
            title=parsed.title,
            file_type=parsed.file_type,  # type: ignore[arg-type]
            content_hash=content_hash,
            revision=next_rev,
            doc_version=parsed.doc_version,
            effective_date=parsed.effective_date,
            tags=auto_tags,
            page_count=parsed.page_count,
            flagged_pages=parsed.flagged_pages,
            extraction_warnings=parsed.extraction_warnings,
        )

        nodes, spans, structural_links = build_tree_and_spans(
            doc_id, next_rev, parsed, token_counter, config.chunking
        )
        extracted_links, definitions = extract_graph_and_definitions(
            doc_id, next_rev, nodes, spans
        )
        all_links = structural_links + extracted_links

        # Embed every leaf and internal node in one batched pass
        texts_to_embed = [n.search_text for n in nodes]
        emb_tokens = sum(token_counter.count(t) for t in texts_to_embed)
        t_emb = time.monotonic()
        matrix = embedder.embed_documents(texts_to_embed)
        report.embedding_ms += (time.monotonic() - t_emb) * 1000.0
        report.embedding_tokens += emb_tokens

        # Build document card from cover pages (1-2) or opening text + top-level headings
        cover_parts = [
            b.text
            for b in parsed.blocks
            if (parsed.file_type == "pdf" and (b.start_page or 1) <= 2)
            or (parsed.file_type != "pdf" and (b.start_line or 1) <= 60)
        ]
        top_headings = [
            n.title for n in nodes if n.node_type in ("section", "subsection", "table")
        ]
        doc_card = build_document_card(
            doc_id=doc_id,
            title=parsed.title,
            source_path=canonical,
            cover_text=" ".join(cover_parts),
            top_headings=top_headings,
            effective_date=parsed.effective_date,
        )

        vec_map = {nodes[i].node_id: matrix[i] for i in range(len(nodes))}
        action = store.upsert_document_atomic(
            document=doc_record,
            nodes=nodes,
            spans=spans,
            links=all_links,
            definitions=definitions,
            vectors=vec_map,
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dim,
            tokenizer_id=token_counter.tokenizer_id,
            card=doc_card,
        )
        if action == "added":
            report.docs_added += 1
        elif action == "updated":
            report.docs_updated += 1
        else:
            report.docs_unchanged += 1

        report.nodes_created += len(nodes)
        report.spans_created += len(spans)
        report.links_created += len(all_links)
        report.definitions_created += len(definitions)
        report.extraction_warnings.extend(parsed.extraction_warnings)

    report.total_ms = round((time.monotonic() - t0) * 1000.0, 2)
    report.embedding_ms = round(report.embedding_ms, 2)
    return report
