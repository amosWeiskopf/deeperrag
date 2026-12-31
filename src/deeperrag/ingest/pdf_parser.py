"""Layout-aware, table-aware PDF parser using PyMuPDF with scan detection and cross-page stitching."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pymupdf as fitz  # type: ignore[import-untyped]

from deeperrag.ingest.ocr import (
    DoclingOcrEngine,
    OcrBackend,
    ocr_scanned_pdf_pages,
    parse_ocr_markdown_blocks,
)
from deeperrag.ingest.pdf_tables import detect_borderless_tables
from deeperrag.models import ExtractionFlag

_CID_GARBLE_RE = re.compile(r"\(cid:\d+\)|\ufffd")
_DIGIT_RE = re.compile(r"\d+")
_PRINTED_PAGE_RE = re.compile(r"(?:^|\bpage\s+)(\d+)(?:\s+of\s+\d+)?$", re.IGNORECASE)
_HEADING_PATTERN_RE = re.compile(
    r"^(?:"
    r"Appendix\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Exhibit\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Annex\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Schedule\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Amendment\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Rider\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Section\s+\d+(?:\.\d+)*(?:\s*[:.\-]\s*.*)?|"
    r"Article\s+[IVX0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"\d+(?:\.\d+){0,2}\s+[A-Z][^\n]{2,80}"
    r")$"
)
_UNIT_LINE_RE = re.compile(
    r"(\(\s*\$?\s*(?:in\s+)?(?:thousands|millions|billions|%|usd|eur|gbp|bps)[^)]*\)|units?\s*:\s*[^\n]+)",
    re.IGNORECASE,
)
_FOOTNOTE_LINE_RE = re.compile(r"^(?:Note\s*\d*\s*:|Footnote\s*\d*\s*:|\*\s+)", re.IGNORECASE)
_VERSION_RE = re.compile(r"\b(?:Version|Rev(?:ision)?)\s*[:#]?\s*(v?\d+(?:\.\d+)*)\b", re.IGNORECASE)
_EFF_DATE_RE = re.compile(
    r"\bEffective\s+Date\s*[:\-]?\s*([A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


@dataclass
class ParsedBlock:
    kind: str  # "heading" | "paragraph" | "table"
    text: str
    start_page: int | None = None
    end_page: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    printed_page: str | None = None
    bbox: list[float] | None = None
    heading_level: int = 0
    table_caption: str = ""
    table_units: str = ""
    table_headers: list[str] = field(default_factory=list)
    table_rows: list[list[str]] = field(default_factory=list)
    table_footnotes: list[str] = field(default_factory=list)
    extraction_flags: list[ExtractionFlag] = field(default_factory=lambda: ["ok"])


@dataclass
class ParsedDocument:
    title: str
    file_type: str  # "pdf" | "markdown" | "text"
    doc_version: str | None
    effective_date: str | None
    page_count: int
    blocks: list[ParsedBlock]
    flagged_pages: dict[str, list[int]]
    extraction_warnings: list[str]


def _normalize_margin_line(line: str) -> str:
    return _DIGIT_RE.sub("#", " ".join(line.strip().lower().split()))


def _table_rows_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    if not headers and rows:
        headers = rows[0]
        rows = rows[1:]
    if not headers:
        return ""
    clean_h = [c.replace("|", "\\|").strip() for c in headers]
    sep = ["---" for _ in clean_h]
    lines = ["| " + " | ".join(clean_h) + " |", "| " + " | ".join(sep) + " |"]
    for row in rows:
        padded = list(row[: len(clean_h)]) + [""] * max(0, len(clean_h) - len(row))
        lines.append("| " + " | ".join(c.replace("|", "\\|").strip() for c in padded) + " |")
    return "\n".join(lines)


def _rect_overlaps_any(bbox: tuple[float, float, float, float], rects: list[fitz.Rect]) -> bool:
    r = fitz.Rect(bbox)
    for tr in rects:
        inter = r & tr
        if not inter.is_empty and (inter.get_area() / max(1.0, r.get_area())) > 0.35:
            return True
    return False


def parse_pdf(
    path: Path,
    header_footer_page_ratio: float = 0.60,
    ocr_enabled: bool = False,
    ocr_backend: OcrBackend = "docling",
    ocr_docling_engine: DoclingOcrEngine = "auto",
    ocr_force_full_page: bool = True,
    ocr_languages: Sequence[str] = ("en",),
) -> ParsedDocument:
    doc = fitz.open(str(path))
    try:
        page_count = len(doc)
        toc = doc.get_toc(simple=True) or []
        toc_by_page: dict[int, list[tuple[int, str]]] = {}
        for level, title, page_num in toc:
            if 1 <= page_num <= page_count and title.strip():
                toc_by_page.setdefault(int(page_num), []).append((int(level), title.strip()))

        raw_pages_lines: list[list[dict[str, Any]]] = []
        raw_pages_tables: list[list[dict[str, Any]]] = []
        flagged_pages: dict[str, list[int]] = {}
        page_flags_map: dict[int, list[ExtractionFlag]] = {}
        printed_pages: dict[int, str | None] = {}
        all_font_sizes: list[float] = []

        for p_idx in range(page_count):
            phys_page = p_idx + 1
            page = doc[p_idx]
            page_area = max(1.0, float(page.rect.width * page.rect.height))
            plain_text = page.get_text("text") or ""
            stripped_chars = len(plain_text.strip())

            # Detect raster image coverage
            img_area = 0.0
            images = page.get_images(full=True)
            for img in images:
                xref = img[0]
                for rect in page.get_image_rects(xref):
                    img_area += max(0.0, float(rect.width * rect.height))
            img_ratio = min(1.0, img_area / page_area)

            garble_hits = len(_CID_GARBLE_RE.findall(plain_text))
            garble_ratio = garble_hits / max(1, stripped_chars)

            flags: list[ExtractionFlag] = []
            if stripped_chars < 25 and (len(images) > 0 or img_ratio >= 0.25):
                flags.append("image_only")
                flagged_pages.setdefault("image_only", []).append(phys_page)
            elif 25 <= stripped_chars < 120 and img_ratio >= 0.40:
                flags.append("low_text_with_image")
                flagged_pages.setdefault("low_text_with_image", []).append(phys_page)
            if garble_ratio > 0.10:
                flags.append("garbled_encoding")
                flagged_pages.setdefault("garbled_encoding", []).append(phys_page)

            # Extract boxed ruled tables with PyMuPDF ONLY when the page has vertical column lines or cell boxes
            # (horizontal-only SEC underline rules are handled 50x faster and cleaner by detect_borderless_tables).
            table_rects: list[fitz.Rect] = []
            page_tables: list[dict[str, Any]] = []
            try:
                drawings = page.get_drawings()
                max_cell_w = float(page.rect.width) * 0.52
                verts = 0
                horiz = 0
                unfilled_boxes = 0
                for d in drawings:
                    r = d.get("rect")
                    if r is None:
                        continue
                    w, h = float(r.width), float(r.height)
                    # Require true vertical+horizontal grid lines or unfilled cell boxes (exclude shaded SEC stripes/fills)
                    if h >= 18.0 and w <= 2.0:
                        verts += 1
                    elif w >= 60.0 and h <= 2.0:
                        horiz += 1
                    elif (
                        d.get("fill") is None
                        and d.get("color") is not None
                        and 25.0 <= w <= max_cell_w
                        and 14.0 <= h <= 45.0
                    ):
                        unfilled_boxes += 1
                has_ruled_grid = (verts >= 4 and horiz >= 4) or unfilled_boxes >= 6
                finder = page.find_tables() if has_ruled_grid else None
                for tbl in (finder.tables if finder is not None else []):
                    data = tbl.extract() or []
                    cleaned_rows = [
                        [("" if cell is None else " ".join(str(cell).split())) for cell in row]
                        for row in data
                    ]
                    cleaned_rows = [r for r in cleaned_rows if any(c for c in r)]
                    if len(cleaned_rows) < 2:
                        continue
                    col_lens = {len(r) for r in cleaned_rows}
                    total_cells = sum(len(r) for r in cleaned_rows)
                    empty_cells = sum(1 for r in cleaned_rows for c in r if not c)
                    unreliable = (len(col_lens) > 1) or (
                        total_cells > 0 and (empty_cells / total_cells) > 0.45
                    )
                    if unreliable and "unreliable_table" not in flags:
                        flags.append("unreliable_table")
                        flagged_pages.setdefault("unreliable_table", []).append(phys_page)
                    rect = fitz.Rect(tbl.bbox)
                    table_rects.append(rect)
                    page_tables.append(
                        {
                            "bbox": [round(float(v), 2) for v in tbl.bbox],
                            "y0": float(rect.y0),
                            "y1": float(rect.y1),
                            "headers": cleaned_rows[0],
                            "rows": cleaned_rows[1:],
                            "unreliable": unreliable,
                        }
                    )
            except Exception:
                pass

            if "image_only" not in flags:
                try:
                    for btbl in detect_borderless_tables(page, phys_page, table_rects):
                        rect = fitz.Rect(btbl.bbox)
                        table_rects.append(rect)
                        if btbl.unreliable and "unreliable_table" not in flags:
                            flags.append("unreliable_table")
                            flagged_pages.setdefault("unreliable_table", []).append(phys_page)
                        page_tables.append(
                            {
                                "bbox": [round(float(v), 2) for v in btbl.bbox],
                                "y0": float(rect.y0),
                                "y1": float(rect.y1),
                                "headers": btbl.headers,
                                "rows": btbl.rows,
                                "caption": btbl.caption,
                                "units": btbl.units,
                                "unreliable": btbl.unreliable,
                            }
                        )
                except Exception:
                    pass

            if not flags:
                flags = ["ok"]
            page_flags_map[phys_page] = flags

            # Extract lines with font size and bold info outside table bboxes
            text_dict = page.get_text("dict")
            page_lines: list[dict[str, Any]] = []
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    bbox = tuple(line.get("bbox", (0, 0, 0, 0)))
                    if _rect_overlaps_any(bbox, table_rects):
                        continue
                    spans = line.get("spans", [])
                    text = "".join(s.get("text", "") for s in spans).strip()
                    if not text:
                        continue
                    sizes = [float(s.get("size", 10.0)) for s in spans if s.get("text", "").strip()]
                    bold = any(
                        (int(s.get("flags", 0)) & 16) != 0 or "bold" in str(s.get("font", "")).lower()
                        for s in spans
                    )
                    max_size = max(sizes) if sizes else 10.0
                    all_font_sizes.append(max_size)
                    page_lines.append(
                        {
                            "text": text,
                            "bbox": [round(float(v), 2) for v in bbox],
                            "y0": float(bbox[1]),
                            "y1": float(bbox[3]),
                            "font_size": max_size,
                            "bold": bold,
                            "page_height": float(page.rect.height),
                        }
                    )
            page_lines.sort(key=lambda ln: ln["y0"])
            raw_pages_lines.append(page_lines)
            raw_pages_tables.append(page_tables)

            # Detect printed page label from top/bottom margin lines
            printed_label = None
            margin_candidates = (page_lines[:2] + page_lines[-2:]) if page_lines else []
            for ln in margin_candidates:
                m = _PRINTED_PAGE_RE.search(ln["text"].strip())
                if m:
                    printed_label = m.group(1)
            printed_pages[phys_page] = printed_label

        # Detect repeated running headers/footers on >= 60% of pages (including 2-page PDFs)
        repeated_margins: set[str] = set()
        if page_count >= 2:
            margin_counts: Counter[str] = Counter()
            for page_lines in raw_pages_lines:
                seen_on_page: set[str] = set()
                for ln in page_lines[:2] + page_lines[-2:]:
                    norm = _normalize_margin_line(ln["text"])
                    if norm and len(norm) <= 120:
                        seen_on_page.add(norm)
                for norm in seen_on_page:
                    margin_counts[norm] += 1
            threshold = max(2, int(page_count * header_footer_page_ratio + 0.999))
            repeated_margins = {k for k, v in margin_counts.items() if v >= threshold}

        median_font = statistics.median(all_font_sizes) if all_font_sizes else 10.0

        # Run Docling v2 (default) or tesseract OCR selectively on flagged image_only pages when enabled
        ocr_pages_map = {}
        ocr_warnings: list[str] = []
        if ocr_enabled and flagged_pages.get("image_only"):
            ocr_batch = ocr_scanned_pdf_pages(
                doc,
                flagged_pages["image_only"],
                backend=ocr_backend,
                docling_engine=ocr_docling_engine,
                force_full_page=ocr_force_full_page,
                languages=ocr_languages,
            )
            ocr_pages_map = ocr_batch.pages
            ocr_warnings.extend(ocr_batch.warnings)

        # Assemble ordered blocks across pages with cross-page paragraph/table stitching
        blocks: list[ParsedBlock] = []
        doc_title = (doc.metadata or {}).get("title", "").strip()
        doc_version: str | None = None
        effective_date: str | None = None

        for p_idx in range(page_count):
            phys_page = p_idx + 1
            p_flags = page_flags_map[phys_page]
            printed = printed_pages.get(phys_page)
            if "image_only" in p_flags:
                ocr_res = ocr_pages_map.get(phys_page)
                if ocr_res is not None and ocr_res.markdown_text:
                    flagged_pages.setdefault("ocr_fallback", []).append(phys_page)
                    for bkind, btxt, bhdrs, brows in parse_ocr_markdown_blocks(ocr_res.markdown_text):
                        if bkind == "heading":
                            blocks.append(
                                ParsedBlock(
                                    kind="heading",
                                    text=btxt,
                                    start_page=phys_page,
                                    end_page=phys_page,
                                    printed_page=printed,
                                    heading_level=2,
                                    extraction_flags=["ocr_fallback"],
                                )
                            )
                        elif bkind == "table":
                            blocks.append(
                                ParsedBlock(
                                    kind="table",
                                    text=_table_rows_to_markdown(bhdrs, brows),
                                    start_page=phys_page,
                                    end_page=phys_page,
                                    printed_page=printed,
                                    table_headers=bhdrs,
                                    table_rows=brows,
                                    extraction_flags=["ocr_fallback"],
                                )
                            )
                        else:
                            blocks.append(
                                ParsedBlock(
                                    kind="paragraph",
                                    text=btxt,
                                    start_page=phys_page,
                                    end_page=phys_page,
                                    printed_page=printed,
                                    extraction_flags=["ocr_fallback"],
                                )
                            )
                continue

            page_lines = [
                ln
                for ln in raw_pages_lines[p_idx]
                if _normalize_margin_line(ln["text"]) not in repeated_margins
                and not (
                    _PRINTED_PAGE_RE.fullmatch(ln["text"].strip())
                    and (ln["y0"] <= ln["page_height"] * 0.10 or ln["y1"] >= ln["page_height"] * 0.90)
                )
            ]
            # Merge lines and tables in vertical reading order
            items: list[tuple[float, str, dict[str, Any]]] = []
            for ln in page_lines:
                items.append((ln["y0"], "line", ln))
            for tbl in raw_pages_tables[p_idx]:
                items.append((tbl["y0"], "table", tbl))
            items.sort(key=lambda x: x[0])

            toc_entries = {t.lower(): lvl for lvl, t in toc_by_page.get(phys_page, [])}
            pending_para_lines: list[str] = []
            pending_para_bboxes: list[list[float]] = []
            pending_para_page = phys_page

            def flush_paragraph() -> None:
                nonlocal pending_para_lines, pending_para_bboxes
                if not pending_para_lines:
                    return
                para_text = " ".join(pending_para_lines).strip()
                para_text = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1\2", para_text)
                merged_bbox = (
                    [
                        round(min(b[0] for b in pending_para_bboxes), 2),
                        round(min(b[1] for b in pending_para_bboxes), 2),
                        round(max(b[2] for b in pending_para_bboxes), 2),
                        round(max(b[3] for b in pending_para_bboxes), 2),
                    ]
                    if pending_para_bboxes
                    else None
                )
                pending_para_lines = []
                pending_para_bboxes = []
                if not para_text:
                    return
                if (
                    blocks
                    and blocks[-1].kind == "paragraph"
                    and blocks[-1].end_page == phys_page - 1
                    and not re.search(r"[.!?:;\"')]$", blocks[-1].text.strip())
                    and para_text[0].islower()
                ):
                    blocks[-1].text = f"{blocks[-1].text} {para_text}"
                    blocks[-1].end_page = phys_page
                    return
                blocks.append(
                    ParsedBlock(
                        kind="paragraph",
                        text=para_text,
                        start_page=pending_para_page,
                        end_page=phys_page,
                        printed_page=printed,
                        bbox=merged_bbox,
                        extraction_flags=list(p_flags),
                    )
                )

            for _, item_kind, item in items:
                if item_kind == "table":
                    flush_paragraph()
                    caption = str(item.get("caption") or "")
                    units = str(item.get("units") or "")
                    if not caption and blocks and blocks[-1].kind == "paragraph" and len(blocks[-1].text) <= 180:
                        prev_t = blocks[-1].text
                        if re.search(r"\b(table|schedule|summary|financial|revenue|statement)\b", prev_t, re.I) or _UNIT_LINE_RE.search(prev_t):
                            caption = prev_t
                            um = _UNIT_LINE_RE.search(prev_t)
                            if um and not units:
                                units = um.group(1).strip()
                    # Stitch multi-page continuation table with identical column headers
                    if (
                        blocks
                        and blocks[-1].kind == "table"
                        and blocks[-1].end_page == phys_page - 1
                        and blocks[-1].table_headers == item["headers"]
                    ):
                        blocks[-1].table_rows.extend(item["rows"])
                        blocks[-1].end_page = phys_page
                        blocks[-1].text = _table_rows_to_markdown(
                            blocks[-1].table_headers, blocks[-1].table_rows
                        )
                        continue

                    md_table = _table_rows_to_markdown(item["headers"], item["rows"])
                    t_flags: list[ExtractionFlag] = (
                        ["unreliable_table"] if item["unreliable"] else list(p_flags)
                    )
                    blocks.append(
                        ParsedBlock(
                            kind="table",
                            text=md_table,
                            start_page=phys_page,
                            end_page=phys_page,
                            printed_page=printed,
                            bbox=item["bbox"],
                            table_caption=caption,
                            table_units=units,
                            table_headers=item["headers"],
                            table_rows=item["rows"],
                            extraction_flags=t_flags,
                        )
                    )
                    continue

                text = item["text"].strip()
                if not text:
                    continue
                if phys_page <= 2:
                    if doc_version is None:
                        vm = _VERSION_RE.search(text)
                        if vm:
                            doc_version = vm.group(1)
                    if effective_date is None:
                        dm = _EFF_DATE_RE.search(text)
                        if dm:
                            effective_date = dm.group(1)

                # Attach footnote directly to immediately preceding table
                if blocks and blocks[-1].kind == "table" and blocks[-1].end_page == phys_page and _FOOTNOTE_LINE_RE.match(text):
                    blocks[-1].table_footnotes.append(text)
                    continue

                # Determine if line is a heading via TOC, font size, bold, or heading regex
                norm_t = text.lower()
                heading_level = 0
                if norm_t in toc_entries:
                    heading_level = max(1, min(3, toc_entries[norm_t]))
                elif (
                    len(text) <= 110
                    and not text.endswith(".")
                    and (
                        item["font_size"] >= median_font * 1.25
                        or (item["font_size"] >= median_font * 1.12 and item["bold"])
                    )
                ):
                    heading_level = 1 if item["font_size"] >= median_font * 1.40 else 2
                elif len(text) <= 100 and _HEADING_PATTERN_RE.match(text) and (item["bold"] or item["font_size"] >= median_font):
                    heading_level = 1 if re.match(r"^(Appendix|Exhibit|Annex|Schedule|Article|Amendment|Rider)\b", text, re.I) else 2

                if heading_level > 0:
                    flush_paragraph()
                    if not doc_title and phys_page == 1 and heading_level == 1:
                        doc_title = text
                    blocks.append(
                        ParsedBlock(
                            kind="heading",
                            text=text,
                            start_page=phys_page,
                            end_page=phys_page,
                            printed_page=printed,
                            bbox=item["bbox"],
                            heading_level=heading_level,
                            extraction_flags=list(p_flags),
                        )
                    )
                else:
                    if not pending_para_lines:
                        pending_para_page = phys_page
                    pending_para_lines.append(text)
                    if item.get("bbox"):
                        pending_para_bboxes.append(item["bbox"])

            flush_paragraph()

        if not doc_title:
            doc_title = path.stem.replace("_", " ").replace("-", " ").title()

        warnings: list[str] = []
        for flag_name, pages in sorted(flagged_pages.items()):
            warnings.append(
                f"Document '{doc_title}' ({path.name}) has {flag_name} on physical page(s): {pages}."
            )
        warnings.extend(ocr_warnings)

        return ParsedDocument(
            title=doc_title,
            file_type="pdf",
            doc_version=doc_version,
            effective_date=effective_date,
            page_count=page_count,
            blocks=blocks,
            flagged_pages=flagged_pages,
            extraction_warnings=warnings,
        )
    finally:
        doc.close()
