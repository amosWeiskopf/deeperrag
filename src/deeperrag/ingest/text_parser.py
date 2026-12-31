"""Markdown and plain text parsers with 1-indexed line locators and table/frontmatter support."""

from __future__ import annotations

import re
from pathlib import Path

from deeperrag.ingest.pdf_parser import ParsedBlock, ParsedDocument

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_TEXT_HEADING_RE = re.compile(
    r"^(?:"
    r"Appendix\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Exhibit\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Annex\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Schedule\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Amendment\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Rider\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Section\s+\d+(?:\.\d+)*(?:\s*[:.\-]\s*.*)?|"
    r"Article\s+[IVX0-9]+(?:\s*[:.\-]\s*.*)?|"
    r"Definitions(?:\s*[:.\-]\s*.*)?|"
    r"Glossary(?:\s*[:.\-]\s*.*)?"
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


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_frontmatter(lines: list[str]) -> tuple[dict[str, str], int]:
    if not lines or lines[0].strip() != "---":
        return {}, 0
    meta: dict[str, str] = {}
    for idx in range(1, min(len(lines), 40)):
        if lines[idx].strip() == "---":
            return meta, idx + 1
        if ":" in lines[idx]:
            k, v = lines[idx].split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return {}, 0


def parse_markdown_or_text(path: Path) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    is_md = path.suffix.lower() in (".md", ".markdown")
    file_type = "markdown" if is_md else "text"

    frontmatter, start_idx = _parse_frontmatter(lines) if is_md else ({}, 0)
    doc_title = frontmatter.get("title", "")
    doc_version = frontmatter.get("version") or frontmatter.get("doc_version")
    effective_date = frontmatter.get("effective_date")

    blocks: list[ParsedBlock] = []
    i = start_idx
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        if i < 20:
            if doc_version is None:
                vm = _VERSION_RE.search(stripped)
                if vm:
                    doc_version = vm.group(1)
            if effective_date is None:
                dm = _EFF_DATE_RE.search(stripped)
                if dm:
                    effective_date = dm.group(1)

        # Markdown heading
        if is_md:
            hm = _MD_HEADING_RE.match(stripped)
            if hm:
                level = min(3, len(hm.group(1)))
                heading_text = hm.group(2).strip()
                if not doc_title and level == 1:
                    doc_title = heading_text
                blocks.append(
                    ParsedBlock(
                        kind="heading",
                        text=heading_text,
                        start_line=i + 1,
                        end_line=i + 1,
                        heading_level=level,
                    )
                )
                i += 1
                continue

        # Plain-text heading (or markdown plain section label)
        if not is_md and len(stripped) <= 100 and _TEXT_HEADING_RE.match(stripped):
            level = 1 if re.match(r"^(Appendix|Exhibit|Annex|Schedule|Article|Amendment|Rider|Definitions|Glossary)\b", stripped, re.I) else 2
            blocks.append(
                ParsedBlock(
                    kind="heading",
                    text=stripped,
                    start_line=i + 1,
                    end_line=i + 1,
                    heading_level=level,
                )
            )
            i += 1
            continue

        # Markdown pipe table detection
        if "|" in stripped and (i + 1) < n and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            start_line = i + 1
            headers = _split_md_row(stripped)
            table_rows: list[list[str]] = []
            raw_table_lines = [stripped, lines[i + 1].strip()]
            i += 2
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                row_cells = _split_md_row(lines[i])
                table_rows.append(row_cells)
                raw_table_lines.append(lines[i].strip())
                i += 1
            end_line = i
            footnotes: list[str] = []
            while i < n and _FOOTNOTE_LINE_RE.match(lines[i].strip()):
                footnotes.append(lines[i].strip())
                end_line = i + 1
                i += 1

            caption = ""
            units = ""
            if blocks and blocks[-1].kind == "paragraph" and len(blocks[-1].text) <= 180:
                prev_t = blocks[-1].text
                if re.search(r"\b(table|schedule|summary|financial|revenue|metrics|comparison)\b", prev_t, re.I) or _UNIT_LINE_RE.search(prev_t):
                    caption = prev_t
                    um = _UNIT_LINE_RE.search(prev_t)
                    if um:
                        units = um.group(1).strip()

            blocks.append(
                ParsedBlock(
                    kind="table",
                    text="\n".join(raw_table_lines),
                    start_line=start_line,
                    end_line=end_line,
                    table_caption=caption,
                    table_units=units,
                    table_headers=headers,
                    table_rows=table_rows,
                    table_footnotes=footnotes,
                )
            )
            continue

        # Regular paragraph block (collect until blank line, heading, or table)
        start_line = i + 1
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if not nxt:
                break
            if is_md and _MD_HEADING_RE.match(nxt):
                break
            if not is_md and len(nxt) <= 100 and _TEXT_HEADING_RE.match(nxt):
                break
            if "|" in nxt and (i + 1) < n and _MD_TABLE_SEP_RE.match(lines[i + 1]):
                break
            para_lines.append(nxt)
            i += 1
        end_line = i
        para_text = "\n".join(para_lines)
        if not doc_title and start_line <= 3 and len(para_lines) == 1 and len(para_text) <= 100:
            doc_title = para_text
        blocks.append(
            ParsedBlock(
                kind="paragraph",
                text=para_text,
                start_line=start_line,
                end_line=end_line,
            )
        )

    if not doc_title:
        doc_title = path.stem.replace("_", " ").replace("-", " ").title()

    return ParsedDocument(
        title=doc_title,
        file_type=file_type,
        doc_version=doc_version,
        effective_date=effective_date,
        page_count=0,
        blocks=blocks,
        flagged_pages={},
        extraction_warnings=[],
    )
