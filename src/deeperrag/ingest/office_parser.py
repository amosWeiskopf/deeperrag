"""Zero-dependency stdlib parsers for DOCX, PPTX, HTML, and CSV/TSV into ParsedDocument."""

from __future__ import annotations

import csv
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path

from deeperrag.ingest.pdf_parser import ParsedBlock, ParsedDocument, _table_rows_to_markdown

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_P_NS = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_SLIDE_NUM_RE = re.compile(r"ppt/slides/slide(\d+)\.xml$")
_VERSION_RE = re.compile(r"\b(?:Version|Rev(?:ision)?)\s*[:#]?\s*(v?\d+(?:\.\d+)*)\b", re.IGNORECASE)
_EFF_DATE_RE = re.compile(
    r"\bEffective\s+Date\s*[:\-]?\s*([A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def _extract_meta_from_blocks(blocks: list[ParsedBlock]) -> tuple[str | None, str | None]:
    doc_version: str | None = None
    effective_date: str | None = None
    for blk in blocks[:12]:
        if doc_version is None:
            vm = _VERSION_RE.search(blk.text)
            if vm:
                doc_version = vm.group(1)
        if effective_date is None:
            dm = _EFF_DATE_RE.search(blk.text)
            if dm:
                effective_date = dm.group(1)
    return doc_version, effective_date


def parse_docx(path: Path) -> ParsedDocument:
    """Parses a .docx Word OpenXML zip file into headings, paragraphs, and native tables."""
    blocks: list[ParsedBlock] = []
    title = ""
    line_num = 0

    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = root.find(f"{_W_NS}body")
    if body is None:
        return ParsedDocument(
            title=path.stem.replace("_", " ").replace("-", " ").title(),
            file_type="docx",
            doc_version=None,
            effective_date=None,
            page_count=0,
            blocks=[],
            flagged_pages={},
            extraction_warnings=[],
        )

    for child in body:
        tag = child.tag
        if tag == f"{_W_NS}p":
            texts = [t.text for t in child.iter(f"{_W_NS}t") if t.text]
            para = " ".join("".join(texts).split()).strip()
            if not para:
                continue
            line_num += 1
            pstyle = None
            ppr = child.find(f"{_W_NS}pPr")
            if ppr is not None:
                ps = ppr.find(f"{_W_NS}pStyle")
                if ps is not None:
                    pstyle = ps.attrib.get(f"{_W_NS}val", "")

            heading_level = 0
            if pstyle:
                ps_low = pstyle.lower()
                if ps_low == "title":
                    heading_level = 1
                elif ps_low.startswith("heading"):
                    m = re.search(r"(\d+)", ps_low)
                    heading_level = min(3, max(1, int(m.group(1)))) if m else 1

            if heading_level > 0:
                if not title and heading_level == 1:
                    title = para
                blocks.append(
                    ParsedBlock(
                        kind="heading",
                        text=para,
                        start_line=line_num,
                        end_line=line_num,
                        heading_level=heading_level,
                    )
                )
            else:
                blocks.append(
                    ParsedBlock(
                        kind="paragraph",
                        text=para,
                        start_line=line_num,
                        end_line=line_num,
                    )
                )
        elif tag == f"{_W_NS}tbl":
            rows: list[list[str]] = []
            for tr in child.findall(f"{_W_NS}tr"):
                row_cells: list[str] = []
                for tc in tr.findall(f"{_W_NS}tc"):
                    cell_txt = " ".join(
                        "".join(t.text for t in p.iter(f"{_W_NS}t") if t.text).strip()
                        for p in tc.findall(f"{_W_NS}p")
                    )
                    row_cells.append(" ".join(cell_txt.split()).strip())
                if any(row_cells):
                    rows.append(row_cells)
            if len(rows) >= 2:
                line_num += 1
                headers = rows[0]
                data_rows = rows[1:]
                caption = (
                    blocks[-1].text
                    if blocks and blocks[-1].kind == "paragraph" and len(blocks[-1].text) <= 140
                    else ""
                )
                blocks.append(
                    ParsedBlock(
                        kind="table",
                        text=_table_rows_to_markdown(headers, data_rows),
                        start_line=line_num,
                        end_line=line_num,
                        table_caption=caption,
                        table_headers=headers,
                        table_rows=data_rows,
                    )
                )

    if not title:
        title = path.stem.replace("_", " ").replace("-", " ").title()
    doc_version, effective_date = _extract_meta_from_blocks(blocks)
    return ParsedDocument(
        title=title,
        file_type="docx",
        doc_version=doc_version,
        effective_date=effective_date,
        page_count=0,
        blocks=blocks,
        flagged_pages={},
        extraction_warnings=[],
    )


def parse_pptx(path: Path) -> ParsedDocument:
    """Parses a .pptx PowerPoint OpenXML zip file slide-by-slide with slide locators and tables."""
    blocks: list[ParsedBlock] = []
    title = ""

    with zipfile.ZipFile(path, "r") as zf:
        slide_entries: list[tuple[int, str]] = []
        for name in zf.namelist():
            m = _SLIDE_NUM_RE.match(name)
            if m:
                slide_entries.append((int(m.group(1)), name))
        slide_entries.sort(key=lambda item: item[0])

        for slide_num, entry in slide_entries:
            root = ET.fromstring(zf.read(entry))
            slide_heading = f"Slide {slide_num}"
            slide_paras: list[str] = []
            slide_tables: list[tuple[list[str], list[list[str]]]] = []

            # Extract text shapes (first title placeholder becomes slide heading)
            for sp in root.iter(f"{_P_NS}sp"):
                nv = sp.find(f"{_P_NS}nvSpPr")
                is_title = False
                if nv is not None:
                    ph = nv.find(f".//{_P_NS}ph")
                    if ph is not None and ph.attrib.get("type", "") in ("title", "ctrTitle"):
                        is_title = True
                para_lines: list[str] = []
                for p in sp.iter(f"{_A_NS}p"):
                    txt = "".join(t.text for t in p.iter(f"{_A_NS}t") if t.text).strip()
                    if txt:
                        para_lines.append(" ".join(txt.split()))
                if not para_lines:
                    continue
                if is_title and slide_heading == f"Slide {slide_num}":
                    slide_heading = f"Slide {slide_num}: {' '.join(para_lines)}"
                    if slide_num == 1 and not title:
                        title = " ".join(para_lines)
                else:
                    slide_paras.extend(para_lines)

            # Extract DrawingML tables (<a:tbl>)
            for tbl in root.iter(f"{_A_NS}tbl"):
                rows: list[list[str]] = []
                for tr in tbl.findall(f"{_A_NS}tr"):
                    cells: list[str] = []
                    for tc in tr.findall(f"{_A_NS}tc"):
                        ctext = " ".join(
                            t.text.strip() for t in tc.iter(f"{_A_NS}t") if t.text and t.text.strip()
                        )
                        cells.append(" ".join(ctext.split()))
                    if any(cells):
                        rows.append(cells)
                if len(rows) >= 2:
                    slide_tables.append((rows[0], rows[1:]))

            blocks.append(
                ParsedBlock(
                    kind="heading",
                    text=slide_heading,
                    start_page=slide_num,
                    end_page=slide_num,
                    heading_level=1,
                )
            )
            for para in slide_paras:
                blocks.append(
                    ParsedBlock(
                        kind="paragraph",
                        text=para,
                        start_page=slide_num,
                        end_page=slide_num,
                    )
                )
            for headers, data_rows in slide_tables:
                blocks.append(
                    ParsedBlock(
                        kind="table",
                        text=_table_rows_to_markdown(headers, data_rows),
                        start_page=slide_num,
                        end_page=slide_num,
                        table_caption=slide_heading,
                        table_headers=headers,
                        table_rows=data_rows,
                    )
                )

    if not title:
        title = path.stem.replace("_", " ").replace("-", " ").title()
    doc_version, effective_date = _extract_meta_from_blocks(blocks)
    return ParsedDocument(
        title=title,
        file_type="pptx",
        doc_version=doc_version,
        effective_date=effective_date,
        page_count=len(slide_entries),
        blocks=blocks,
        flagged_pages={},
        extraction_warnings=[],
    )


class _StructuredHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[ParsedBlock] = []
        self.page_title = ""
        self._skip_depth = 0
        self._in_title = False
        self._curr_heading = 0
        self._in_para = False
        self._in_table = False
        self._in_cell = False
        self._buf: list[str] = []
        self._curr_rows: list[list[str]] = []
        self._curr_row: list[str] = []
        self._line_idx = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
            self._buf = []
        elif t in ("h1", "h2", "h3", "h4"):
            self._flush_para()
            self._curr_heading = min(3, int(t[1]))
            self._buf = []
        elif t in ("p", "li", "blockquote", "pre"):
            self._flush_para()
            self._in_para = True
            self._buf = []
        elif t == "table":
            self._flush_para()
            self._in_table = True
            self._curr_rows = []
        elif t == "tr" and self._in_table:
            self._curr_row = []
        elif t in ("th", "td") and self._in_table:
            self._in_cell = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
            self.page_title = " ".join("".join(self._buf).split()).strip()
            self._buf = []
        elif t in ("h1", "h2", "h3", "h4") and self._curr_heading > 0:
            txt = " ".join("".join(self._buf).split()).strip()
            if txt:
                self._line_idx += 1
                self.blocks.append(
                    ParsedBlock(
                        kind="heading",
                        text=txt,
                        start_line=self._line_idx,
                        end_line=self._line_idx,
                        heading_level=self._curr_heading,
                    )
                )
            self._curr_heading = 0
            self._buf = []
        elif t in ("p", "li", "blockquote", "pre") and self._in_para:
            self._flush_para()
        elif t in ("th", "td") and self._in_cell:
            cell = " ".join("".join(self._buf).split()).strip()
            self._curr_row.append(cell)
            self._in_cell = False
            self._buf = []
        elif t == "tr" and self._in_table:
            if any(self._curr_row):
                self._curr_rows.append(self._curr_row)
            self._curr_row = []
        elif t == "table" and self._in_table:
            if len(self._curr_rows) >= 2:
                self._line_idx += 1
                headers = self._curr_rows[0]
                data_rows = self._curr_rows[1:]
                self.blocks.append(
                    ParsedBlock(
                        kind="table",
                        text=_table_rows_to_markdown(headers, data_rows),
                        start_line=self._line_idx,
                        end_line=self._line_idx,
                        table_headers=headers,
                        table_rows=data_rows,
                    )
                )
            self._in_table = False
            self._curr_rows = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title or self._curr_heading > 0 or self._in_para or self._in_cell:
            self._buf.append(data)

    def _flush_para(self) -> None:
        if not self._in_para:
            return
        txt = " ".join("".join(self._buf).split()).strip()
        if txt:
            self._line_idx += 1
            self.blocks.append(
                ParsedBlock(
                    kind="paragraph",
                    text=txt,
                    start_line=self._line_idx,
                    end_line=self._line_idx,
                )
            )
        self._in_para = False
        self._buf = []


def parse_html(path: Path) -> ParsedDocument:
    """Parses an .html/.htm document into headings, paragraphs, and native HTML tables."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    parser = _StructuredHTMLParser()
    parser.feed(raw)
    parser._flush_para()

    title = parser.page_title
    if not title:
        h1 = next((b.text for b in parser.blocks if b.kind == "heading" and b.heading_level == 1), "")
        title = h1 or path.stem.replace("_", " ").replace("-", " ").title()
    doc_version, effective_date = _extract_meta_from_blocks(parser.blocks)
    return ParsedDocument(
        title=title,
        file_type="html",
        doc_version=doc_version,
        effective_date=effective_date,
        page_count=0,
        blocks=parser.blocks,
        flagged_pages={},
        extraction_warnings=[],
    )


def parse_csv_or_tsv(path: Path) -> ParsedDocument:
    """Parses a .csv or .tsv file directly into a structured table block for row-level indexing."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
    rows = [[cell.strip() for cell in row] for row in reader if any(cell.strip() for cell in row)]
    title = path.stem.replace("_", " ").replace("-", " ").title()
    blocks: list[ParsedBlock] = [
        ParsedBlock(kind="heading", text=title, start_line=1, end_line=1, heading_level=1)
    ]
    if len(rows) >= 2:
        headers = rows[0]
        data_rows = rows[1:]
        blocks.append(
            ParsedBlock(
                kind="table",
                text=_table_rows_to_markdown(headers, data_rows),
                start_line=1,
                end_line=len(rows),
                table_caption=title,
                table_headers=headers,
                table_rows=data_rows,
            )
        )
    elif rows:
        blocks.append(
            ParsedBlock(
                kind="paragraph",
                text=" | ".join(rows[0]),
                start_line=1,
                end_line=1,
            )
        )
    return ParsedDocument(
        title=title,
        file_type="csv",
        doc_version=None,
        effective_date=None,
        page_count=0,
        blocks=blocks,
        flagged_pages={},
        extraction_warnings=[],
    )
