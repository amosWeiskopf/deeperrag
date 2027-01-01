"""Borderless whitespace-aligned PDF table detector (adapted from SEC/10-K column-edge clustering)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from deeperrag.ingest.pdf_backend import BBox, RawWord

_NUM_RE = re.compile(r"^[(\-]?[$€£]?\(?-?\d[\d,]*(\.\d+)?%?\)?[)%]?$")
_DASH_TOKENS = {"-", "\u2013", "\u2014", "\u2212", "$-", "$\u2013", "$\u2014"}
_YEAR_RE = re.compile(r"(?<!\d)(?:FY\s*)?(19|20)\d{2}(?!\d)", re.IGNORECASE)
_CURRENCY_TOKENS = {"$", "€", "£"}


@dataclass
class PdfWord:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float = 9.5


@dataclass
class PdfLine:
    words: list[PdfWord]
    y0: float
    y1: float
    x0: float
    x1: float

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class PdfCell:
    text: str
    x0: float
    x1: float


@dataclass
class BorderlessTable:
    page: int
    headers: list[str]
    rows: list[list[str]]
    bbox: tuple[float, float, float, float]
    caption: str = ""
    units: str = ""
    unreliable: bool = False


def is_numeric_cell(text: str) -> bool:
    cleaned = text.replace(" ", "")
    return cleaned in _DASH_TOKENS or bool(_NUM_RE.match(cleaned))


def _group_words_into_lines(raw_words: Sequence[RawWord], skip_rects: Sequence[BBox]) -> list[PdfLine]:
    words: list[PdfWord] = []
    for item in raw_words:
        txt = item.text.strip()
        if not txt:
            continue
        r = BBox(item.x0, item.y0, item.x1, item.y1)
        if any(r.intersects(sr) for sr in skip_rects):
            continue
        words.append(
            PdfWord(
                text=txt,
                x0=item.x0,
                y0=item.y0,
                x1=item.x1,
                y1=item.y1,
                size=max(6.0, item.font_size if item.font_size > 0.5 else (item.y1 - item.y0)),
            )
        )

    if not words:
        return []

    words.sort(key=lambda w: (w.y1, w.x0))
    lines: list[PdfLine] = []
    curr: list[PdfWord] = [words[0]]
    curr_y = words[0].y1

    for w in words[1:]:
        if abs(w.y1 - curr_y) <= max(4.0, 0.50 * w.size):
            curr.append(w)
        else:
            curr.sort(key=lambda item: item.x0)
            lines.append(
                PdfLine(
                    words=curr,
                    y0=min(x.y0 for x in curr),
                    y1=max(x.y1 for x in curr),
                    x0=min(x.x0 for x in curr),
                    x1=max(x.x1 for x in curr),
                )
            )
            curr = [w]
            curr_y = w.y1
    if curr:
        curr.sort(key=lambda item: item.x0)
        lines.append(
            PdfLine(
                words=curr,
                y0=min(x.y0 for x in curr),
                y1=max(x.y1 for x in curr),
                x0=min(x.x0 for x in curr),
                x1=max(x.x1 for x in curr),
            )
        )
    lines.sort(key=lambda ln: ln.y0)
    return lines


def split_line_into_cells(line: PdfLine) -> list[PdfCell]:
    """Splits a reading-order line into cells at whitespace gaps > 1.45 em, gluing currency/percent."""
    out: list[PdfCell] = []
    prev: PdfWord | None = None
    for w in line.words:
        gap_limit = max(1.45 * w.size, 7.0)
        is_curr = w.text in _CURRENCY_TOKENS
        if (
            out
            and prev is not None
            and not is_curr
            and out[-1].text not in _CURRENCY_TOKENS
            and (w.x0 - prev.x1) <= gap_limit
        ):
            out[-1].text = f"{out[-1].text} {w.text}"
            out[-1].x1 = w.x1
        else:
            out.append(PdfCell(text=w.text, x0=w.x0, x1=w.x1))
        prev = w

    merged: list[PdfCell] = []
    for c in out:
        if merged and merged[-1].text in _CURRENCY_TOKENS:
            last = merged.pop()
            # Keep the numeric token's x0 (not the far-left accounting '$' x0) so column clustering stays crisp
            merged.append(PdfCell(text=f"{last.text}{c.text}", x0=c.x0, x1=c.x1))
        elif merged and c.text in {"%", ")"}:
            merged[-1].text += c.text
            merged[-1].x1 = c.x1
        else:
            merged.append(c)
    return merged


def _classify_line(cs: list[PdfCell], line: PdfLine) -> str:
    """Y=year header row, T=numeric data row, H=text column header, L=label, O=prose."""
    if len(cs) < 2:
        words = line.text.split()
        if len(words) <= 18 and not line.text.rstrip().endswith("."):
            return "L"
        return "O"

    values = cs[1:] if not is_numeric_cell(cs[0].text) else cs
    if len(values) >= 2 and all(_YEAR_RE.search(c.text) for c in values):
        return "Y"
    num_count = sum(1 for c in values if is_numeric_cell(c.text))
    if num_count >= 2 and num_count >= len(values) - 1:
        return "T"
    if len(cs) == 2 and num_count == 1 and len(cs[0].text.split()) <= 14:
        return "T1"
    if len(cs) >= 3 and num_count == 0 and len(line.text.split()) <= 14:
        return "H"
    return "O"


def _cluster_value_columns(data_rows: list[list[PdfCell]]) -> list[tuple[float, float]]:
    """Clusters numeric value columns by horizontal interval overlap (supports right, left, and centered alignment)."""
    intervals = sorted(
        (c.x0, c.x1)
        for cs in data_rows
        for c in (cs[1:] if cs and not is_numeric_cell(cs[0].text) else cs)
    )
    if not intervals:
        return []
    clusters: list[list[tuple[float, float]]] = []
    curr_lo, curr_hi = intervals[0]
    clusters.append([intervals[0]])
    for lo, hi in intervals[1:]:
        if lo <= curr_hi + 10.0:
            clusters[-1].append((lo, hi))
            curr_lo = min(curr_lo, lo)
            curr_hi = max(curr_hi, hi)
        else:
            clusters.append([(lo, hi)])
            curr_lo, curr_hi = lo, hi
    min_support = max(1, len(data_rows) // 3)
    return [
        (min(x[0] for x in cl), max(x[1] for x in cl))
        for cl in clusters
        if len(cl) >= min_support
    ]


def _place_cells(values: list[PdfCell], cols: list[tuple[float, float]]) -> list[str]:
    if not cols:
        return [c.text for c in values]
    out = [""] * len(cols)
    for c in values:
        c_mid = 0.5 * (c.x0 + c.x1)

        def _col_distance(idx: int) -> tuple[float, float]:
            lo, hi = cols[idx]
            overlap = min(c.x1, hi) - max(c.x0, lo)
            if overlap >= -4.0:
                return (0.0, abs(0.5 * (lo + hi) - c_mid))
            return (1.0, min(abs(c.x1 - hi), abs(c.x0 - lo), abs(0.5 * (lo + hi) - c_mid)))

        best = min(range(len(cols)), key=_col_distance)
        while best < len(cols) and out[best]:
            best += 1
        if best < len(cols):
            out[best] = c.text
    return out


def detect_borderless_tables(
    raw_words: Sequence[RawWord],
    phys_page: int,
    skip_rects: Sequence[BBox],
) -> list[BorderlessTable]:
    """Detects whitespace-aligned borderless tables on a PDF page."""
    lines = _group_words_into_lines(raw_words, skip_rects)
    if len(lines) < 3:
        return []

    parsed = [split_line_into_cells(ln) for ln in lines]
    kinds = [_classify_line(cs, ln) for cs, ln in zip(parsed, lines)]

    tables: list[BorderlessTable] = []
    i = 0
    n = len(lines)
    while i < n:
        if kinds[i] not in ("Y", "H", "T"):
            i += 1
            continue
        start = i
        j = i
        t_rows = 0
        last_t = -1
        while j < n and kinds[j] in ("Y", "H", "T", "T1", "L"):
            if kinds[j] in ("T", "T1"):
                if kinds[j] == "T":
                    t_rows += 1
                last_t = j
            elif kinds[j] == "L" and last_t >= 0 and (j - last_t) > 3:
                break
            j += 1
        if t_rows < 2 or last_t < 0:
            i = max(j, i + 1)
            continue

        region_cells = parsed[start : last_t + 1]
        region_kinds = kinds[start : last_t + 1]
        region_lines = lines[start : last_t + 1]

        t_cell_rows = [cs for cs, k in zip(region_cells, region_kinds) if k == "T"]
        cols = _cluster_value_columns(t_cell_rows)
        if len(cols) < 2:
            i = last_t + 1
            continue

        # Capture up to 3 immediately preceding label lines (e.g., Statement title + period + units)
        caption_parts: list[str] = []
        units_found = ""
        for back in range(max(0, start - 3), start):
            if kinds[back] == "L" and (lines[start].y0 - lines[back].y1) <= 45.0:
                lt = lines[back].text.strip()
                if lt and lt.lower() != "table of contents":
                    caption_parts.append(lt)
        caption = " | ".join(caption_parts)
        for txt_probe in [caption] + [ln.text for ln in region_lines[:2]]:
            um = re.search(
                r"(\(\s*(?:\$?\s*(?:in\s+)?)?(?:dollars\s+in\s+)?(?:thousands|millions|billions)[^)]*\))",
                txt_probe,
                re.IGNORECASE,
            )
            if um:
                units_found = um.group(1).strip()
                break

        # Build header row from Y/H line if present, else generic columns
        header_idx = next((idx for idx, k in enumerate(region_kinds) if k in ("Y", "H")), None)
        if header_idx is not None:
            hcs = region_cells[header_idx]
            if len(hcs) == len(cols) + 1:
                headers = [c.text for c in hcs]
            else:
                # Header may omit first label column (e.g. "   FY2024   FY2025")
                placed_h = _place_cells(hcs if len(hcs) <= len(cols) else hcs[1:], cols)
                label_h = hcs[0].text if len(hcs) > len(cols) else "Line Item"
                headers = [label_h] + [h or f"Col {idx + 1}" for idx, h in enumerate(placed_h)]
        else:
            headers = ["Line Item"] + [f"Col {idx + 1}" for idx in range(len(cols))]

        rows: list[list[str]] = []
        for cs, k in zip(region_cells, region_kinds):
            if k not in ("T", "T1"):
                continue
            if not is_numeric_cell(cs[0].text):
                label = cs[0].text
                vals = _place_cells(cs[1:], cols)
            else:
                label = ""
                vals = _place_cells(cs, cols)
            rows.append([label] + vals)

        if len(rows) >= 2:
            bbox = (
                min(ln.x0 for ln in region_lines),
                min(ln.y0 for ln in region_lines),
                max(ln.x1 for ln in region_lines),
                max(ln.y1 for ln in region_lines),
            )
            empty_cells = sum(1 for r in rows for c in r if not c)
            total_cells = sum(len(r) for r in rows)
            unreliable = total_cells > 0 and (empty_cells / total_cells) > 0.45
            tables.append(
                BorderlessTable(
                    page=phys_page,
                    headers=headers,
                    rows=rows,
                    bbox=bbox,
                    caption=caption,
                    units=units_found,
                    unreliable=unreliable,
                )
            )
        i = last_t + 1

    return tables
