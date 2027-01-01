"""Permissive Apache-2.0 / BSD-3-Clause PDF backend built on pypdfium2 (Google PDFium)."""

from __future__ import annotations

import ctypes
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium  # type: ignore[import-untyped]
import pypdfium2.raw as pdfium_c  # type: ignore[import-untyped]


@dataclass(frozen=True)
class BBox:
    """Top-left PDF coordinate rectangle (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def intersects(self, other: BBox) -> bool:
        return (
            min(self.x1, other.x1) > max(self.x0, other.x0)
            and min(self.y1, other.y1) > max(self.y0, other.y0)
        )

    def overlap_ratio(self, other: BBox) -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        return inter / max(1.0, self.area)

    def as_list(self) -> list[float]:
        return [round(self.x0, 2), round(self.y0, 2), round(self.x1, 2), round(self.y1, 2)]

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class RawWord:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float
    bold: bool


@dataclass
class RuledTable:
    bbox: BBox
    headers: list[str]
    rows: list[list[str]]
    unreliable: bool


def _cluster_coords(values: list[float], tol: float = 4.0) -> list[float]:
    if not values:
        return []
    vals = sorted(values)
    clusters: list[list[float]] = [[vals[0]]]
    for v in vals[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


def _word_is_bold(tp: Any, char_idx: int) -> bool:
    flags = ctypes.c_int(0)
    buf_len = pdfium_c.FPDFText_GetFontInfo(tp, char_idx, None, 0, ctypes.byref(flags))
    if buf_len <= 0:
        return bool(flags.value & (1 << 18))
    buf = ctypes.create_string_buffer(buf_len)
    pdfium_c.FPDFText_GetFontInfo(tp, char_idx, buf, buf_len, ctypes.byref(flags))
    fname = buf.value.decode("utf-8", errors="ignore").lower()
    # PDF font descriptor bit 18 (ForceBold) or bold/black/semibold/demi font name
    return bool(flags.value & (1 << 18)) or any(
        tok in fname for tok in ("bold", "black", "heavy", "demi", "semibold", "medi")
    )


class PdfBackendPage:
    """Single PDF page backed by pypdfium2."""

    def __init__(self, page: Any) -> None:
        self._page = page
        self.width = float(page.get_width())
        self.height = float(page.get_height())
        self._textpage: Any = None
        self._words_cache: list[RawWord] | None = None

    def _get_tp(self) -> Any:
        if self._textpage is None:
            self._textpage = self._page.get_textpage()
        return self._textpage

    def close(self) -> None:
        if self._textpage is not None:
            self._textpage.close()
            self._textpage = None
        self._page.close()

    def get_plain_text(self) -> str:
        tp = self._get_tp()
        return str(tp.get_text_bounded() or "")

    def get_image_coverage(self) -> tuple[int, float]:
        img_count = 0
        img_area = 0.0
        for obj in self._page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
            img_count += 1
            try:
                l, b, r, t = obj.get_bounds()
                img_area += max(0.0, float(r - l)) * max(0.0, float(t - b))
            except Exception:
                pass
        return img_count, img_area

    def get_path_count(self) -> int:
        return sum(1 for _ in self._page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH]))

    def get_words(self) -> list[RawWord]:
        if self._words_cache is not None:
            return self._words_cache
        tp = self._get_tp()
        n = int(pdfium_c.FPDFText_CountChars(tp))
        if n <= 0:
            self._words_cache = []
            return []

        h = self.height
        left = ctypes.c_double()
        right = ctypes.c_double()
        bottom = ctypes.c_double()
        top = ctypes.c_double()

        words: list[RawWord] = []
        buf_chars: list[str] = []
        w_x0 = 0.0
        w_y0 = 0.0
        w_x1 = 0.0
        w_y1 = 0.0
        w_fs = 10.0
        w_first_idx = -1
        prev_x1 = 0.0
        prev_y1 = 0.0

        def _flush() -> None:
            nonlocal buf_chars, w_first_idx
            if not buf_chars:
                return
            txt = "".join(buf_chars).strip()
            if txt and w_first_idx >= 0:
                words.append(
                    RawWord(
                        text=txt,
                        x0=w_x0,
                        y0=w_y0,
                        x1=w_x1,
                        y1=w_y1,
                        font_size=w_fs if w_fs > 0.5 else max(6.0, w_y1 - w_y0),
                        bold=_word_is_bold(tp, w_first_idx),
                    )
                )
            buf_chars = []
            w_first_idx = -1

        get_uni = pdfium_c.FPDFText_GetUnicode
        get_box = pdfium_c.FPDFText_GetCharBox
        get_fs = pdfium_c.FPDFText_GetFontSize
        last_eff_fs = 10.0

        for i in range(n):
            code = int(get_uni(tp, i))
            if code <= 32 or code == 0x00A0 or (0x2000 <= code <= 0x200B) or code == 0xFEFF:
                _flush()
                continue
            ch = chr(code)
            ok = get_box(tp, i, ctypes.byref(left), ctypes.byref(right), ctypes.byref(bottom), ctypes.byref(top))
            if not ok:
                continue
            cx0 = float(left.value)
            cx1 = float(right.value)
            cy0 = h - float(top.value)
            cy1 = h - float(bottom.value)
            if cy1 < cy0:
                cy0, cy1 = cy1, cy0
            if cx1 < cx0:
                cx0, cx1 = cx1, cx0
            box_h = max(0.5, cy1 - cy0)
            fs = float(get_fs(tp, i))
            # FPDFText_GetFontSize returns the unscaled Tf font size, which can be 10x-50x too large
            # or too small on CTM-scaled PDFs (e.g. 416 pt Tf scaled by 0.02 CTM -> 6.3 pt rendered glyph).
            # Anchor effective font size to actual rendered glyph box height whenever Tf disagrees.
            if ch.isalnum():
                if 0.70 * box_h <= fs <= 2.40 * box_h:
                    eff_fs = fs
                else:
                    eff_fs = max(4.5, box_h * 1.32)
                last_eff_fs = eff_fs
            else:
                if 0.50 * box_h <= fs <= max(2.80 * box_h, last_eff_fs * 1.35) and fs <= 72.0:
                    eff_fs = fs
                else:
                    eff_fs = last_eff_fs if buf_chars else max(4.5, min(box_h * 1.32, 36.0))

            if buf_chars:
                # Split words on significant horizontal gap (columns without spaces) or baseline jump
                h_gap = cx0 - prev_x1
                v_jump = abs(cy1 - prev_y1)
                if h_gap > max(eff_fs * 0.42, 3.5) or h_gap < -eff_fs * 0.6 or v_jump > max(eff_fs * 0.55, 4.5):
                    _flush()

            if not buf_chars:
                buf_chars = [ch]
                w_x0, w_y0, w_x1, w_y1 = cx0, cy0, cx1, cy1
                w_fs = eff_fs
                w_first_idx = i
            else:
                buf_chars.append(ch)
                if cx0 < w_x0:
                    w_x0 = cx0
                if cy0 < w_y0:
                    w_y0 = cy0
                if cx1 > w_x1:
                    w_x1 = cx1
                if cy1 > w_y1:
                    w_y1 = cy1
                if eff_fs > w_fs:
                    w_fs = eff_fs
            prev_x1 = cx1
            prev_y1 = cy1

        _flush()
        self._words_cache = words
        return words

    def extract_ruled_tables(self, words: list[RawWord]) -> list[RuledTable]:
        """Detects genuine ruled-grid / boxed PDF tables from stroked vector paths and bins words into cells."""
        h = self.height
        max_cell_w = self.width * 0.55

        verts: list[BBox] = []
        horiz: list[BBox] = []
        boxes: list[BBox] = []
        stroke_c = ctypes.c_int(0)
        fill_c = ctypes.c_int(0)

        for obj in self._page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH]):
            try:
                pdfium_c.FPDFPath_GetDrawMode(obj, ctypes.byref(fill_c), ctypes.byref(stroke_c))
                if stroke_c.value == 0:
                    continue
                l, b, r, t = obj.get_bounds()
            except Exception:
                continue
            bx = BBox(float(l), h - float(t), float(r), h - float(b))
            bw, bh = bx.width, bx.height
            if bh >= 18.0 and bw <= 2.5:
                verts.append(bx)
            elif bw >= 60.0 and bh <= 2.5:
                horiz.append(bx)
            elif 22.0 <= bw <= max_cell_w and 12.0 <= bh <= 52.0:
                boxes.append(bx)

        has_ruled_grid = (len(verts) >= 4 and len(horiz) >= 4) or len(boxes) >= 6
        if not has_ruled_grid:
            return []

        primitives = boxes if len(boxes) >= 6 else (verts + horiz)
        # Connected-component clustering of nearby grid primitives (tolerance 5 pt)
        n_prim = len(primitives)
        visited = [False] * n_prim
        groups: list[list[BBox]] = []

        def _near(a: BBox, b: BBox, pad: float = 5.0) -> bool:
            return (
                min(a.x1, b.x1) + pad >= max(a.x0, b.x0)
                and min(a.y1, b.y1) + pad >= max(a.y0, b.y0)
            )

        for idx in range(n_prim):
            if visited[idx]:
                continue
            visited[idx] = True
            stack = [idx]
            comp: list[BBox] = []
            while stack:
                cur = stack.pop()
                comp.append(primitives[cur])
                for nxt in range(n_prim):
                    if not visited[nxt] and _near(primitives[cur], primitives[nxt]):
                        visited[nxt] = True
                        stack.append(nxt)
            if len(comp) >= 4:
                groups.append(comp)

        out: list[RuledTable] = []
        for comp in groups:
            xs = _cluster_coords([v for b in comp for v in (b.x0, b.x1)], tol=4.5)
            ys = _cluster_coords([v for b in comp for v in (b.y0, b.y1)], tol=4.5)
            if len(xs) < 3 or len(ys) < 3:
                continue
            tbbox = BBox(xs[0], ys[0], xs[-1], ys[-1])
            n_rows = len(ys) - 1
            n_cols = len(xs) - 1
            grid: list[list[list[RawWord]]] = [[[] for _ in range(n_cols)] for _ in range(n_rows)]

            for w in words:
                cx = 0.5 * (w.x0 + w.x1)
                cy = 0.5 * (w.y0 + w.y1)
                if not (tbbox.x0 - 2.0 <= cx <= tbbox.x1 + 2.0 and tbbox.y0 - 2.0 <= cy <= tbbox.y1 + 2.0):
                    continue
                r_idx = -1
                for ri in range(n_rows):
                    if ys[ri] - 2.0 <= cy <= ys[ri + 1] + 2.0:
                        r_idx = ri
                        break
                c_idx = -1
                for ci in range(n_cols):
                    if xs[ci] - 2.0 <= cx <= xs[ci + 1] + 2.0:
                        c_idx = ci
                        break
                if r_idx >= 0 and c_idx >= 0:
                    grid[r_idx][c_idx].append(w)

            cleaned_rows: list[list[str]] = []
            for ri in range(n_rows):
                row_txt: list[str] = []
                for ci in range(n_cols):
                    cell_words = sorted(grid[ri][ci], key=lambda x: (round(x.y0 / 4.0), x.x0))
                    row_txt.append(" ".join(x.text for x in cell_words).strip())
                if any(row_txt):
                    cleaned_rows.append(row_txt)

            if len(cleaned_rows) < 2:
                continue
            # Drop completely empty columns
            non_empty_cols = [
                ci for ci in range(n_cols) if any(row[ci] for row in cleaned_rows)
            ]
            if len(non_empty_cols) < 2:
                continue
            cleaned_rows = [[row[ci] for ci in non_empty_cols] for row in cleaned_rows]

            total_cells = sum(len(r) for r in cleaned_rows)
            empty_cells = sum(1 for r in cleaned_rows for c in r if not c)
            unreliable = total_cells > 0 and (empty_cells / total_cells) > 0.45
            out.append(
                RuledTable(
                    bbox=tbbox,
                    headers=cleaned_rows[0],
                    rows=cleaned_rows[1:],
                    unreliable=unreliable,
                )
            )
        out.sort(key=lambda t: t.bbox.y0)
        return out


class PdfBackendDoc:
    """Document wrapper over pypdfium2.PdfDocument (Apache-2.0 / BSD-3-Clause)."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._doc = pdfium.PdfDocument(str(self._path))

    def __len__(self) -> int:
        return len(self._doc)

    @property
    def page_count(self) -> int:
        return len(self._doc)

    def get_metadata_title(self) -> str:
        try:
            return str(self._doc.get_metadata_value("Title") or "").strip()
        except Exception:
            return ""

    def get_toc(self) -> list[tuple[int, str, int]]:
        """Returns 1-indexed (level, title, page_num) bookmark entries."""
        entries: list[tuple[int, str, int]] = []
        try:
            for item in self._doc.get_toc():
                title = str(item.get_title() or "").strip()
                dest = item.get_dest()
                if not title or dest is None:
                    continue
                p_idx = dest.get_index()
                if p_idx is None:
                    continue
                page_num = int(p_idx) + 1
                if 1 <= page_num <= len(self._doc):
                    entries.append((int(item.level) + 1, title, page_num))
        except Exception:
            pass
        return entries

    def get_page(self, index: int) -> PdfBackendPage:
        return PdfBackendPage(self._doc[index])

    def extract_single_page(self, phys_page: int, out_path: Path) -> None:
        """Extracts a single 1-indexed physical page into a standalone PDF for targeted OCR."""
        sub = pdfium.PdfDocument.new()
        try:
            sub.import_pages(self._doc, pages=[phys_page - 1])
            sub.save(str(out_path))
        finally:
            sub.close()

    def render_page_png(self, phys_page: int, dpi: int = 200) -> bytes:
        page = self._doc[phys_page - 1]
        try:
            bmp = page.render(scale=dpi / 72.0)
            pil_img = bmp.to_pil()
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            page.close()

    def close(self) -> None:
        self._doc.close()
