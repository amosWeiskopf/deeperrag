"""Zero-dependency pure-Python PDF 1.4 writer (MIT) for reproducible test fixtures and synthetic benchmarks."""

from __future__ import annotations

import io
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image


@dataclass(frozen=True)
class SimpleRect:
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


def _pdf_escape(text: str) -> str:
    # Standard Type1 WinAnsi encoding safe ASCII escaping
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class SimplePdfPage:
    """Minimal top-left-coordinate PDF page supporting text, wrapped boxes, rectangles, and PNG images."""

    def __init__(self, width: float = 595.0, height: float = 842.0) -> None:
        self.rect = SimpleRect(0.0, 0.0, width, height)
        self._ops: list[str] = []
        self._images: list[tuple[str, int, int, bytes]] = []

    def insert_text(
        self,
        point: tuple[float, float],
        text: str,
        *,
        fontsize: float = 10.0,
        fontname: str = "helv",
        color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        x, y = float(point[0]), float(point[1])
        pdf_y = self.rect.height - y
        font_ref = "/F2" if fontname in ("hebo", "Helvetica-Bold") else "/F1"
        r, g, b = color
        esc = _pdf_escape(str(text))
        self._ops.append(
            f"BT {r:.3f} {g:.3f} {b:.3f} rg {font_ref} {fontsize:.2f} Tf "
            f"1 0 0 1 {x:.2f} {pdf_y:.2f} Tm ({esc}) Tj ET"
        )

    def insert_textbox(
        self,
        rect: SimpleRect | tuple[float, float, float, float],
        text: str,
        *,
        fontsize: float = 10.0,
        fontname: str = "helv",
        align: int = 0,
        color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> float:
        _ = align
        r_obj = rect if isinstance(rect, SimpleRect) else SimpleRect(*rect)
        max_chars = max(12, int(r_obj.width / max(3.5, fontsize * 0.52)))
        words = str(text).split()
        lines: list[str] = []
        cur: list[str] = []
        cur_len = 0
        for w in words:
            add = len(w) + (1 if cur else 0)
            if cur and cur_len + add > max_chars:
                lines.append(" ".join(cur))
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += add
        if cur:
            lines.append(" ".join(cur))

        line_h = fontsize * 1.38
        y = r_obj.y0 + fontsize
        for ln in lines:
            if y > r_obj.y1:
                return -1.0
            self.insert_text((r_obj.x0, y), ln, fontsize=fontsize, fontname=fontname, color=color)
            y += line_h
        return max(0.0, r_obj.y1 - y)

    def draw_rect(
        self,
        rect: SimpleRect | tuple[float, float, float, float],
        *,
        color: tuple[float, float, float] | None = (0.0, 0.0, 0.0),
        fill: tuple[float, float, float] | None = None,
        width: float = 0.6,
    ) -> None:
        r_obj = rect if isinstance(rect, SimpleRect) else SimpleRect(*rect)
        pdf_y = self.rect.height - r_obj.y1
        parts = ["q"]
        if fill is not None:
            parts.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if color is not None:
            parts.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {width:.2f} w")
        parts.append(f"{r_obj.x0:.2f} {pdf_y:.2f} {r_obj.width:.2f} {r_obj.height:.2f} re")
        if fill is not None and color is not None:
            parts.append("B")
        elif fill is not None:
            parts.append("f")
        else:
            parts.append("S")
        parts.append("Q")
        self._ops.append(" ".join(parts))

    def insert_image(
        self,
        rect: SimpleRect | tuple[float, float, float, float],
        *,
        stream: bytes,
    ) -> None:
        r_obj = rect if isinstance(rect, SimpleRect) else SimpleRect(*rect)
        img = Image.open(io.BytesIO(stream)).convert("RGB")
        iw, ih = img.size
        raw_rgb = zlib.compress(img.tobytes())
        im_name = f"Im{len(self._images) + 1}"
        self._images.append((im_name, iw, ih, raw_rgb))
        pdf_y = self.rect.height - r_obj.y1
        self._ops.append(
            f"q {r_obj.width:.2f} 0 0 {r_obj.height:.2f} {r_obj.x0:.2f} {pdf_y:.2f} cm /{im_name} Do Q"
        )


class SimplePdfDoc:
    """Pure-Python PDF 1.4 builder with Type1 Helvetica fonts, outlines TOC, vector rectangles, and RGB images."""

    def __init__(self) -> None:
        self._pages: list[SimplePdfPage] = []
        self._toc: list[tuple[int, str, int]] = []

    def new_page(self, width: float = 595.0, height: float = 842.0) -> SimplePdfPage:
        p = SimplePdfPage(width=width, height=height)
        self._pages.append(p)
        return p

    def set_toc(self, toc: Sequence[Sequence[Any]]) -> None:
        self._toc = [
            (int(row[0]), str(row[1]), int(row[2]))
            for row in toc
            if len(row) >= 3
        ]

    def save(self, out_path: str | Path) -> None:
        objects: list[bytes] = []

        def _add_obj(payload: bytes) -> int:
            objects.append(payload)
            return len(objects)

        # Reserve 1=Catalog, 2=Pages, 3=Helvetica, 4=Helvetica-Bold
        _add_obj(b"")  # 1 Catalog placeholder
        _add_obj(b"")  # 2 Pages placeholder
        f1_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        f2_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

        page_ids: list[int] = []
        for pg in self._pages:
            xobj_entries: list[str] = []
            for im_name, iw, ih, zdata in pg._images:
                im_dict = (
                    f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} "
                    f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(zdata)} >>\n"
                    f"stream\n"
                ).encode("ascii") + zdata + b"\nendstream"
                im_id = _add_obj(im_dict)
                xobj_entries.append(f"/{im_name} {im_id} 0 R")

            stream_bytes = "\n".join(pg._ops).encode("latin-1", errors="replace")
            comp = zlib.compress(stream_bytes)
            content_obj = (
                f"<< /Filter /FlateDecode /Length {len(comp)} >>\nstream\n".encode("ascii")
                + comp
                + b"\nendstream"
            )
            content_id = _add_obj(content_obj)

            xobj_part = f" /XObject << {' '.join(xobj_entries)} >>" if xobj_entries else ""
            res = f"<< /Font << /F1 {f1_id} 0 R /F2 {f2_id} 0 R >>{xobj_part} >>"
            page_obj = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pg.rect.width:.2f} {pg.rect.height:.2f}] "
                f"/Resources {res} /Contents {content_id} 0 R >>"
            ).encode("ascii")
            page_ids.append(_add_obj(page_obj))

        # Optional /Outlines bookmarks for TOC
        outlines_ref = ""
        valid_toc = [t for t in self._toc if 1 <= t[2] <= len(page_ids)]
        if valid_toc:
            outlines_id = _add_obj(b"")
            item_ids = [_add_obj(b"") for _ in valid_toc]
            for idx, (_lvl, title, pno) in enumerate(valid_toc):
                p_ref = page_ids[pno - 1]
                prev_part = f" /Prev {item_ids[idx - 1]} 0 R" if idx > 0 else ""
                next_part = f" /Next {item_ids[idx + 1]} 0 R" if idx + 1 < len(item_ids) else ""
                esc_t = _pdf_escape(title)
                objects[item_ids[idx] - 1] = (
                    f"<< /Title ({esc_t}) /Parent {outlines_id} 0 R{prev_part}{next_part} "
                    f"/Dest [{p_ref} 0 R /Fit] >>"
                ).encode("latin-1", errors="replace")
            objects[outlines_id - 1] = (
                f"<< /Type /Outlines /First {item_ids[0]} 0 R /Last {item_ids[-1]} 0 R /Count {len(item_ids)} >>"
            ).encode("ascii")
            outlines_ref = f" /Outlines {outlines_id} 0 R"

        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
        objects[0] = f"<< /Type /Catalog /Pages 2 0 R{outlines_ref} >>".encode("ascii")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for idx, body in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(body)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        Path(out_path).write_bytes(bytes(out))

    def close(self) -> None:
        self._pages.clear()
