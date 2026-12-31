"""Docling v2.0 OCR backend (with optional local tesseract fallback) for scanned PDF pages."""

from __future__ import annotations

import importlib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import pymupdf as fitz  # type: ignore[import-untyped]

OcrBackend = Literal["docling", "tesseract", "auto"]
DoclingOcrEngine = Literal["auto", "rapidocr", "easyocr", "tesseract"]


@dataclass(frozen=True)
class OcrPageResult:
    page_num: int
    backend_used: str
    markdown_text: str


@dataclass(frozen=True)
class OcrBatchResult:
    pages: dict[int, OcrPageResult]
    warnings: list[str]


def _extract_single_page_pdf(doc: fitz.Document, phys_page: int, out_path: Path) -> None:
    """Extracts a single 1-indexed physical page into a standalone temporary PDF for targeted OCR."""
    sub = fitz.open()
    try:
        sub.insert_pdf(doc, from_page=phys_page - 1, to_page=phys_page - 1)
        sub.save(str(out_path))
    finally:
        sub.close()


def _build_docling_v2_converter(
    engine: DoclingOcrEngine = "auto",
    force_full_page: bool = True,
    languages: Sequence[str] = ("en",),
):
    """Builds a Docling v2.0 DocumentConverter configured via PdfFormatOption and PdfPipelineOptions."""
    base_models = importlib.import_module("docling.datamodel.base_models")
    pipeline_mod = importlib.import_module("docling.datamodel.pipeline_options")
    converter_mod = importlib.import_module("docling.document_converter")

    input_format = getattr(base_models, "InputFormat")
    pdf_pipeline_options_cls = getattr(pipeline_mod, "PdfPipelineOptions")
    document_converter_cls = getattr(converter_mod, "DocumentConverter")
    pdf_format_option_cls = getattr(converter_mod, "PdfFormatOption")

    pipeline_options = pdf_pipeline_options_cls()
    pipeline_options.do_ocr = True
    if hasattr(pipeline_options, "do_table_structure"):
        pipeline_options.do_table_structure = True

    lang_list = list(languages) or ["en"]
    ocr_opt_cls = None
    if engine == "rapidocr":
        ocr_opt_cls = getattr(pipeline_mod, "RapidOcrOptions", None)
    elif engine == "easyocr":
        ocr_opt_cls = getattr(pipeline_mod, "EasyOcrOptions", None)
    elif engine == "tesseract":
        ocr_opt_cls = getattr(pipeline_mod, "TesseractCliOcrOptions", None) or getattr(
            pipeline_mod, "TesseractOcrOptions", None
        )
    else:
        # "auto": prefer Docling v2's default RapidOcrOptions when available, else OcrAutoOptions
        ocr_opt_cls = (
            getattr(pipeline_mod, "RapidOcrOptions", None)
            or getattr(pipeline_mod, "OcrAutoOptions", None)
            or getattr(pipeline_mod, "TesseractCliOcrOptions", None)
        )

    if ocr_opt_cls is not None:
        kwargs: dict[str, object] = {}
        try:
            kwargs["force_full_page_ocr"] = bool(force_full_page)
            kwargs["lang"] = lang_list
            pipeline_options.ocr_options = ocr_opt_cls(**kwargs)
        except TypeError:
            try:
                pipeline_options.ocr_options = ocr_opt_cls(force_full_page_ocr=bool(force_full_page))
            except TypeError:
                pipeline_options.ocr_options = ocr_opt_cls()

    return document_converter_cls(
        format_options={
            input_format.PDF: pdf_format_option_cls(pipeline_options=pipeline_options)
        }
    )


def _run_docling_v2_python(
    doc: fitz.Document,
    page_numbers: Sequence[int],
    engine: DoclingOcrEngine = "auto",
    force_full_page: bool = True,
    languages: Sequence[str] = ("en",),
) -> dict[int, OcrPageResult] | None:
    """Runs Docling v2.0 Python DocumentConverter selectively on flagged scanned pages only."""
    try:
        converter = _build_docling_v2_converter(
            engine=engine,
            force_full_page=force_full_page,
            languages=languages,
        )
    except ModuleNotFoundError:
        return None
    except Exception:
        return None

    results: dict[int, OcrPageResult] = {}
    with tempfile.TemporaryDirectory(prefix="deeperrag_docling_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for pno in page_numbers:
            single_pdf = tmp_root / f"page_{pno}.pdf"
            _extract_single_page_pdf(doc, pno, single_pdf)
            conv = converter.convert(str(single_pdf))
            md = ""
            if hasattr(conv, "document") and hasattr(conv.document, "export_to_markdown"):
                md = str(conv.document.export_to_markdown() or "").strip()
            if md:
                results[pno] = OcrPageResult(
                    page_num=pno,
                    backend_used=f"docling_v2:{engine}",
                    markdown_text=md,
                )
    return results


def _run_docling_v2_cli(
    doc: fitz.Document,
    page_numbers: Sequence[int],
    force_full_page: bool = True,
    timeout_seconds: int = 120,
) -> dict[int, OcrPageResult] | None:
    """Fallback invoking an external Docling v2 CLI binary (DOCLING_BIN or PATH) if working."""
    docling_bin = os.environ.get("DOCLING_BIN") or shutil.which("docling")
    if not docling_bin:
        return None

    results: dict[int, OcrPageResult] = {}
    with tempfile.TemporaryDirectory(prefix="deeperrag_docling_cli_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for pno in page_numbers:
            single_pdf = tmp_root / f"page_{pno}.pdf"
            out_dir = tmp_root / f"out_{pno}"
            out_dir.mkdir(parents=True, exist_ok=True)
            _extract_single_page_pdf(doc, pno, single_pdf)
            cmd = [docling_bin, "--to", "md", "--ocr", "--output", str(out_dir)]
            if force_full_page:
                cmd.append("--force-ocr")
            cmd.append(str(single_pdf))
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    timeout=timeout_seconds,
                    check=False,
                )
            except Exception:
                return None
            if proc.returncode != 0:
                return None
            md_files = sorted(out_dir.glob("*.md"))
            if md_files:
                md = md_files[0].read_text(encoding="utf-8", errors="replace").strip()
                if md:
                    results[pno] = OcrPageResult(
                        page_num=pno,
                        backend_used="docling_v2_cli",
                        markdown_text=md,
                    )
    return results


def _run_tesseract_pages(
    doc: fitz.Document,
    page_numbers: Sequence[int],
) -> dict[int, OcrPageResult] | None:
    """Optional local tesseract CLI fallback on flagged scanned pages."""
    if shutil.which("tesseract") is None:
        return None
    results: dict[int, OcrPageResult] = {}
    for pno in page_numbers:
        try:
            page = doc[pno - 1]
            pix = page.get_pixmap(dpi=200)
            png_bytes = pix.tobytes("png")
            proc = subprocess.run(
                ["tesseract", "stdin", "stdout", "--psm", "6"],
                input=png_bytes,
                capture_output=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0:
                txt = proc.stdout.decode("utf-8", errors="replace").strip()
                if txt:
                    results[pno] = OcrPageResult(
                        page_num=pno,
                        backend_used="tesseract",
                        markdown_text=txt,
                    )
        except Exception:
            continue
    return results


def parse_ocr_markdown_blocks(markdown_text: str) -> list[tuple[str, str, list[str], list[list[str]]]]:
    """Splits Docling v2 or tesseract OCR output into ('heading'|'paragraph'|'table', text, headers, rows)."""
    lines = markdown_text.splitlines()
    out: list[tuple[str, str, list[str], list[list[str]]]] = []
    para_buf: list[str] = []
    i = 0
    n = len(lines)

    def flush_para() -> None:
        nonlocal para_buf
        if para_buf:
            txt = " ".join(" ".join(para_buf).split()).strip()
            if txt:
                out.append(("paragraph", txt, [], []))
            para_buf = []

    while i < n:
        ln = lines[i].strip()
        if not ln:
            flush_para()
            i += 1
            continue
        hm = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if hm:
            flush_para()
            out.append(("heading", hm.group(2).strip(), [], []))
            i += 1
            continue
        # Detect Markdown pipe table emitted by Docling v2
        if ln.startswith("|") and ln.endswith("|") and i + 1 < n:
            nxt = lines[i + 1].strip()
            if nxt.startswith("|") and "-" in nxt and set(nxt.replace("|", "").replace(":", "").replace("-", "").replace(" ", "")) == set():
                flush_para()
                headers = [c.strip() for c in ln.strip("|").split("|")]
                i += 2
                rows: list[list[str]] = []
                while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if any(cells):
                        rows.append(cells)
                    i += 1
                if headers and rows:
                    out.append(("table", "", headers, rows))
                continue
        para_buf.append(ln)
        i += 1
    flush_para()
    return out


def ocr_scanned_pdf_pages(
    doc: fitz.Document,
    page_numbers: Sequence[int],
    backend: OcrBackend = "docling",
    docling_engine: DoclingOcrEngine = "auto",
    force_full_page: bool = True,
    languages: Sequence[str] = ("en",),
) -> OcrBatchResult:
    """Runs OCR selectively on image-only PDF pages using Docling v2.0 (default) or tesseract."""
    if not page_numbers:
        return OcrBatchResult(pages={}, warnings=[])

    pages_list = sorted(set(int(p) for p in page_numbers))
    warnings: list[str] = []

    if backend in ("docling", "auto"):
        res = _run_docling_v2_python(
            doc,
            pages_list,
            engine=docling_engine,
            force_full_page=force_full_page,
            languages=languages,
        )
        if res is None:
            res = _run_docling_v2_cli(doc, pages_list, force_full_page=force_full_page)
        if res is not None:
            return OcrBatchResult(pages=res, warnings=warnings)
        if backend == "docling":
            warnings.append(
                f"Docling v2 OCR requested for image_only page(s) {pages_list}, "
                f"but 'docling>=2.0' is not installed (install with 'uv sync --extra ocr')."
            )
            return OcrBatchResult(pages={}, warnings=warnings)

    if backend in ("tesseract", "auto"):
        res = _run_tesseract_pages(doc, pages_list)
        if res is not None:
            if backend == "auto":
                warnings.append(
                    f"Docling v2 not installed; used local tesseract OCR fallback for page(s) {pages_list}."
                )
            return OcrBatchResult(pages=res, warnings=warnings)
        warnings.append(
            f"OCR requested for image_only page(s) {pages_list}, but neither Docling v2 nor tesseract is available."
        )

    return OcrBatchResult(pages={}, warnings=warnings)
