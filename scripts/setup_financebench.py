"""Downloads a reproducible 20-PDF FinanceBench SEC subset into .rag/financebench/ and builds eval JSONLs."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from deeperrag.ingest.pdf_backend import PdfBackendDoc

FINANCEBENCH_RAW_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main"

# 20 real public SEC filings (includes multi-year & multi-filing same-company distractors:
# 3M 2018/2022/2023Q2, Amcor 10K/Q4, Best Buy 10K/Q2, J&J 10K/8K, Pfizer 10K/Q2).
SELECTED_DOCS: list[str] = [
    "3M_2018_10K",
    "3M_2022_10K",
    "3M_2023Q2_10Q",
    "ADOBE_2022_10K",
    "AES_2022_10K",
    "AMCOR_2023_10K",
    "AMCOR_2023Q4_EARNINGS",
    "AMD_2022_10K",
    "AMERICANEXPRESS_2022_10K",
    "BESTBUY_2023_10K",
    "BESTBUY_2024Q2_10Q",
    "BOEING_2022_10K",
    "CVSHEALTH_2022_10K",
    "JOHNSON_JOHNSON_2022_10K",
    "JOHNSON_JOHNSON_2023_8K_dated-2023-08-30",
    "MGMRESORTS_2022Q4_EARNINGS",
    "PEPSICO_2022_10K",
    "PFIZER_2021_10K",
    "Pfizer_2023Q2_10Q",
    "VERIZON_2022_10K",
]


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "deeperrag-eval/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def _extract_expected_numbers_or_phrases(answer: str) -> list[str]:
    """Extracts primary numeric tokens or concise key phrases for deterministic grading hints."""
    nums = re.findall(r"\$?-?\d[\d,]*(?:\.\d+)?%?", answer)
    if nums:
        cleaned = []
        for n in nums[:3]:
            val = n.lstrip("$").rstrip("%").replace(",", "")
            if "." in val:
                val = val.rstrip("0").rstrip(".")
            if val and val not in cleaned:
                cleaned.append(val)
        return cleaned
    ans_low = answer.strip().lower()
    if ans_low.startswith("yes"):
        return ["yes"]
    if ans_low.startswith("no"):
        return ["no"]
    return [answer.strip()[:60]]


def _resolve_physical_page(pdf_path: Path, ev_page_num: int, ev_text: str) -> int:
    """Verifies whether FinanceBench evidence_page_num is 0-indexed or 1-indexed against real PDF text."""
    doc = PdfBackendDoc(pdf_path)
    try:
        n_pages = len(doc)
        probe_words = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{4,}", ev_text[:400])
            if w.lower() not in {"table", "contents", "company", "million", "millions", "ended", "years"}
        ][:12]
        candidates = [p for p in (ev_page_num + 1, ev_page_num) if 1 <= p <= n_pages]
        best_p = candidates[0] if candidates else min(max(1, ev_page_num + 1), n_pages)
        best_hits = -1
        for p in candidates:
            pg = doc.get_page(p - 1)
            try:
                txt = pg.get_plain_text().lower()
            finally:
                pg.close()
            hits = sum(1 for w in probe_words if w in txt)
            if hits > best_hits:
                best_hits = hits
                best_p = p
        return best_p
    finally:
        doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the 20-PDF FinanceBench SEC subset.")
    parser.add_argument(
        "--overwrite-eval",
        action="store_true",
        help="Regenerate eval/financebench_20_*.jsonl (disabled by default so curated repo files stay intact).",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    fb_dir = repo_root / ".rag" / "financebench"
    pdf_dir = fb_dir / "pdfs"
    meta_path = fb_dir / "financebench_open_source.jsonl"

    _download_file(f"{FINANCEBENCH_RAW_BASE}/data/financebench_open_source.jsonl", meta_path)

    print(f"Downloading {len(SELECTED_DOCS)} real SEC PDFs into {pdf_dir}...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(_download_file, f"{FINANCEBENCH_RAW_BASE}/pdfs/{name}.pdf", pdf_dir / f"{name}.pdf"): name
            for name in SELECTED_DOCS
        }
        total_pages = 0
        total_mb = 0.0
        for fut in concurrent.futures.as_completed(futs):
            name = futs[fut]
            path = fut.result()
            doc = PdfBackendDoc(path)
            pages = len(doc)
            doc.close()
            mb = path.stat().st_size / (1024 * 1024)
            total_pages += pages
            total_mb += mb
            print(f"  OK  {name:42s}  {pages:4d} pages  {mb:5.2f} MB")

    print(f"Downloaded {len(SELECTED_DOCS)} PDFs: {total_pages} total pages ({total_mb:.1f} MB)")

    # Convert matching FinanceBench questions into deeperrag eval format
    selected_set = set(SELECTED_DOCS)
    all_rows = [json.loads(ln) for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    matched = [r for r in all_rows if r["doc_name"] in selected_set]

    converted: list[dict[str, Any]] = []
    for row in matched:
        pdf_path = pdf_dir / f"{row['doc_name']}.pdf"
        req_ev: list[dict[str, str]] = []
        ev_pages: list[int] = []
        for ev in row.get("evidence") or []:
            raw_p = int(ev.get("evidence_page_num", 0))
            ev_txt = str(ev.get("evidence_text") or ev.get("evidence_text_full_page") or "")
            phys_p = _resolve_physical_page(pdf_path, raw_p, ev_txt)
            if phys_p not in ev_pages:
                ev_pages.append(phys_p)
                req_ev.append(
                    {
                        "doc_contains": row["doc_name"],
                        "page": phys_p,
                    }
                )
        converted.append(
            {
                "id": row["financebench_id"],
                "family": row["company"],
                "doc_name": row["doc_name"],
                "category": row["question_type"],
                "question_reasoning": row.get("question_reasoning", ""),
                "question": row["question"],
                "gold_answer": row["answer"],
                "justification": row.get("justification", ""),
                "expected_facts": _extract_expected_numbers_or_phrases(row["answer"]),
                "evidence_pages": ev_pages,
                "required_evidence": req_ev,
                "expect_abstain": False,
            }
        )

    out_all = repo_root / "eval" / "financebench_20_all.jsonl"
    out_live = repo_root / "eval" / "financebench_20_live30.jsonl"
    patches_path = repo_root / "eval" / "financebench_grading_patches.json"
    patches: dict[str, Any] = {}
    if patches_path.exists():
        patches = json.loads(patches_path.read_text(encoding="utf-8"))
    overrides: dict[str, Any] = patches.get("expected_facts_overrides") or {}
    for item in converted:
        if item["id"] in overrides:
            item["expected_facts"] = overrides[item["id"]]

    if not args.overwrite_eval and out_all.exists() and out_live.exists():
        print(f"Preserving existing {out_all.name} and {out_live.name} (pass --overwrite-eval to regenerate).")
        return

    with out_all.open("w", encoding="utf-8") as fh:
        for item in converted:
            fh.write(json.dumps(item) + "\n")

    # Build stratified 25-question live subset (or preserve exact patch order when present)
    by_id = {item["id"]: item for item in converted}
    live_ids: list[str] = list(patches.get("live_ids") or [])
    if live_ids and all(lid in by_id for lid in live_ids):
        live_30 = [by_id[lid] for lid in live_ids]
    else:
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for item in converted:
            by_cat.setdefault(item["category"], []).append(item)
        live_30 = []
        for cat in ("metrics-generated", "domain-relevant", "novel-generated"):
            bucket = sorted(by_cat.get(cat, []), key=lambda x: (x["doc_name"], x["id"]))
            seen_docs: set[str] = set()
            picked: list[dict[str, Any]] = []
            for it in bucket:
                if it["doc_name"] not in seen_docs and len(picked) < 10:
                    seen_docs.add(it["doc_name"])
                    picked.append(it)
            for it in bucket:
                if it not in picked and len(picked) < 10:
                    picked.append(it)
            live_30.extend(picked)

    with out_live.open("w", encoding="utf-8") as fh:
        for item in live_30:
            fh.write(json.dumps(item) + "\n")

    print(
        f"Wrote {len(converted)} questions to {out_all.name} and {len(live_30)} stratified questions to {out_live.name}"
    )


if __name__ == "__main__":
    main()
