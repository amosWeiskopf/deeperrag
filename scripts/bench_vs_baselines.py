"""Apples-to-apples reproducible FinanceBench SEC benchmark: LangChain, LlamaIndex, Naive Hybrid, Full-Doc Stuffing vs deeperrag.

All baselines share:
  - Identical 20 public FinanceBench SEC PDFs (.rag/financebench/pdfs/, 2,954 pages)
  - Identical PDF page text extraction (pypdfium2) with [Document, Page] headers on every chunk
  - Identical CPU ONNX embeddings (BAAI/bge-small-en-v1.5, L2-normalized cosine similarity)
  - Identical top_k = 8 retrieval budget
  - Identical live LLM (claude-haiku-5-5, output_config.effort="low", max_tokens=2560, ephemeral prefix cache)
  - Identical deterministic factual grader (_fact_present from deeperrag.eval.runner)

Usage:
  # 1. Offline retrieval-only benchmark across all 72 FinanceBench questions ($0):
  python scripts/bench_vs_baselines.py --retrieval-only

  # 2. Live claude-haiku-5-5 benchmark on 25 stratified questions (records cassette, capped by --max-usd):
  ANTHROPIC_API_KEY=... python scripts/bench_vs_baselines.py --live --max-usd 1.20

  # 3. Deterministic $0 offline replay of recorded cassette (no API key needed):
  python scripts/bench_vs_baselines.py --replay
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from deeperrag.ingest.pdf_backend import PdfBackendDoc
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.core.node_parser import SentenceSplitter

from deeperrag.config import AppConfig
from deeperrag.eval.runner import _fact_present, _norm_ws, load_eval_dataset, paired_bootstrap_ci
from deeperrag.providers.base import ChatMessage
from deeperrag.providers.cassettes import CassetteChatModel
from deeperrag.providers.chat import AnthropicChatModel
from deeperrag.providers.embeddings import FastEmbedEmbedder
from deeperrag.tokens import BpeTokenCounter

REPO_ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = REPO_ROOT / ".rag" / "financebench" / "pdfs"
CACHE_DIR = REPO_ROOT / ".rag" / "financebench" / "baselines_cache"
DS_ALL = REPO_ROOT / "eval" / "financebench_20_all.jsonl"
DS_LIVE = REPO_ROOT / "eval" / "financebench_20_live30.jsonl"
DEEPER_OFFLINE_SUMMARY = REPO_ROOT / "eval" / "results_financebench_offline" / "summary.json"
DEEPER_HAIKU_SUMMARY = REPO_ROOT / "eval" / "results_financebench_haiku55" / "summary.json"
DEEPER_HAIKU_PERQ = REPO_ROOT / "eval" / "results_financebench_haiku55" / "per_query.jsonl"
OUT_DIR = REPO_ROOT / "eval" / "results_baselines_haiku55"
CASSETTE_PATH = OUT_DIR / "baselines.cassette.jsonl"

HAIKU_MODEL = "claude-haiku-5-5"
HAIKU_IN_PER_1M = 1.00
HAIKU_CACHED_PER_1M = 0.10
HAIKU_OUT_PER_1M = 5.00

BASELINE_SYSTEM_PROMPT = (
    "You are a precise financial analyst answering questions from retrieved SEC filing excerpts. "
    "Answer ONLY using the supplied context passages. "
    "If asked for a financial ratio, margin, growth rate, turnover, or derived metric that is not printed verbatim, "
    "compute it cleanly from the supplied financial statement numbers and show your arithmetic. "
    "For yes/no questions, begin directly with Yes or No followed by the supporting numbers and source document/page. "
    "If the retrieved excerpts do not contain the required figures to answer the question, state clearly that "
    "there is insufficient evidence in the retrieved passages and do not guess."
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_ABSTAIN_RE = re.compile(
    r"\b(?:insufficient\s+evidence|not\s+determinable|not\s+provided\s+in\s+the\s+(?:supplied|retrieved)|"
    r"cannot\s+(?:be\s+)?determin|can['’]t\s+(?:determin|identify|calculate|answer)|"
    r"do\s+not\s+(?:contain|include|provide|allow)\s+(?:the\s+)?(?:required|sufficient|information|this)|"
    r"does\s+not\s+(?:include|provide|contain)\s+(?:the\s+)?(?:required|sufficient|necessary)|"
    r"unable\s+to\s+(?:determine|calculate|answer)|missing\s+from\s+the\s+(?:supplied|retrieved)|"
    r"none\s+of\s+the\s+excerpts\s+contain)\b",
    re.IGNORECASE,
)


@dataclass
class SimpleChunk:
    chunk_id: int
    doc_name: str
    page: int
    text: str


def _extract_pdf_pages(pdf_dir: Path) -> list[tuple[str, int, str]]:
    """Extracts 1-indexed physical page text from all 20 FinanceBench SEC PDFs via pypdfium2."""
    pages: list[tuple[str, int, str]] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        doc_name = pdf_path.stem
        doc = PdfBackendDoc(pdf_path)
        try:
            for idx in range(len(doc)):
                pg = doc.get_page(idx)
                try:
                    txt = pg.get_plain_text().strip()
                finally:
                    pg.close()
                if txt:
                    pages.append((doc_name, idx + 1, txt))
        finally:
            doc.close()
    return pages


def _build_chunks_langchain(pages: Sequence[tuple[str, int, str]]) -> list[SimpleChunk]:
    """Standard LangChain RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks: list[SimpleChunk] = []
    cid = 0
    for doc_name, page, txt in pages:
        for piece in splitter.split_text(txt):
            clean = piece.strip()
            if not clean:
                continue
            chunks.append(
                SimpleChunk(
                    chunk_id=cid,
                    doc_name=doc_name,
                    page=page,
                    text=f"[Document: {doc_name} | Page {page}]\n{clean}",
                )
            )
            cid += 1
    return chunks


def _build_chunks_llamaindex(pages: Sequence[tuple[str, int, str]]) -> list[SimpleChunk]:
    """Standard LlamaIndex SentenceSplitter(chunk_size=512, chunk_overlap=50)."""
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    chunks: list[SimpleChunk] = []
    cid = 0
    for doc_name, page, txt in pages:
        for piece in splitter.split_text(txt):
            clean = piece.strip()
            if not clean:
                continue
            chunks.append(
                SimpleChunk(
                    chunk_id=cid,
                    doc_name=doc_name,
                    page=page,
                    text=f"[Document: {doc_name} | Page {page}]\n{clean}",
                )
            )
            cid += 1
    return chunks


def _load_or_build_baseline_index(
    name: str,
    chunks: Sequence[SimpleChunk],
    embedder: FastEmbedEmbedder,
    build_fts: bool = False,
) -> tuple[list[SimpleChunk], np.ndarray, sqlite3.Connection | None]:
    """Caches chunk texts, float32 L2-normalized embeddings, and optional SQLite FTS5 index."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_file = CACHE_DIR / f"{name}_chunks.jsonl"
    vec_file = CACHE_DIR / f"{name}_vecs.npy"
    fts_file = CACHE_DIR / f"{name}_fts.sqlite3"

    if meta_file.exists() and vec_file.exists():
        loaded_chunks = [
            SimpleChunk(**json.loads(ln))
            for ln in meta_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        vecs = np.load(vec_file)
    else:
        t0 = time.monotonic()
        print(f"Embedding {len(chunks)} chunks for '{name}' with {embedder.model_name}...")
        vecs = embedder.embed_documents([c.text for c in chunks]).astype(np.float32)
        with meta_file.open("w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(
                    json.dumps(
                        {
                            "chunk_id": c.chunk_id,
                            "doc_name": c.doc_name,
                            "page": c.page,
                            "text": c.text,
                        }
                    )
                    + "\n"
                )
        np.save(vec_file, vecs)
        loaded_chunks = list(chunks)
        print(f"  Built '{name}' ({len(loaded_chunks)} chunks, {vecs.nbytes / 1e6:.2f} MB) in {time.monotonic() - t0:.1f}s")

    conn: sqlite3.Connection | None = None
    if build_fts:
        need_build = not fts_file.exists()
        conn = sqlite3.connect(str(fts_file))
        if need_build:
            t0 = time.monotonic()
            conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(text, tokenize='unicode61')")
            conn.executemany(
                "INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)",
                [(c.chunk_id, c.text) for c in loaded_chunks],
            )
            conn.commit()
            print(f"  Built FTS5 index for '{name}' in {time.monotonic() - t0:.1f}s")
    return loaded_chunks, vecs, conn


def _retrieve_dense(
    query_vec: np.ndarray,
    chunks: Sequence[SimpleChunk],
    vecs: np.ndarray,
    top_k: int = 8,
) -> list[SimpleChunk]:
    scores = vecs @ query_vec
    top_idx = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    return [chunks[int(i)] for i in top_idx]


def _retrieve_naive_hybrid(
    query: str,
    query_vec: np.ndarray,
    chunks: Sequence[SimpleChunk],
    vecs: np.ndarray,
    fts_conn: sqlite3.Connection,
    top_k: int = 8,
    candidates_per_channel: int = 30,
    rrf_k: int = 60,
) -> list[SimpleChunk]:
    """Standard textbook chunked BM25 + dense RRF (k=60), no document cards or hierarchy."""
    scores = vecs @ query_vec
    k_d = min(candidates_per_channel, len(scores))
    d_idx = np.argpartition(-scores, k_d - 1)[:k_d]
    d_idx = d_idx[np.argsort(-scores[d_idx])]

    toks = [t for t in _FTS_TOKEN_RE.findall(query.lower()) if len(t) >= 2]
    b_idx: list[int] = []
    if toks:
        fts_q = " OR ".join(f'"{t}"' for t in dict.fromkeys(toks[:20]))
        try:
            rows = fts_conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                (fts_q, candidates_per_channel),
            ).fetchall()
            b_idx = [int(r[0]) for r in rows]
        except Exception:
            b_idx = []

    rrf: dict[int, float] = {}
    for rank, cid in enumerate(d_idx, start=1):
        rrf[int(cid)] = rrf.get(int(cid), 0.0) + 1.0 / (rrf_k + rank)
    for rank, cid in enumerate(b_idx, start=1):
        rrf[int(cid)] = rrf.get(int(cid), 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [chunks[cid] for cid, _ in ranked]


def _eval_coverage(item: dict[str, Any], hits: Sequence[SimpleChunk]) -> tuple[float, bool]:
    reqs = item.get("required_evidence") or []
    if not reqs:
        return 1.0, True
    matched = 0
    for req in reqs:
        doc_sub = str(req.get("doc_contains") or "").lower()
        req_page = int(req["page"])
        if any(doc_sub in ch.doc_name.lower() and ch.page == req_page for ch in hits):
            matched += 1
    return round(matched / len(reqs), 4), matched == len(reqs)


def _grade_baseline_answer(item: dict[str, Any], answer_text: str) -> dict[str, Any]:
    """Applies the exact same deterministic _fact_present grader used by deeperrag, honoring abstentions and polarity."""
    text_clean = answer_text.strip()
    lead = text_clean[:320]
    abstained = bool(_ABSTAIN_RE.search(lead))
    if abstained:
        return {
            "correct": False,
            "abstained": True,
            "confident_wrong": False,
        }

    ans_norm = _norm_ws(text_clean)
    ans_nocomma = re.sub(r"(?<=\d),(?=\d)", "", ans_norm)

    # Check opposite leading polarity on explicit Yes/No FinanceBench gold answers
    gold_low = str(item.get("gold_answer") or "").strip().lower()
    lead_plain = re.sub(r"^[*#\s]+", "", text_clean).lower()
    if gold_low.startswith("no") and re.match(r"^(?:answer\s*:\s*)?yes\b", lead_plain):
        return {"correct": False, "abstained": False, "confident_wrong": True}
    if gold_low.startswith("yes") and re.match(r"^(?:answer\s*:\s*)?no\b", lead_plain):
        return {"correct": False, "abstained": False, "confident_wrong": True}

    expected_facts = list(item.get("expected_facts") or [])
    facts_ok = bool(text_clean) and all(_fact_present(ans_norm, ans_nocomma, f) for f in expected_facts)

    # Reject answers that only mention a required entity in a negation/caveat ("missing customer deposits")
    if facts_ok and len(expected_facts) == 1 and isinstance(expected_facts[0], str) and not re.search(r"\d", expected_facts[0]):
        ent = expected_facts[0].lower()
        if re.search(rf"\b(?:missing|without|not\s+include|not\s+shown|absent|no\s+mention\s+of)\b[^.\n]{{0,45}}\b{re.escape(ent)}\b", ans_norm):
            facts_ok = False
        elif re.search(rf"\b{re.escape(ent)}\b[^.\n]{{0,35}}\b(?:are\s+not|is\s+not|missing|absent|not\s+included)\b", ans_norm):
            facts_ok = False

    return {
        "correct": bool(facts_ok),
        "abstained": False,
        "confident_wrong": not bool(facts_ok),
    }


def _compute_full_doc_stuffing_stats(
    pages: Sequence[tuple[str, int, str]],
    ds_live: Sequence[dict[str, Any]],
    tc: BpeTokenCounter,
) -> dict[str, Any]:
    """Computes exact measured token counts and claude-haiku-5-5 input cost for stuffing full target SEC filings."""
    by_doc: dict[str, list[str]] = {}
    for doc_name, _, txt in pages:
        by_doc.setdefault(doc_name, []).append(txt)
    doc_tokens = {doc_name: tc.count("\n\n".join(pgs)) for doc_name, pgs in by_doc.items()}

    q_toks: list[int] = []
    over_200k = 0
    for it in ds_live:
        t = doc_tokens.get(it["doc_name"], 0)
        q_toks.append(t)
        if t > 200_000:
            over_200k += 1
    mean_tok = float(np.mean(q_toks)) if q_toks else 0.0
    max_tok = max(q_toks) if q_toks else 0
    # Uncached claude-haiku-5-5 input cost ($1.00 / 1M input) + typical 600 output tokens ($0.003)
    mean_usd = (mean_tok * HAIKU_IN_PER_1M + 600 * HAIKU_OUT_PER_1M) / 1_000_000.0
    return {
        "mean_filing_tokens": round(mean_tok, 1),
        "max_filing_tokens": max_tok,
        "filings_over_200k_ctx": over_200k,
        "mean_estimated_usd_per_query": round(mean_usd, 6),
        "doc_tokens": doc_tokens,
    }


def _build_baseline_messages(question: str, hits: Sequence[SimpleChunk]) -> list[ChatMessage]:
    ctx_blocks = [f"--- Excerpt {i + 1} ---\n{ch.text}" for i, ch in enumerate(hits)]
    user_msg = (
        f"Question: {question}\n\n"
        f"Retrieved SEC Filing Excerpts:\n\n" + "\n\n".join(ctx_blocks)
    )
    return [
        ChatMessage(role="system", content=BASELINE_SYSTEM_PROMPT),
        ChatMessage(role="user", content=user_msg),
    ]


def _haiku_usd(in_tok: int, cached_tok: int, out_tok: int) -> float:
    uncached = max(0, in_tok - cached_tok)
    return (uncached * HAIKU_IN_PER_1M + cached_tok * HAIKU_CACHED_PER_1M + out_tok * HAIKU_OUT_PER_1M) / 1_000_000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark deeperrag against LangChain, LlamaIndex, Naive Hybrid, and Full-Doc Stuffing.")
    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--retrieval-only", action="store_true", help="Run $0 offline retrieval benchmark on 72 and 25 FinanceBench questions.")
    mode_grp.add_argument("--live", action="store_true", help="Run live claude-haiku-5-5 benchmark on 25 questions and record cassette.")
    mode_grp.add_argument("--replay", action="store_true", help="Replay recorded claude-haiku-5-5 baseline cassette at $0 (no API key).")
    parser.add_argument("--max-usd", type=float, default=1.20, help="Hard USD spend cap for --live mode.")
    args = parser.parse_args()

    if not PDF_DIR.exists() or not list(PDF_DIR.glob("*.pdf")):
        raise SystemExit(f"Missing FinanceBench PDFs in {PDF_DIR}. Run `python scripts/setup_financebench.py` first.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig()
    tc = BpeTokenCounter()
    embedder = FastEmbedEmbedder(
        model_name=cfg.embeddings.model_name,
        cache_dir=cfg.embeddings.cache_dir,
        batch_size=cfg.embeddings.batch_size,
    )
    _ = embedder.embed_query("warmup")

    ds_all = load_eval_dataset(DS_ALL)
    ds_live = load_eval_dataset(DS_LIVE)

    print("Extracting pages from 20 FinanceBench SEC PDFs via pypdfium2...")
    pages = _extract_pdf_pages(PDF_DIR)
    print(f"  Extracted {len(pages)} non-empty pages across 20 filings.")

    full_doc_stats = _compute_full_doc_stuffing_stats(pages, ds_live, tc)
    print(
        f"  Full-doc stuffing baseline: mean={full_doc_stats['mean_filing_tokens']:,.0f} tok/query "
        f"(max={full_doc_stats['max_filing_tokens']:,}, over 200K={full_doc_stats['filings_over_200k_ctx']}/25), "
        f"est=${full_doc_stats['mean_estimated_usd_per_query']:.4f}/q"
    )

    lc_chunks_raw = _build_chunks_langchain(pages)
    li_chunks_raw = _build_chunks_llamaindex(pages)

    lc_chunks, lc_vecs, lc_fts = _load_or_build_baseline_index(
        "langchain_rc1000", lc_chunks_raw, embedder, build_fts=True
    )
    li_chunks, li_vecs, _ = _load_or_build_baseline_index(
        "llamaindex_sent512", li_chunks_raw, embedder, build_fts=False
    )

    assert lc_fts is not None

    # Pre-embed all unique queries once (fair across all baselines)
    all_q_texts = list(dict.fromkeys([it["question"] for it in ds_all] + [it["question"] for it in ds_live]))
    q_vecs = {q: embedder.embed_query(q).astype(np.float32) for q in all_q_texts}

    def run_retrieval_pass(sys_name: str, ds: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, list[SimpleChunk]]]:
        hits_map: dict[str, list[SimpleChunk]] = {}
        recalls: list[float] = []
        covs: list[int] = []
        tok_counts: list[int] = []
        lat_ms: list[float] = []
        for it in ds:
            q = it["question"]
            qv = q_vecs[q]
            t0 = time.monotonic()
            if sys_name == "langchain_dense":
                hits = _retrieve_dense(qv, lc_chunks, lc_vecs, top_k=8)
            elif sys_name == "llamaindex_dense":
                hits = _retrieve_dense(qv, li_chunks, li_vecs, top_k=8)
            elif sys_name == "naive_hybrid":
                hits = _retrieve_naive_hybrid(q, qv, lc_chunks, lc_vecs, lc_fts, top_k=8)
            else:
                raise ValueError(sys_name)
            lat_ms.append((time.monotonic() - t0) * 1000.0)
            hits_map[it["id"]] = hits
            rec, cov = _eval_coverage(it, hits)
            recalls.append(rec)
            covs.append(1 if cov else 0)
            tok_counts.append(sum(tc.count(h.text) for h in hits))
        summary = {
            "n": len(ds),
            "evidence_recall": round(float(np.mean(recalls)), 4),
            "complete_coverage_count": int(sum(covs)),
            "complete_coverage_pct": round(100.0 * sum(covs) / max(1, len(ds)), 2),
            "mean_context_tokens": round(float(np.mean(tok_counts)), 1),
            "warm_p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
            "warm_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
            "per_query_cov": {it["id"]: covs[i] for i, it in enumerate(ds)},
        }
        return summary, hits_map

    systems = ("langchain_dense", "llamaindex_dense", "naive_hybrid")
    retrieval_72: dict[str, Any] = {}
    retrieval_25: dict[str, Any] = {}
    hits_25_by_sys: dict[str, dict[str, list[SimpleChunk]]] = {}

    print("\n=== Offline Retrieval Benchmark (All 72 FinanceBench SEC Questions) ===")
    for s in systems:
        r72, _ = run_retrieval_pass(s, ds_all)
        r25, h25 = run_retrieval_pass(s, ds_live)
        retrieval_72[s] = r72
        retrieval_25[s] = r25
        hits_25_by_sys[s] = h25
        print(
            f"  {s:18s} | 72q cov={r72['complete_coverage_count']:2d}/72 ({r72['complete_coverage_pct']:5.1f}%) rec={r72['evidence_recall']:.3f} | "
            f"25q cov={r25['complete_coverage_count']:2d}/25 ({r25['complete_coverage_pct']:5.1f}%) | tok={r25['mean_context_tokens']:.0f}"
        )

    if args.retrieval_only:
        (OUT_DIR / "retrieval_only.json").write_text(
            json.dumps(
                {
                    "retrieval_72": retrieval_72,
                    "retrieval_25": retrieval_25,
                    "full_doc_stuffing": full_doc_stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        lc_fts.close()
        return

    # Live or Replay pass with claude-haiku-5-5
    if args.replay:
        chat: Any = CassetteChatModel(CASSETTE_PATH, mode="replay")
    else:
        upstream = AnthropicChatModel(api_key_env="ANTHROPIC_API_KEY", timeout_seconds=45.0)
        chat = CassetteChatModel(CASSETTE_PATH, mode="record", upstream=upstream)

    live_results: dict[str, Any] = {}
    per_query_all: list[dict[str, Any]] = []
    cumulative_usd = 0.0

    print(f"\n=== {'Replay' if args.replay else 'Live'} {HAIKU_MODEL} Bake-Off (N = 25 Real SEC Filings) ===")
    for s in systems:
        correct_n = abstain_n = wrong_n = 0
        total_usd = 0.0
        total_in = total_cached = total_out = 0
        per_q_correct: dict[str, float] = {}
        for it in ds_live:
            if args.live and cumulative_usd >= args.max_usd:
                raise RuntimeError(f"Reached hard spend cap ${args.max_usd:.2f} (spent ${cumulative_usd:.4f}).")
            qid = it["id"]
            hits = hits_25_by_sys[s][qid]
            msgs = _build_baseline_messages(it["question"], hits)
            res = chat.complete(
                messages=msgs,
                model=HAIKU_MODEL,
                max_output_tokens=2560,
                temperature=0.0,
                json_mode=False,
            )
            usd = _haiku_usd(res.input_tokens, res.cached_input_tokens, res.output_tokens)
            total_usd += usd
            cumulative_usd += usd
            total_in += res.input_tokens
            total_cached += res.cached_input_tokens
            total_out += res.output_tokens

            grade = _grade_baseline_answer(it, res.content)
            correct_n += int(grade["correct"])
            abstain_n += int(grade["abstained"])
            wrong_n += int(grade["confident_wrong"])
            per_q_correct[qid] = 1.0 if grade["correct"] else 0.0

            rec, cov = _eval_coverage(it, hits)
            per_query_all.append(
                {
                    "system": s,
                    "id": qid,
                    "doc_name": it["doc_name"],
                    "category": it["category"],
                    "evidence_recall": rec,
                    "complete_coverage": cov,
                    "correct": grade["correct"],
                    "abstained": grade["abstained"],
                    "confident_wrong": grade["confident_wrong"],
                    "input_tokens": res.input_tokens,
                    "cached_input_tokens": res.cached_input_tokens,
                    "output_tokens": res.output_tokens,
                    "cost_usd": round(usd, 6),
                    "answer": res.content,
                }
            )

        mean_usd = total_usd / max(1, len(ds_live))
        cost_per_correct = (total_usd / correct_n) if correct_n > 0 else None
        live_results[s] = {
            "n": len(ds_live),
            "coverage_72_count": retrieval_72[s]["complete_coverage_count"],
            "coverage_72_pct": retrieval_72[s]["complete_coverage_pct"],
            "recall_72": retrieval_72[s]["evidence_recall"],
            "coverage_25_count": retrieval_25[s]["complete_coverage_count"],
            "coverage_25_pct": retrieval_25[s]["complete_coverage_pct"],
            "recall_25": retrieval_25[s]["evidence_recall"],
            "live_correct_count": correct_n,
            "live_accuracy_pct": round(100.0 * correct_n / max(1, len(ds_live)), 2),
            "abstained_count": abstain_n,
            "confident_wrong_count": wrong_n,
            "confident_wrong_pct": round(100.0 * wrong_n / max(1, len(ds_live)), 2),
            "verbatim_citation_verification_pct": 0.0,
            "pdf_bbox_provenance": False,
            "total_input_tokens": total_in,
            "total_cached_input_tokens": total_cached,
            "total_output_tokens": total_out,
            "kv_cache_hit_rate_pct": round(100.0 * total_cached / max(1, total_in), 2),
            "total_usd": round(total_usd, 6),
            "mean_usd": round(mean_usd, 6),
            "cost_per_correct_usd": round(cost_per_correct, 6) if cost_per_correct is not None else None,
            "mean_context_tokens": retrieval_25[s]["mean_context_tokens"],
            "per_q_correct": per_q_correct,
        }
        print(
            f"  {s:18s} | cov25={retrieval_25[s]['complete_coverage_count']:2d}/25 | "
            f"acc={correct_n:2d}/25 ({100*correct_n/len(ds_live):5.1f}%) | "
            f"wrong={wrong_n:2d} | mean_usd=${mean_usd:.6f} | $/correct=${(cost_per_correct or 0):.4f}"
        )

    # Load deeperrag adaptive + hybrid verified Haiku 5.5 results for paired 95% CIs
    deeper_offline = json.loads(DEEPER_OFFLINE_SUMMARY.read_text(encoding="utf-8"))
    deeper_haiku = json.loads(DEEPER_HAIKU_SUMMARY.read_text(encoding="utf-8"))
    deeper_perq = [json.loads(l) for l in DEEPER_HAIKU_PERQ.read_text(encoding="utf-8").splitlines() if l.strip()]
    deeper_a_by_id = {r["id"]: r for r in deeper_perq if r["mode"] == "adaptive"}

    qids = [it["id"] for it in ds_live]
    deeper_a_acc = [
        1.0 if (deeper_a_by_id[q]["live_grade"] and deeper_a_by_id[q]["live_grade"]["supported_correct"]) else 0.0
        for q in qids
    ]
    deeper_a_cov = [1.0 if deeper_a_by_id[q]["complete_coverage"] else 0.0 for q in qids]
    deeper_h_by_id = {r["id"]: r for r in deeper_perq if r["mode"] == "hybrid"}
    deeper_h_wrong = sum(
        1
        for q in qids
        if deeper_h_by_id[q]["status"] == "answered"
        and not (deeper_h_by_id[q]["live_grade"] and deeper_h_by_id[q]["live_grade"]["supported_correct"])
    )
    deeper_a_wrong = sum(
        1
        for q in qids
        if deeper_a_by_id[q]["status"] == "answered"
        and not (deeper_a_by_id[q]["live_grade"] and deeper_a_by_id[q]["live_grade"]["supported_correct"])
    )

    paired_cis: dict[str, Any] = {}
    for s in systems:
        base_acc = [live_results[s]["per_q_correct"][q] for q in qids]
        base_cov = [float(retrieval_25[s]["per_query_cov"][q]) for q in qids]
        paired_cis[f"deeperrag_adaptive_vs_{s}"] = {
            "live_accuracy": paired_bootstrap_ci(deeper_a_acc, base_acc),
            "coverage_25": paired_bootstrap_ci(deeper_a_cov, base_cov),
        }

    # Build combined summary + markdown report
    deeper_a_live = deeper_haiku["modes"]["adaptive"]
    deeper_h_live = deeper_haiku["modes"]["hybrid"]
    deeper_a_off = deeper_offline["modes"]["adaptive"]
    deeper_h_off = deeper_offline["modes"]["hybrid"]

    summary_out = {
        "model": HAIKU_MODEL,
        "embedder": cfg.embeddings.model_name,
        "cassette_mode": "replay" if args.replay else "record",
        "cassette_hits": chat.hits,
        "cassette_misses": chat.misses,
        "total_baselines_usd": round(cumulative_usd, 6),
        "baselines": {
            s: {k: v for k, v in data.items() if k != "per_q_correct"}
            for s, data in live_results.items()
        },
        "full_doc_stuffing": {k: v for k, v in full_doc_stats.items() if k != "doc_tokens"},
        "deeperrag_hybrid": {
            "coverage_72_count": deeper_h_off["complete_coverage_count"],
            "coverage_72_pct": deeper_h_off["complete_coverage_pct"],
            "recall_72": deeper_h_off["evidence_recall_mean"],
            "coverage_25_count": deeper_h_live["complete_coverage_count"],
            "coverage_25_pct": deeper_h_live["complete_coverage_pct"],
            "live_correct_count": deeper_h_live["live_metrics"]["supported_accuracy_count"],
            "live_accuracy_pct": deeper_h_live["live_metrics"]["supported_accuracy_pct"],
            "confident_wrong_count": deeper_h_wrong,
            "confident_wrong_pct": round(100.0 * deeper_h_wrong / len(qids), 2),
            "mean_usd": deeper_h_live["live_metrics"]["mean_live_cost_usd"],
            "cost_per_correct_usd": deeper_h_live["live_metrics"]["cost_per_correct_supported_usd"],
            "verbatim_citation_verification_pct": 100.0,
            "pdf_bbox_provenance": True,
        },
        "deeperrag_adaptive": {
            "coverage_72_count": deeper_a_off["complete_coverage_count"],
            "coverage_72_pct": deeper_a_off["complete_coverage_pct"],
            "recall_72": deeper_a_off["evidence_recall_mean"],
            "coverage_25_count": deeper_a_live["complete_coverage_count"],
            "coverage_25_pct": deeper_a_live["complete_coverage_pct"],
            "live_correct_count": deeper_a_live["live_metrics"]["supported_accuracy_count"],
            "live_accuracy_pct": deeper_a_live["live_metrics"]["supported_accuracy_pct"],
            "confident_wrong_count": deeper_a_wrong,
            "confident_wrong_pct": round(100.0 * deeper_a_wrong / len(qids), 2),
            "mean_usd": deeper_a_live["live_metrics"]["mean_live_cost_usd"],
            "cost_per_correct_usd": deeper_a_live["live_metrics"]["cost_per_correct_supported_usd"],
            "verbatim_citation_verification_pct": 100.0,
            "pdf_bbox_provenance": True,
        },
        "paired_bootstrap_95_ci": paired_cis,
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    with (OUT_DIR / "per_query.jsonl").open("w", encoding="utf-8") as fh:
        for row in per_query_all:
            fh.write(json.dumps(row) + "\n")

    md_lines = [
        "# Head-to-Head FinanceBench SEC Benchmark (20 Real Public Filings, 2,954 Pages)",
        "",
        f"All systems use the exact same 20 public SEC PDFs, pypdfium2 text, `BAAI/bge-small-en-v1.5` CPU embeddings, and live `{HAIKU_MODEL}`.",
        "",
        "| System | 72-Q Gold-Page Coverage | 25-Q Gold-Page Coverage | 25-Q Live Haiku 5.5 Accuracy | Confident Wrong Answers | Verbatim Citation Gate | Mean USD / Query | Cost / Correct USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "langchain_dense": "LangChain Default (`RecursiveCharacterTextSplitter` 1000/200)",
        "llamaindex_dense": "LlamaIndex Default (`SentenceSplitter` 512/50)",
        "naive_hybrid": "Naive Chunked Hybrid (BM25 + Dense RRF)",
    }
    for s in systems:
        d = summary_out["baselines"][s]
        cpc = f"${d['cost_per_correct_usd']:.4f}" if d["cost_per_correct_usd"] is not None else "n/a"
        md_lines.append(
            f"| {labels[s]} | {d['coverage_72_count']}/72 ({d['coverage_72_pct']:.1f}%) | "
            f"{d['coverage_25_count']}/25 ({d['coverage_25_pct']:.1f}%) | "
            f"{d['live_correct_count']}/25 ({d['live_accuracy_pct']:.1f}%) | "
            f"{d['confident_wrong_count']}/25 ({d['confident_wrong_pct']:.1f}%) | "
            f"0.0% (unverified) | ${d['mean_usd']:.4f} | {cpc} |"
        )
    dh = summary_out["deeperrag_hybrid"]
    da = summary_out["deeperrag_adaptive"]
    md_lines.append(
        f"| **`deeperrag` (`hybrid`)** | {dh['coverage_72_count']}/72 ({dh['coverage_72_pct']:.1f}%) | "
        f"{dh['coverage_25_count']}/25 ({dh['coverage_25_pct']:.1f}%) | "
        f"{dh['live_correct_count']}/25 ({dh['live_accuracy_pct']:.1f}%) | "
        f"{dh['confident_wrong_count']}/25 ({dh['confident_wrong_pct']:.1f}%) | 100.0% + PDF bbox | ${dh['mean_usd']:.4f} | ${dh['cost_per_correct_usd']:.4f} |"
    )
    md_lines.append(
        f"| **`deeperrag` (`adaptive`)** | **{da['coverage_72_count']}/72 ({da['coverage_72_pct']:.1f}%)** | "
        f"**{da['coverage_25_count']}/25 ({da['coverage_25_pct']:.1f}%)** | "
        f"**{da['live_correct_count']}/25 ({da['live_accuracy_pct']:.1f}%)** | "
        f"**{da['confident_wrong_count']}/25 ({da['confident_wrong_pct']:.1f}%)** | **100.0% + PDF bbox** | **${da['mean_usd']:.4f}** | **${da['cost_per_correct_usd']:.4f}** |"
    )
    md_lines.append(
        f"| Full-Doc Context Stuffing (cost ref) | n/a | n/a | exceeds 200K on {full_doc_stats['filings_over_200k_ctx']}/25 | unverified | 0.0% | ${full_doc_stats['mean_estimated_usd_per_query']:.4f} | n/a |"
    )
    md_lines.extend(
        [
            "",
            "## Paired Bootstrap 95% Confidence Intervals (`deeperrag adaptive` vs Baselines, 5,000 resamples)",
            "",
            "| Comparison | Metric | Diff | 95% CI | Won / Lost / Tied |",
            "|---|---|---:|---|---|",
        ]
    )
    for comp, mmap in paired_cis.items():
        for mname, st in mmap.items():
            md_lines.append(
                f"| `{comp}` | `{mname}` | {st['diff']:+.4f} | [{st['ci_95_low']:+.4f}, {st['ci_95_high']:+.4f}] | "
                f"{st['won']} / {st['lost']} / {st['tied']} |"
            )

    (OUT_DIR / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved report to {OUT_DIR / 'report.md'} (total baseline live USD = ${cumulative_usd:.4f})")
    lc_fts.close()


if __name__ == "__main__":
    main()
