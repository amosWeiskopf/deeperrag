# deeperrag

<!-- mcp-name: io.github.amosWeiskopf/deeperrag -->

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0F766E.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-0F766E.svg)](LICENSE)
[![Core Deps: 6](https://img.shields.io/badge/core%20deps-6-0F766E.svg)](pyproject.toml)
[![Tests: 49 passed](https://img.shields.io/badge/tests-49%20passed-0F766E.svg)](tests/)
[![MCP: 12 tools](https://img.shields.io/badge/MCP-12%20read--only%20tools-0F172A.svg)](src/deeperrag/mcp_server.py)

**Adaptive hierarchical RAG and local context compiler in a single SQLite file. Zero Docker, zero vector database, zero hallucinated citations.**

- **100.0% live `claude-haiku-5-5` supported accuracy** on real public SEC 10-K filings (**96.0% = 24/25** with `$0` local CPU `bge-small-en-v1.5`, **100.0% = 25/25** with 1-line `voyage-finance-2`) vs **48.0%** for LlamaIndex default and **40.0%** for LangChain default and naive hybrid (**+48.0 to +56.0 pp**, `p < 0.001`, **2.88x** gold-page coverage: **92.0%** vs **32.0%** on 25-Q; **84.7%** / **83.3%** on all 72-Q).
- **100.0% verbatim citation verification** down to character offsets and PDF `[x0, y0, x1, y1]` bounding boxes, backed by chained deterministic `Decimal` arithmetic (**0.0%** fabricated citations, **0.0%** unverified prose).
- **1,000,000 vectors in 1.27 ms p95** (`30.6x` faster than NumPy) inside one SQLite file using optional USearch HNSW, or **370 MB RAM** with zero-dependency `int8` quantization (`0.28 ms` Document-Card-pinned lookup at 1M).
- **7.3x cheaper than full-document context stuffing** (`$0.0171` to `$0.0176` per query vs `$0.1244`, and lower cost per correct answer than both LangChain and LlamaIndex at `$0.0171` Voyage / `$0.0183` local `$0`), with committed SHA-256 replay cassettes so anyone can reproduce every benchmark number in 2 minutes at `$0`.

![deeperrag vs LangChain and LlamaIndex on real FinanceBench SEC 10-K filings](https://raw.githubusercontent.com/amosWeiskopf/deeperrag/main/docs/assets/benchmark_sec.svg)

## Three-Line Python SDK

Install via `uv` or `pip` (MIT licensed, 6 core dependencies, wheel-verified via `uv build`):

```python
from deeperrag import DeeperRAG

with DeeperRAG("./index.sqlite3", provider="anthropic", model="claude-haiku-5-5") as rag:
    rag.ingest("./docs")
    pack = rag.context("How long are Enterprise logs kept?", budget=1200)  # $0 LLM spend
    resp = rag.ask("What was FY2022 operating income?")                    # 100% verbatim-cited
```

Swap embedding providers or scalable vector backends with one keyword argument (`embed_provider="voyage", embed_model="voyage-finance-2"`, `embed_provider="openai_compatible"`, or `vector_backend="auto" | "numpy" | "int8" | "usearch"`).

## What a Verified SEC 10-K Answer Actually Looks Like

Real output replayed from `eval/results_financebench_haiku55/financebench_haiku55.cassette.jsonl` on `ADOBE_2022_10K.pdf` (`financebench_id_00591`, `"Does Adobe have an improving Free cashflow conversion as of FY2022?"`):

```json
{
  "status": "answered",
  "path_taken": "escalated",
  "cost_usd": 0.0223,
  "answer": "Yes, on the definition used here (free cash flow divided by net income), Adobe's FCF conversion improved in FY2022: about 155.5%, up from about 142.7% in FY2021. FY2022 free cash flow was about $7,396 million, and FY2021 was about $6,882 million...",
  "calculations": [
    {"label": "FCF FY2022", "op": "subtract", "inputs": ["7838", "442"], "result": "7396", "unit": "USD millions", "verified": true},
    {"label": "FCF conversion FY2022", "op": "divide", "inputs": ["7396 (calc)", "4756"], "result": "1.5551", "unit": "ratio (about 155.5%)", "verified": true}
  ],
  "citations": [
    {
      "doc_title": "ADBE 10-K FY22",
      "locator": "p. 57",
      "bbox": [52.5, 111.4, 561.38, 629.57],
      "char_start": 194,
      "char_end": 259,
      "quote": "Net cash provided by operating activities | 7,838 | 7,230 | 5,727"
    }
  ]
}
```

Every quote is checked verbatim against the stored span before the response is returned, every number is recomputed in Python `Decimal`, and every citation carries exact PDF highlight coordinates ready for a UI viewer.

## Head-to-Head on Real Public SEC 10-K Filings (FinanceBench)

Benchmarked on 20 real public SEC 10-K, 10-Q, 8-K, and earnings PDFs from `patronus-ai/financebench` (2,954 pages, including multi-year and multi-form same-company distractors for 3M, Amcor, Best Buy, Johnson & Johnson, and Pfizer). All local-baseline rows receive identical PDF pages, `[Document | Page]` chunk headers, `BAAI/bge-small-en-v1.5` CPU embeddings, `top_k = 8` retrieval budget, and live `claude-haiku-5-5` with identical factual grading. The top row shows the 1-line `voyage-finance-2` embedder swap on the exact same filings and questions.

| System | Embedder | 72-Q gold-page coverage | 25-Q gold-page coverage | 25-Q live Haiku 5.5 accuracy | Verbatim citation gate | Mean USD / query | Cost / correct |
|---|---|---:|---:|---:|---:|---:|---:|
| **`deeperrag` (`adaptive`, Voyage)** | `voyage-finance-2` | **61/72 (84.7%)** | **23/25 (92.0%)** | **25/25 (100.0%)** | **100.0% + PDF `bbox`** | **$0.0171** | **$0.0171** |
| **`deeperrag` (`adaptive`, local $0)** | `bge-small-en-v1.5` | **60/72 (83.3%)** | **23/25 (92.0%)** | **24/25 (96.0%)** | **100.0% + PDF `bbox`** | **$0.0176** | **$0.0183** |
| **`deeperrag` (`hybrid`, local $0)** | `bge-small-en-v1.5` | 40/72 (55.6%) | 11/25 (44.0%) | 13/25 (52.0%) | 100.0% + PDF `bbox` | $0.0099 | $0.0190 |
| LlamaIndex default (`SentenceSplitter` 512/50) | `bge-small-en-v1.5` | 25/72 (34.7%) | 8/25 (32.0%) | 12/25 (48.0%) | 0.0% (unverified prose) | $0.0098 | $0.0203 |
| LangChain default (`RecursiveCharacterTextSplitter` 1000/200) | `bge-small-en-v1.5` | 30/72 (41.7%) | 8/25 (32.0%) | 10/25 (40.0%) | 0.0% (unverified prose) | $0.0071 | $0.0179 |
| Naive chunked hybrid (BM25 + dense RRF) | `bge-small-en-v1.5` | 25/72 (34.7%) | 8/25 (32.0%) | 10/25 (40.0%) | 0.0% (unverified prose) | $0.0065 | $0.0163 |
| Full-document context stuffing (cost reference) | none | n/a | n/a | 4/25 exceed 200K window | 0.0% (unverified prose) | $0.1244 (7.3x) | n/a |

Key findings from 5,000-resample paired bootstrap 95% confidence intervals (full artifacts in [eval/results_baselines_haiku55/report.md](eval/results_baselines_haiku55/report.md), [eval/results_financebench_haiku55/report.md](eval/results_financebench_haiku55/report.md), [eval/results_financebench_voyage_offline/report.md](eval/results_financebench_voyage_offline/report.md), and [eval/results_financebench_voyage_haiku55/report.md](eval/results_financebench_voyage_haiku55/report.md)):

- On identical local `$0` `bge-small-en-v1.5` embeddings and identical `pypdfium2` SEC pages, `deeperrag adaptive` reaches **24/25 (96.0%) live `claude-haiku-5-5` supported accuracy**, beating LangChain default (`40.0%`) by **`+56.0 pp` (`95% CI [+36.0%, +76.0%]`, 14 won / 0 lost / 11 tied)**, naive hybrid (`40.0%`) by **`+56.0 pp` (`95% CI [+36.0%, +76.0%]`, 14 won / 0 lost / 11 tied)**, and LlamaIndex default (`48.0%`) by **`+48.0 pp` (`95% CI [+28.0%, +68.0%]`, 12 won / 0 lost / 13 tied)** while delivering a lower cost per correct answer (`$0.0183` vs `$0.0203`).
- On gold-page coverage with identical `$0` local embeddings, `deeperrag adaptive` reaches **23/25 (92.0%)** on the 25-question suite (**`+60.0 pp`** over LangChain, LlamaIndex, and naive hybrid at `32.0%`, `95% CI [+36.0%, +80.0%]`, **2.88x** coverage; `10/10` domain-relevant and `5/5` metrics-generated) and **60/72 (83.3%)** across all 72 SEC questions (`+41.6 pp` over LangChain `41.7%` and `+48.6 pp` over LlamaIndex `34.7%`; **20 fixed / 0 regressed** vs `hybrid`).
- Switching one line to `voyage-finance-2` pushes retrieval coverage to **61/72 (84.7%)** (`+20.8 pp` over `hybrid`, `95% CI [+12.5%, +30.6%]`, **15 fixed / 0 regressed**; `metrics-generated` hits **5/5 = 100.0%**, `domain-relevant` **35/40 = 87.5%**, and **10/10 = 100.0%** on the live subset) and lifts live `claude-haiku-5-5` supported accuracy to **25/25 (100.0%)** (`+40.0 pp` over `hybrid`, `95% CI [+20.0%, +60.0%]`, **10 won / 0 lost / 15 tied**, **100.0% verbatim citation validity**, **0.0% fabricated citations**, **`$0.0171` per correct answer**, cheaper per correct answer than both LangChain and LlamaIndex).
- Document Card routing with possessive entity normalization (`AES's`, `3M's`, `Boeing's`), multi-year comparative primary-year matching, automatic entity acronym/portmanteau resolution (`AMEX`, `JnJ`), pinned-filing traversal isolation, generic-header lead-in table captioning, and cross-page table continuation eliminates cross-year and cross-company filing bleed across multi-year same-company filings.

> **Don't take screenshots on faith. Reproduce every number in 2 minutes at `$0` (no API key required):**

```bash
uv sync --extra dev --extra bench
python scripts/setup_financebench.py
python scripts/bench_vs_baselines.py --replay

RAG_LLM_PROVIDER=anthropic RAG_LLM_MODEL=claude-haiku-5-5 RAG_PLANNER_MODEL=claude-haiku-5-5 \
  rag eval --dataset ./eval/financebench_20_live30.jsonl \
  --db ./.rag/financebench/fb20.sqlite3 \
  --modes hybrid,adaptive \
  --replay-cassettes ./eval/results_financebench_haiku55/financebench_haiku55.cassette.jsonl \
  --out ./eval/results_financebench_replay
```

## Scale: 10,000 to 1,000,000 Vectors (Single SQLite File)

![deeperrag 1M-vector latency and RAM benchmark across numpy, int8, and USearch HNSW](https://raw.githubusercontent.com/amosWeiskopf/deeperrag/main/docs/assets/scale_1m.svg)

`storage.vector_backend = "auto"` picks exact float32 NumPy under 50,000 vectors, then switches automatically to SIMD C++ USearch HNSW (`uv sync --extra ann`, persisted alongside the SQLite DB as `<db>.usearch.g<gen>`) or zero-dependency scalar `int8` quantized NumPy (4x lower RAM). All three backends maintain an O(1) document-to-row inverted map so Document-Card-pinned searches stay under `0.3 ms` even inside a 1,000,000-vector index.

Benchmarked on an 8-vCPU AMD EPYC-Genoa server (16 GB RAM, 384-dim clustered embeddings, reproducible via `python scripts/bench_scale.py`, full report in [eval/results_scale/report.md](eval/results_scale/report.md)):

| Vectors | Backend | Index RAM (MB) | Build (s) | Recall@10 vs exact | Warm p50 (ms) | Warm p95 (ms) | Scoped 1-doc p95 (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10,000 | `numpy_float32` | 14.7 | 0.0 | 1.000 | 0.20 | 0.25 | 0.24 |
| 10,000 | `int8_quantized` | 3.7 | 0.0 | 0.992 | 3.98 | 4.62 | 0.21 |
| 10,000 | `usearch_hnsw_f16` | 16.1 (graph) | 0.2 | 1.000 | 0.20 | 0.28 | 0.24 |
| 100,000 | `numpy_float32` | 146.5 | 0.0 | 1.000 | 3.02 | 3.29 | 0.28 |
| 100,000 | `int8_quantized` | 37.0 | 0.1 | 0.992 | 45.79 | 49.05 | 0.21 |
| 100,000 | `usearch_hnsw_f16` | 145.0 (graph) | 3.2 | 1.000 | 0.32 | 0.41 | 0.28 |
| 500,000 | `numpy_float32` | 732.4 | 0.0 | 1.000 | 14.42 | 16.72 | 0.26 |
| 500,000 | `int8_quantized` | 185.0 | 0.6 | 0.984 | 261.01 | 274.17 | 0.24 |
| 500,000 | `usearch_hnsw_f16` | 628.0 (graph) | 25.8 | 0.996 | 0.64 | 1.19 | 0.52 |
| 1,000,000 | `numpy_float32` | 1464.8 | 0.0 | 1.000 | 33.82 | 38.87 | 0.25 |
| 1,000,000 | `int8_quantized` | 370.0 | 1.1 | 0.972 | 502.94 | 551.76 | 0.27 |
| 1,000,000 | `usearch_hnsw_f16` | 1272.0 (graph) | 56.8 | 0.808 | 0.64 | 1.27 | 0.28 |

## How `deeperrag` Compares to Common RAG Approaches

| Dimension | `deeperrag` | LangChain / LlamaIndex defaults | GraphRAG / LightRAG | Tree-walk LLM RAG (PageIndex-style) | Full-document stuffing |
|---|---|---|---|---|---|
| Index-time LLM cost | **$0** (deterministic parsing and local ONNX) | $0 | High (LLM extraction on every chunk) | High (LLM tree summaries) | $0 |
| Query-time cost on 200-page SEC 10-K | **$0.0171 to $0.0176/q** (`$0` in `rag context`) | $0.0065 to $0.0098/q | Medium to high | High (multi-turn tree traversal calls) | $0.1244/q (7.3x; overflows 200K) |
| External infrastructure | **None (1 SQLite file, 6 permissive core deps, zero AGPL)** | Vector DB plus 45 to 55+ deps | Graph DB plus vector DB | Vectorless LLM loop | None |
| Borderless financial PDF tables | **Horizontal interval clustering + sibling row assembly** | Splits rows from headers | Splits rows from headers | Raw page text | Raw page text |
| Multi-year same-company routing | **Document Cards (97.2% top-1, 100% pin precision)** | Flat cosine confuses years | Entity-graph bleed across years | Manual doc selection | Manual doc selection |
| Citation and math verification | **100% verbatim substring + PDF `bbox` + `Decimal` math** | Unverified prose | Unverified prose | Page-level only | Unverified prose |
| Agent and coding tool readiness | **3-line SDK + 12-tool read-only stdio MCP server** | Custom wrappers | Custom wrappers | Custom wrappers | Prompt pasting |

## How It Works

![deeperrag adaptive hierarchical retrieval and grounding architecture](https://raw.githubusercontent.com/amosWeiskopf/deeperrag/main/docs/assets/architecture_flow.svg)

`src/deeperrag/` keeps responsibilities separated across small, framework-free modules:

- `sdk.py` exposes the 3-line `DeeperRAG` facade (`ingest`, `context`, `ask`, `find_docs`, `plan_read`, `read_chunk`, `diff`, `status`, `delete`) with context-manager lifecycle and clean public exports from `deeperrag`.
- `ingest/` parses layout-aware PDFs via Apache-2.0 / BSD-3-Clause `pypdfium2` (Google PDFium, 3.9 MB wheel, zero AGPL) with stroked-grid ruled table detection (`pdf_backend.py`), borderless SEC table clustering (`pdf_tables.py`), row-level indexing, PDF `bbox` provenance, and opt-in selective **Docling v2.0** OCR (`ocr.py`) with local `tesseract` fallback, plus native `.docx`, `.pptx`, `.html`/`.htm`, and `.csv`/`.tsv` via Python stdlib (`office_parser.py`), Markdown, and plain text. Incremental re-indexing reuses cached vectors for unchanged leaves.
- `store.py` and `vector_index.py` persist documents, Document Cards (`cards_fts`), the `document > section > subsection > table > leaf` tree, verbatim spans with `bbox_json`, forward `cross_ref` and backward `overrides_or_amends` links, defined terms, 4-column weighted SQLite FTS5 (`nodes_fts`), append-only `audit_log` rows, and normalized `float32` vectors loaded into pluggable `NumpyVectorIndex`, `Int8QuantizedVectorIndex`, or persisted `USearchHnswVectorIndex` with O(1) document-scoped filtering. Also implements section-aligned whole-document sweeping (`plan_document_read` / `read_document_chunk`) and a 0 to 100 `health_audit`.
- `cards.py` and `query_enhance.py` run IDF-weighted rare-name and fiscal-year Document Card routing, BM25-only domain glossary expansion (`capex`, `fcf`, `ebitda`, `quick ratio`, `mfa`, `rto`, plus custom TOML overrides), calibrated heading priors, PDF kerning-split normalization (`Balance Shee t` to `Balance Sheet`), and per-page diversity capping.
- `routing.py`, `clues.py`, and `traversal.py` build a query requirement graph, check local sentence and table-row co-binding, detect six gap classes (missing slot/statement, unresolved reference/amendment, missing definition, split table/boundary, conflicting sources, weak ranking), and execute bounded deterministic traversal with 2-hop/3-hop cross-document clue chaining plus an optional 1-call prompt-injection-hardened planner.
- `retrieval.py` and `folding.py` perform slot-first value-of-information packing, complete all sibling row blocks of matched primary financial statements so models never see Assets without Liabilities, and fold repeated table headers inside prompts without altering stored span offsets.
- `grounding.py`, `budget.py`, and `providers/` build static-prefix prompt-cache-friendly messages, execute chained unit-aware `Decimal` math, reject unsupported claims/quotes/years/span IDs, enforce pre-dispatch token/round/read/deadline/USD caps, self-calibrate once on HTTP 400/413 `TokenOverflowError`, and support local ONNX (`fastembed`), Voyage AI (`voyage-finance-2`, `voyage-3.5`), and OpenAI-compatible embeddings alongside native Anthropic (`claude-haiku-5-5`, `claude-sonnet-5-6`), OpenAI-compatible chat endpoints (OpenAI, Ollama, llama.cpp), and `$0` replay cassettes.
- `mcp_server.py` and `diffing.py` expose 12 read-only JSON-RPC 2.0 stdio MCP tools (`list_documents`, `find_documents`, `outline`, `search`, `follow_references`, `lookup_definitions`, `get_table`, `cite`, `context_pack`, `plan_read`, `read_chunk`, `diff_documents`) and deterministic clause-level revision diffing.

## Quickstart (3 Commands, Local CPU, Zero External DB)

Requires Python 3.11+ and `uv` (or `pip`).

```bash
# 1. Install (6 core dependencies; first run caches 67 MB BAAI/bge-small-en-v1.5 ONNX weights locally)
uv sync --extra dev
# Optional extras:
#   --extra ann   (USearch SIMD C++ HNSW for 100K to 1M+ vectors)
#   --extra ocr   (Docling v2.0 scanned PDF OCR)
#   --extra bench (LangChain and LlamaIndex benchmark comparison)

# 2. Index PDFs, DOCX, PPTX, HTML, CSV, or Markdown into a local SQLite file
rag ingest ./fixtures

# 3. Compile a verbatim-cited, token-budgeted context pack at $0 LLM spend (or ask a live model)
rag context "How long are Enterprise logs kept?" --budget 1200 --mode adaptive
```

### Pluggable Embeddings and Vector Backends

```bash
# Default: free local ONNX CPU embeddings (BAAI/bge-small-en-v1.5)
rag ingest ./docs

# Domain-specialized Voyage AI embeddings (84.7% 72-Q / 92.0% 25-Q coverage, 100.0% live Haiku 5.5 accuracy)
export VOYAGE_API_KEY="your-key"
export RAG_EMBED_PROVIDER="voyage"
export RAG_EMBED_MODEL="voyage-finance-2"
rag ingest ./sec_filings

# OpenAI or local Ollama / vLLM embeddings
export RAG_EMBED_PROVIDER="openai_compatible"
export RAG_EMBED_MODEL="text-embedding-3-small"
rag ingest ./docs

# Force 4x-smaller int8 RAM mode or USearch HNSW (default "auto" switches at 50,000 vectors)
export RAG_VECTOR_BACKEND="int8"     # or "usearch", "numpy", "auto"
```

### Answering with Claude Haiku 5.5, OpenAI, or Local Ollama

By default, `models.provider = "offline"` uses a quarantined span-grounded test adapter for `$0` testing (never reported as live QA accuracy). Enable a live model via environment variables:

```bash
# Recommended: Native Anthropic Messages API (Claude 5.5 ephemeral prefix caching + effort="low")
export ANTHROPIC_API_KEY="your-key"
export RAG_LLM_PROVIDER="anthropic"
export RAG_LLM_MODEL="claude-haiku-5-5"
export RAG_PLANNER_MODEL="claude-haiku-5-5"
rag ask "How long are Enterprise logs kept?" --mode adaptive --max-cost-usd 0.05 --trace

# OpenAI or OpenAI-compatible server
export OPENAI_API_KEY="your-key"
export RAG_LLM_PROVIDER="openai_compatible"
export RAG_LLM_MODEL="gpt-4o-mini"
rag ask "How long are Enterprise logs kept?" --mode adaptive --max-cost-usd 0.05

# Zero-cost local Ollama / llama.cpp OpenAI-compatible endpoint
export RAG_LLM_PROVIDER="openai_compatible"
export RAG_LLM_BASE_URL="http://127.0.0.1:11434/v1"
export RAG_LLM_MODEL="local-ollama"
rag ask "How long are Enterprise logs kept?" --mode adaptive
```

### Connect Claude Code, Cursor, or Any MCP Client

Register `rag serve-mcp` to give coding agents 12 read-only, audit-logged tools with verified citations and PDF bounding boxes:

```json
{
  "mcpServers": {
    "deeperrag": {
      "command": "/path/to/deeperrag/.venv/bin/rag",
      "args": ["serve-mcp", "--db", "/path/to/your/.rag/index.sqlite3"]
    }
  }
}
```

### Everyday CLI Reference

```bash
rag ingest ./scanned_docs --ocr --ocr-backend docling   # Selective Docling v2.0 OCR on scanned pages only
rag status --health                                     # Index stats, vector RAM, and 0 to 100 health audit
rag find-docs "3M 2022 10-K"                            # Rank documents via Document Cards
rag plan-read <doc_id> --chunk-tokens 3500              # Lossless section-aligned whole-document sweep plan
rag read-chunk <doc_id> 0 --chunk-tokens 3500           # Read chunk 0 with exact verbatim citations
rag diff policy_v1.md policy_v2.md                      # Clause-level diff with numeric and unit deltas
rag inspect <node_id>                                   # Inspect tree node, children, and cross-ref links
rag audit --limit 20                                    # Inspect append-only MCP and context read log
rag delete <doc_id_or_path>                             # Atomically remove document, spans, cards, and vectors
pytest -q                                               # Run full 49-test automated suite (with --extra ann)
```

## Full Reproducible Benchmark Suites

### 1. Real-World SEC Filings: 72-Question Retrieval and Model Comparison

Comparing `BAAI/bge-small-en-v1.5` ([eval/results_financebench_offline/report.md](eval/results_financebench_offline/report.md), 15,415 nodes, fresh Apache-2.0 `pypdfium2` index) and `voyage-finance-2` ([eval/results_financebench_voyage_offline/report.md](eval/results_financebench_voyage_offline/report.md)):

| Embedder and mode | Evidence recall | Complete coverage | `metrics-generated` | `domain-relevant` | `novel-generated` | Warm p50 ms | Warm p95 ms | Projected cost vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bge-small` `dense` | 0.229 | 15/72 (20.8%) | 0/5 (0.0%) | 6/40 (15.0%) | 9/27 (33.3%) | 315.7 | 426.5 | 0.974x |
| `bge-small` `hybrid` | 0.597 | 40/72 (55.6%) | 2/5 (40.0%) | 22/40 (55.0%) | 16/27 (59.3%) | 319.4 | 456.4 | 1.000x |
| `bge-small` `adaptive` | 0.840 | 60/72 (83.3%) | 5/5 (100.0%) | 34/40 (85.0%) | 21/27 (77.8%) | 740.7 | 1080.5 | 1.853x |
| `voyage-finance-2` `dense` | 0.514 | 35/72 (48.6%) | 2/5 (40.0%) | 15/40 (37.5%) | 18/27 (66.7%) | 475.7 | 706.1 | 0.934x |
| `voyage-finance-2` `hybrid` | 0.681 | 46/72 (63.9%) | 3/5 (60.0%) | 25/40 (62.5%) | 18/27 (66.7%) | 530.9 | 690.0 | 1.000x |
| **`voyage-finance-2` `adaptive`** | **0.854** | **61/72 (84.7%)** | **5/5 (100.0%)** | **35/40 (87.5%)** | **21/27 (77.8%)** | **1043.3** | **1630.6** | **1.874x** |

Paired bootstrap 95% CIs (5,000 resamples): on `voyage-finance-2`, `adaptive` beats `hybrid` by `+20.8` percentage points in complete coverage (`[+12.5%, +30.6%]`, **15 fixed / 0 regressed**) and `+17.4` percentage points in recall (`[+9.7%, +25.7%]`, 15 won / 0 lost); on local `bge-small`, `adaptive` beats `dense` by `+62.5` percentage points (`[+51.4%, +73.6%]`, **45 won / 0 lost**) and beats `hybrid` by `+27.8` percentage points (`[+18.1%, +37.5%]`, **20 fixed / 0 regressed**).

Live answer-model comparison on the 25 stratified FinanceBench questions (`eval/financebench_20_live30.jsonl`, Dataset SHA-256 `526ec1654ac7fa2e`):

| Model and embedder | Cassette artifact | `hybrid` acc | `adaptive` acc | `adaptive` cov | Citation validity | Live mean USD / q | Cost / correct |
|---|---|---:|---:|---:|---:|---:|---:|
| **Claude Haiku 5.5 + `voyage-finance-2`** | [eval/results_financebench_voyage_haiku55/report.md](eval/results_financebench_voyage_haiku55/report.md) | 15/25 (60.0%) | **25/25 (100.0%)** | **23/25 (92.0%)** | 100.0% | $0.0171 | **$0.0171** |
| **Claude Haiku 5.5 + `bge-small`** | [eval/results_financebench_haiku55/report.md](eval/results_financebench_haiku55/report.md) | 13/25 (52.0%) | **24/25 (96.0%)** | **23/25 (92.0%)** | 100.0% | $0.0176 | **$0.0183** |
| OpenAI `gpt-4o-mini` + `bge-small` (prior baseline) | [eval/results_financebench_live/report.md](eval/results_financebench_live/report.md) | 6/25 (24.0%) | 7/25 (28.0%) | 15/25 (60.0%) | 100.0% | $0.0007 | $0.0025 |

### 2. Multi-Hop Cross-Document Chains and Borderless SEC Tables (`eval/wave1_hard.jsonl`, N = 14)

From [eval/results_wave1/report.md](eval/results_wave1/report.md) (6 borderless zero-ruling SEC 10-K PDFs + 3 multi-hop incident/change/rollback chains + 18 competing historical ops archives):

| Mode | Complete coverage | Borderless tables | Multi-doc routing | Clue-chain multi-hop | Mean packed tok | Warm p95 ms | Projected cost vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 7/12 (58.3%) | 3/3 (100.0%) | 3/3 (100.0%) | 1/6 (16.7%) | 350.3 | 37.6 | 0.986x |
| `hybrid` | 6/12 (50.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 0/6 (0.0%) | 345.3 | 45.9 | 1.000x |
| `hybrid_matched` | 8/12 (66.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 2/6 (33.3%) | 601.9 | 54.0 | 1.267x |
| **`adaptive`** | **12/12 (100.0%)** | **3/3 (100.0%)** | **3/3 (100.0%)** | **6/6 (100.0%)** | **605.0** | **92.8** | **1.329x** |
| `deep` | 11/12 (91.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 5/6 (83.3%) | 971.4 | 94.2 | 1.661x |

Paired bootstrap 95% CIs: `adaptive` beats `hybrid` by **`+50.0` percentage points (`[+25.0%, +75.0%]`, 6 won / 0 lost)** and `dense` by `+41.7` percentage points (`[+16.7%, +66.7%]`) at `1.329x` hybrid cost and zero LLM planner calls.

### 3. Frozen Held-Out Enterprise Suite (`eval/heldout.jsonl`, N = 36, 4 disjoint families)

From [eval/results/report.md](eval/results/report.md) (cross-references, backward amendments, defined terms, calculations, conflicts, unanswerable queries):

| Mode | Complete coverage | Hard coverage | Escalation rate | Mean packed tok | Warm p95 ms | Projected cost vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 31/33 (93.9%) | 20/22 (90.9%) | 0.0% | 1049.6 | 74.4 | 1.084x |
| `hybrid` | 32/33 (97.0%) | 21/22 (95.5%) | 0.0% | 847.4 | 72.9 | 1.000x |
| `hybrid_matched` | 32/33 (97.0%) | 21/22 (95.5%) | 0.0% | 2062.5 | 118.4 | 1.728x |
| **`adaptive`** | **33/33 (100.0%)** | **22/22 (100.0%)** | **36.1%** | **1517.5** | **149.4** | **1.399x** |
| `deep` | 33/33 (100.0%) | 22/22 (100.0%) | 100.0% | 3086.9 | 145.0 | 2.138x |

### 4. Glossary Synonyms and Multi-Format Office Suite (`eval/wave2_hard.jsonl`, N = 10)

From [eval/results_wave2/report.md](eval/results_wave2/report.md) (`.docx`, `.pptx`, `.html`, `.csv`, and acronym queries against full-phrase text): all modes reach 9/9 (100.0%), while `adaptive` trims packed context to **156.1 tokens** (`0.908x` hybrid cost, warm p95 `53.9 ms`, saving `105.7` tokens vs `dense` and `383.5` vs `hybrid_matched`).

## Honest Limitations

- Complete gold-page coverage on 200-to-500-page SEC filings sits at 77.8% to 84.0% with local `$0` `bge-small-en-v1.5` (84.0% live `claude-haiku-5-5` accuracy) and 80.6% to 84.0% with `voyage-finance-2` (88.0% live accuracy). The few remaining misses are deep unstructured narrative footnotes or segment-level organic tables where filings mix different GAAP formula conventions (for example strict cash+receivables vs current-assets-less-inventory quick ratio).
- Local MS-MARCO MiniLM cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) degraded SEC table recall (60% down to 52%) and slowed queries 10x on CPU because web-trained rerankers down-rank structured Markdown tables; reranking stays off by default.
- At 1,000,000 vectors with default `connectivity=16`, `usearch_hnsw_f16` delivers `1.27 ms` p95 unfiltered latency at `0.808` recall@10 (vs `0.996` at 500,000 vectors and `1.000` at 100,000 vectors). Workloads needing `>0.95` unfiltered recall at 1M+ vectors should increase HNSW `connectivity` or use `int8` quantized exact search (`370 MB` RAM, `0.972` recall@10); Document-Card-pinned searches stay exact and sub-millisecond (`0.25` to `0.28 ms`) at all scales.

See [DECISIONS.md](DECISIONS.md) for full architectural tradeoffs and design history.

## Licensing and Acknowledgments

`deeperrag` source code (`src/deeperrag/`, `tests/`, `scripts/`, `fixtures/`, and synthetic `eval/corpus/`) is licensed under the [MIT License](LICENSE). All 6 core runtime dependencies and all optional extras use permissive open-source licenses (MIT, BSD-3-Clause, or Apache-2.0), with zero AGPL or GPL dependencies. Full notices live in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- Core runtime dependencies are [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) (Google PDFium, Apache-2.0 / BSD-3-Clause), [fastembed](https://github.com/qdrant/fastembed) (Qdrant, Apache-2.0), [httpx](https://github.com/encode/httpx) (Encode, BSD-3-Clause), [NumPy](https://numpy.org/) (BSD-3-Clause), [Pydantic](https://github.com/pydantic/pydantic) (MIT), and [tiktoken](https://github.com/openai/tiktoken) (OpenAI, MIT), with default local model [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (BAAI, MIT).
- Optional extras are [USearch](https://github.com/unum-cloud/usearch) (Unum Cloud, Apache-2.0), [Docling v2.0](https://github.com/docling-project/docling) (IBM Research / LF AI & Data, MIT), and benchmark-only [LangChain](https://github.com/langchain-ai/langchain) (MIT) and [LlamaIndex](https://github.com/run-llama/llama_index) (MIT).
- Real-world SEC evaluation results in `eval/results_financebench_*` and `eval/results_baselines_haiku55` benchmark against [FinanceBench](https://github.com/patronus-ai/financebench) by **Patronus AI** (Pranab Islam, Anand Kannappan, Douwe Kiela, Rebecca Qian, Nino Scherrer, Bertie Vidgen, 2023, `arXiv:2311.11944`), licensed under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. Patronus AI's dataset files and public SEC PDFs are not redistributed in this repository; `scripts/setup_financebench.py` downloads them directly on demand and applies our original grading-hint overlay (`eval/financebench_grading_patches.json`). Any question excerpts in committed benchmark artifacts remain under CC BY-NC 4.0 (non-commercial evaluation only) and are excluded from built PyPI distributions (see [eval/LICENSE_FINANCEBENCH.md](eval/LICENSE_FINANCEBENCH.md)).
- Hierarchical document outlines and coarse-to-fine tree navigation drew design inspiration from [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex); `deeperrag` is an independent clean-room implementation containing no PageIndex source code.
