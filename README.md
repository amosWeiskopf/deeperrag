# deeperrag

**Adaptive hierarchical RAG and local context compiler in a single SQLite file.**

Most RAG pipelines chop PDFs into blind character windows, hope top-k cosine similarity lands on the right page, and return unverified prose with hallucinated citations. `deeperrag` parses document structure, tables, cross-references, amendments, and defined terms into one local SQLite file (6 core Python dependencies, zero Docker, zero vector database), runs a fast hybrid path on ordinary queries, escalates through the document graph only when a deterministic 6-class gap check detects missing evidence, and verifies every citation verbatim down to character offsets and PDF bounding boxes.

![deeperrag vs LangChain and LlamaIndex on real FinanceBench SEC 10-K filings](docs/assets/benchmark_sec.svg)

## Head-to-Head on Real Public SEC 10-K Filings (FinanceBench)

Benchmarked on 20 real public SEC 10-K, 10-Q, 8-K, and earnings PDFs from `patronus-ai/financebench` (2,954 pages, including multi-year and multi-form same-company distractors for 3M, Amcor, Best Buy, Johnson & Johnson, and Pfizer). Every system receives the exact same PyMuPDF pages, `[Document | Page]` chunk headers, `BAAI/bge-small-en-v1.5` CPU embeddings, `top_k = 8` retrieval budget, and live `claude-haiku-5-5` with identical factual grading.

| System | 72-Q gold-page coverage | 25-Q gold-page coverage | 25-Q live Haiku 5.5 accuracy | Verbatim citation gate | Mean USD / query |
|---|---:|---:|---:|---:|---:|
| **`deeperrag` (`adaptive`)** | **39/72 (54.2%)** | **15/25 (60.0%)** | **14/25 (56.0%)** | **100.0% + PDF `bbox`** | **$0.0132** |
| **`deeperrag` (`hybrid`)** | 36/72 (50.0%) | 13/25 (52.0%) | 12/25 (48.0%) | 100.0% + PDF `bbox` | $0.0096 |
| LlamaIndex default (`SentenceSplitter` 512/50) | 25/72 (34.7%) | 8/25 (32.0%) | 12/25 (48.0%) | 0.0% (unverified prose) | $0.0101 |
| LangChain default (`RecursiveCharacterTextSplitter` 1000/200) | 29/72 (40.3%) | 8/25 (32.0%) | 9/25 (36.0%) | 0.0% (unverified prose) | $0.0072 |
| Naive chunked hybrid (BM25 + dense RRF) | 25/72 (34.7%) | 8/25 (32.0%) | 9/25 (36.0%) | 0.0% (unverified prose) | $0.0067 |
| Full-document context stuffing (cost reference) | n/a | n/a | 4/25 exceed 200K window | 0.0% (unverified prose) | $0.1266 (9.6x) |

Key findings from 5,000-resample paired bootstrap 95% confidence intervals (full artifacts in `eval/results_baselines_haiku55/report.md` and `eval/results_financebench_haiku55/report.md`):

- `deeperrag adaptive` beats LangChain default, LlamaIndex default, and naive chunked hybrid by **`+28.0` percentage points in gold-page coverage** on the 25-question suite (`95% CI [+4.0%, +52.0%]`, 9 won / 2 lost / 14 tied) and by `+13.9` to `+19.5` percentage points across all 72 questions.
- On live `claude-haiku-5-5` answers, `deeperrag adaptive` reaches **14/25 (56.0%)**, beating LangChain default and naive hybrid by `+20.0` percentage points (7 won / 2 lost), LlamaIndex default by `+8.0` percentage points (5 won / 3 lost), and `deeperrag` flat dense by **`+36.0` percentage points (`95% CI [+20.0%, +56.0%]`, 9 won / 0 lost)** while cutting cost per correct answer by 42.6% (`$0.0236` vs `$0.0411`).
- Document Card routing hits **70/72 (97.2%) top-1**, **71/72 (98.6%) top-3**, and **54/54 (100.0%) pinning precision** (zero wrong pins across multi-year same-company filings).
- When `adaptive` covers the target SEC page, `claude-haiku-5-5` plus chained deterministic `Decimal` arithmetic converts **14 of 15 (93.3%)** covered filings into verified answers with 100.0% verbatim citation validity and 0.0% hallucinated citations.

Verify every number yourself at `$0` with no API key by replaying the committed live cassettes:

```bash
uv sync --extra dev --extra bench
python scripts/setup_financebench.py
python scripts/bench_vs_baselines.py --replay

RAG_LLM_PROVIDER=anthropic RAG_LLM_MODEL=claude-haiku-5-5 RAG_PLANNER_MODEL=claude-haiku-5-5 \
  rag eval --dataset ./eval/financebench_20_live30.jsonl \
  --db ./.rag/financebench/fb20.sqlite3 \
  --modes dense,hybrid,adaptive \
  --replay-cassettes ./eval/results_financebench_haiku55/live.cassette.jsonl \
  --out ./eval/results_financebench_replay
```

## Why Developers Switch from Boilerplate RAG

| Capability | Typical LangChain / LlamaIndex tutorial | `deeperrag` |
|---|---|---|
| Core Python dependencies | 45 to 55+ transitive packages | **6** (`fastembed`, `httpx`, `numpy`, `pydantic`, `pymupdf`, `tiktoken`) |
| Storage and infrastructure | External vector DB / Docker / separate BM25 | **Single local SQLite file** (FTS5 + float32 vectors + graph + audit log) |
| Multi-year / multi-doc routing | Flat cosine search confuses 2018 vs 2022 filings | **Document Cards** (97.2% top-1, 100% pin precision on SEC filings) |
| Borderless financial PDF tables | Broken text wraps split rows from column headers | **Horizontal interval clustering**, 12-row blocks, full-statement sibling assembly |
| Cross-references, amendments, multi-hop | Missed if not in initial top-k | **6-class gap detector** + link/definition graph + 2-hop/3-hop clue chaining |
| Citation accuracy | Free-text prose (unverified, prone to hallucination) | **100% verbatim substring gate** with `(char_start, char_end)` and PDF `[x0, y0, x1, y1]` `bbox` |
| Financial arithmetic | Unchecked LLM mental math | **Chained deterministic `Decimal` evaluator** (unit-aware, zero `eval()`) |
| Agent integration | Custom glue code | **Zero-LLM `rag context`** + **12-tool read-only stdio MCP server** (`rag serve-mcp`) |
| Scanned PDFs | Requires external OCR pipeline | **Opt-in selective Docling v2.0 OCR** on image-only pages only (`uv sync --extra ocr`) |
| Live eval cost control | Ad-hoc scripts | **Hard `RAG_EVAL_MAX_USD` ceiling**, SHA-256 replay cassettes, paired bootstrap 95% CIs |

## How It Works

![deeperrag adaptive hierarchical retrieval and grounding architecture](docs/assets/architecture_flow.svg)

`src/deeperrag/` keeps responsibilities separated across small, framework-free modules:

- `ingest/` parses layout-aware PDFs (`pymupdf` with vertical-grid table gating, borderless SEC table clustering in `pdf_tables.py`, row-level indexing, PDF `bbox` provenance, and opt-in selective **Docling v2.0** OCR in `ocr.py` with local `tesseract` fallback), native `.docx`, `.pptx`, `.html`/`.htm`, and `.csv`/`.tsv` via Python stdlib (`office_parser.py`), Markdown, and plain text. Incremental re-indexing reuses cached vectors for unchanged leaves.
- `store.py` persists documents, Document Cards (`cards_fts`), the `document > section > subsection > table > leaf` tree, verbatim spans with `bbox_json`, forward `cross_ref` and backward `overrides_or_amends` links, defined terms, 4-column weighted SQLite FTS5 (`nodes_fts`), append-only `audit_log` rows, and normalized `float32` vectors inside single ACID transactions. Also implements section-aligned whole-document sweeping (`plan_document_read` / `read_document_chunk`) and a 0 to 100 `health_audit`.
- `cards.py` and `query_enhance.py` run IDF-weighted rare-name and fiscal-year Document Card routing, BM25-only domain glossary expansion (`capex`, `fcf`, `ebitda`, `quick ratio`, `mfa`, `rto`, plus custom TOML overrides), calibrated heading priors, PDF kerning-split normalization (`Balance Shee t` to `Balance Sheet`), and per-page diversity capping.
- `routing.py`, `clues.py`, and `traversal.py` build a query requirement graph, check local sentence and table-row co-binding, detect six gap classes (missing slot/statement, unresolved reference/amendment, missing definition, split table/boundary, conflicting sources, weak ranking), and execute bounded deterministic traversal with 2-hop/3-hop cross-document clue chaining plus an optional 1-call prompt-injection-hardened planner.
- `retrieval.py` and `folding.py` perform slot-first value-of-information packing, complete all sibling row blocks of matched primary financial statements so models never see Assets without Liabilities, and fold repeated table headers inside prompts without altering stored span offsets.
- `grounding.py`, `budget.py`, and `providers/` build static-prefix prompt-cache-friendly messages, execute chained unit-aware `Decimal` math, reject unsupported claims/quotes/years/span IDs, enforce pre-dispatch token/round/read/deadline/USD caps, self-calibrate once on HTTP 400/413 `TokenOverflowError`, and support OpenAI-compatible endpoints (OpenAI, Ollama, llama.cpp), native Anthropic Messages API (`claude-haiku-5-5`, `claude-sonnet-5-6`), and `$0` replay cassettes.
- `mcp_server.py` and `diffing.py` expose 12 read-only JSON-RPC 2.0 stdio MCP tools (`list_documents`, `find_documents`, `outline`, `search`, `follow_references`, `lookup_definitions`, `get_table`, `cite`, `context_pack`, `plan_read`, `read_chunk`, `diff_documents`) and deterministic clause-level revision diffing.

## Quickstart (3 Commands, Local CPU, Zero External DB)

Requires Python 3.11+ and `uv` (or `pip`).

```bash
# 1. Install (6 core dependencies; first run caches 67 MB BAAI/bge-small-en-v1.5 ONNX weights locally)
uv sync --extra dev
# Optional extras: --extra ocr (Docling v2.0 scanned PDF OCR), --extra bench (LangChain/LlamaIndex eval)

# 2. Index PDFs, DOCX, PPTX, HTML, CSV, or Markdown into a local SQLite file
rag ingest ./fixtures

# 3. Compile a verbatim-cited, token-budgeted context pack at $0 LLM spend (or ask a live model)
rag context "How long are Enterprise logs kept?" --budget 1200 --mode adaptive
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
pytest -q                                               # Run full 35-test automated suite
```

## Full Reproducible Benchmark Suites

### 1. Real-World SEC Filings: 72-Question Retrieval and Model Comparison

From `eval/results_financebench_offline/report.md` (15,415 nodes, 22.58 MB float32 vectors, `BAAI/bge-small-en-v1.5`):

| Mode | Evidence recall | Complete coverage | `metrics-generated` | `domain-relevant` | `novel-generated` | Warm p50 ms | Warm p95 ms | Projected cost vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.306 | 21/72 (29.2%) | 0/5 (0.0%) | 8/40 (20.0%) | 13/27 (48.1%) | 311.1 | 825.3 | 1.023x |
| `hybrid` | 0.521 | 36/72 (50.0%) | 1/5 (20.0%) | 19/40 (47.5%) | 16/27 (59.3%) | 159.5 | 313.2 | 1.000x |
| `adaptive` | 0.590 | 39/72 (54.2%) | 3/5 (60.0%) | 20/40 (50.0%) | 16/27 (59.3%) | 299.4 | 628.9 | 1.399x |

Paired bootstrap 95% CIs (5,000 resamples): `adaptive` beats `dense` by `+25.0` percentage points in complete coverage (`[+12.5%, +37.5%]`, 22 won / 4 lost / 46 tied) and `+28.5` percentage points in recall (`[+16.0%, +40.3%]`), and beats hardened `hybrid` by `+6.9` percentage points in recall (`[+0.0%, +14.6%]`).

Live answer-model comparison on the 25 stratified FinanceBench questions (`eval/financebench_20_live30.jsonl`, identical retrieved evidence):

- **Claude Haiku 5.5** (`eval/results_financebench_haiku55/report.md`, `$0.7602` cassette / 74 calls, 11.15% KV-cache hit rate): `dense` 5/25 (20.0%), `hybrid` 12/25 (48.0%), `adaptive` **14/25 (56.0%)** (`1.378x` hybrid live USD, `$0.0236` per correct answer).
- **OpenAI `gpt-4o-mini`** (`eval/results_financebench_live/report.md`, `$0.0411` cassette / 70 calls): `dense` 5/25 (20.0%), `hybrid` 6/25 (24.0%), `adaptive` **7/25 (28.0%)** (`1.443x` hybrid live USD, 100.0% citation validity).

### 2. Multi-Hop Cross-Document Chains and Borderless SEC Tables (`eval/wave1_hard.jsonl`, N = 14)

From `eval/results_wave1/report.md` (6 borderless zero-ruling SEC 10-K PDFs + 3 multi-hop incident/change/rollback chains + 18 competing historical ops archives):

| Mode | Complete coverage | Borderless tables | Multi-doc routing | Clue-chain multi-hop | Mean packed tok | Warm p95 ms | Projected cost vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 7/12 (58.3%) | 3/3 (100.0%) | 3/3 (100.0%) | 1/6 (16.7%) | 350.3 | 51.5 | 0.983x |
| `hybrid` | 6/12 (50.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 0/6 (0.0%) | 346.4 | 58.7 | 1.000x |
| `hybrid_matched` | 8/12 (66.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 2/6 (33.3%) | 601.9 | 67.0 | 1.305x |
| **`adaptive`** | **11/12 (91.7%)** | **3/3 (100.0%)** | **3/3 (100.0%)** | **5/6 (83.3%)** | **340.1** | **124.5** | **1.060x** |
| `deep` | 10/12 (83.3%) | 3/3 (100.0%) | 3/3 (100.0%) | 4/6 (66.7%) | 592.5 | 121.7 | 1.305x |

Paired bootstrap 95% CIs: `adaptive` beats `hybrid` by **`+41.7` percentage points (`[+16.7%, +66.7%]`, 5 won / 0 lost)** and `dense` by `+33.3` percentage points (`[+8.3%, +58.3%]`) at `1.060x` hybrid cost and zero LLM planner calls.

### 3. Frozen Held-Out Enterprise Suite (`eval/heldout.jsonl`, N = 36, 4 disjoint families)

From `eval/results/report.md` (cross-references, backward amendments, defined terms, calculations, conflicts, unanswerable queries):

| Mode | Complete coverage | Hard coverage | Escalation rate | Mean packed tok | Warm p95 ms | Projected cost vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 31/33 (93.9%) | 20/22 (90.9%) | 0.0% | 1047.1 | 108.1 | 1.098x |
| `hybrid` | 33/33 (100.0%) | 22/22 (100.0%) | 0.0% | 865.8 | 90.1 | 1.000x |
| `hybrid_matched` | 33/33 (100.0%) | 22/22 (100.0%) | 0.0% | 1965.2 | 101.1 | 1.728x |
| **`adaptive`** | **33/33 (100.0%)** | **22/22 (100.0%)** | **22.2%** | **646.9** | **140.9** | **0.824x** |
| `deep` | 33/33 (100.0%) | 22/22 (100.0%) | 100.0% | 1812.9 | 184.7 | 1.679x |

### 4. Glossary Synonyms and Multi-Format Office Suite (`eval/wave2_hard.jsonl`, N = 10)

From `eval/results_wave2/report.md` (`.docx`, `.pptx`, `.html`, `.csv`, and acronym queries against full-phrase text): all modes reach 9/9 (100.0%), while `adaptive` trims packed context to **120.8 tokens** (`0.877x` hybrid cost, warm p95 `56.0 ms`, saving `141.0` tokens vs `dense` and `289.5` vs `hybrid_matched`).

## Honest Limitations

- Complete gold-page coverage on 200-to-500-page SEC filings currently tops out at 54% to 60% using the local 67 MB `BAAI/bge-small-en-v1.5` CPU embedder. Most remaining misses are deep narrative footnotes buried inside 200+ page filings (such as legal contingency notes or organic segment commentary) rather than primary financial statements.
- Local MS-MARCO MiniLM cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) degraded SEC table recall (60% down to 52%) and slowed queries 10x on CPU because web-trained rerankers down-rank structured Markdown tables; reranking stays off by default.
- Exact NumPy cosine search scales effortlessly to tens of thousands of nodes in a single process (15,415 vectors = 22.58 MB RAM), while multi-million-chunk deployments should swap in an ANN implementation behind the `VectorIndex` protocol.

See `DECISIONS.md` for full architectural tradeoffs and design history.
