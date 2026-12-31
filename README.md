# deeperrag

Cost-bounded, adaptive hierarchical RAG engine and local context compiler running in a single Python process.

Ordinary questions take the fast hybrid path with minimal packed context. When initial passages miss a required fact, forward cross-reference, backward amendment, defined term, table unit or footnote, conflicting clause, or cross-document bridging clue, the engine traverses the stored document tree and link graph within strict pre-dispatch token, round, node-read, deadline, and dollar caps, then generates the final answer once with verified verbatim citations and PDF bounding boxes.

## Architecture Overview

`src/deeperrag/` separates responsibilities across focused, framework-free modules:

- `config.py` loads typed TOML configuration, pricing tables, environment overrides, and canonical config SHA-256 hashes.
- `tokens.py` provides a unified `tiktoken` (`cl100k_base`) BPE token counter shared by chunking, packing, and budget checks.
- `cards.py` builds compact Document Cards (title, filename words, top headings, cover text, covered years) and runs IDF-weighted rare-name and year routing across multi-document corpora (`auto` hard-pins when both a rare name and year match uniquely, otherwise soft-boosts top documents).
- `query_enhance.py` expands finance, security, and legal abbreviations into the BM25 channel via a configurable domain glossary, applies calibrated section-intent heading priors, and provides multi-hit page concentration boosting plus optional per-page diversity capping.
- `ingest/` parses layout-aware PDFs (`pymupdf`, with image-only scan detection, header/footer stripping, cross-page stitching, ruled table extraction, borderless whitespace-aligned SEC table detection in `pdf_tables.py`, row-level table indexing, PDF bounding-box provenance, and opt-in **Docling v2.0** selective scanned-page OCR in `ocr.py` with local `tesseract` fallback), native `.docx`, `.pptx`, `.html`/`.htm`, `.csv`/`.tsv` (`office_parser.py`, pure stdlib), Markdown, and plain text; runs leaf-level incremental re-indexing reusing cached vectors for unchanged nodes; builds the `document > section > subsection > table > leaf` tree; and extracts forward cross-references, backward `overrides_or_amends` links, and a defined-terms registry.
- `store.py` (schema v2 with automatic v1 migration) persists documents, document cards (`cards_fts`), tree nodes, verbatim spans with `bbox_json`, links, definitions, multi-column weighted SQLite FTS5 rows (`nodes_fts`), append-only `audit_log` entries, and normalized `float32` vector blobs inside single ACID transactions, loaded into a contiguous NumPy cosine index (`VectorIndex` protocol). Also provides lossless whole-document section-aligned `plan_document_read` / `read_document_chunk` and a 0 to 100 `health_audit`.
- `diffing.py` aligns clauses and table rows across two indexed document revisions, surfacing added, removed, and modified clauses with exact numeric/unit deltas.
- `folding.py` performs lossless reversible table-header folding across sibling row spans of the same `table_id` without altering `SpanRecord.original_text` so citation offsets stay exact.
- `retrieval.py` runs Document Card routing, glossary-augmented hybrid RRF (`k = 60`), section-intent priors, page boosting, optional reranking, and slot-first value-of-information context packing with calculation table preference and elastic fast-path sizing.
- `routing.py` builds a deterministic query requirement graph, checks local sentence and table-row co-binding (including glossary synonyms and `FY` periods), detects entity-anchored cross-document bridging clues (`clues.py`), and classifies gaps into six orthogonal types.
- `traversal.py` exposes compact scope-enforced operations (`search_nodes`, `get_parent`, `get_children`, `get_neighbors`, `follow_references`, `lookup_definitions`, `read_spans`), executes priority deterministic traversal with cycle guards and 2-hop/3-hop cross-document clue chaining, and optionally invokes one bounded planner call protected against prompt injection.
- `budget.py` enforces pre-dispatch token, call, round, node-read, deadline, and USD caps, reserving final-answer headroom before permitting any planner call, and tracks KV-cache hit rate (`kv_cache_hit_rate_pct`) and folded token savings.
- `grounding.py` builds prompt-cache-friendly static-prefix messages with escaped `<source_span>` tags, executes deterministic `Decimal` unit-aware arithmetic (distinguishing `pct_change` from `percentage_points`), and runs anti-laundering citation validation returning `(char_start, char_end)` offsets and PDF `bbox` coordinates.
- `providers/` includes OpenAI-compatible and Anthropic HTTP adapters with upstream 400/413 token-overflow parsing (`TokenOverflowError`) for single-retry calibrated trimming, offline replay cassettes (`cassettes.py`), and the quarantined `OfflineTestChatModel`.
- `mcp_server.py` exposes 12 read-only JSON-RPC 2.0 stdio MCP tools (`list_documents`, `find_documents`, `outline`, `search`, `follow_references`, `lookup_definitions`, `get_table`, `cite`, `context_pack`, `plan_read`, `read_chunk`, `diff_documents`) with append-only audit logging.

## Installation and Optional Docling v2.0 OCR Extra

Requires Python 3.11+ and `uv` (or `pip`).

```bash
# Base install (fast, lightweight CPU ONNX embeddings + PyMuPDF + stdlib Office/HTML/CSV)
uv sync --extra dev

# Optional Docling v2.0 OCR extra for scanned image-only PDF pages
uv sync --extra dev --extra ocr
```

The first `rag ingest`, `rag ask`, or `rag context` downloads the ONNX CPU embedding weights for `BAAI/bge-small-en-v1.5` (about 67 MB) once and caches them under `~/.cache/deeperrag/models`. Subsequent runs and tests execute fully offline with zero paid API keys.

When `--ocr` is passed to `rag ingest` (or `chunking.ocr_enabled = true`), `deeperrag` extracts only flagged `image_only` scanned PDF pages into a single-page temporary PDF and invokes **Docling v2.0** (`DocumentConverter` + `PdfFormatOption` + `PdfPipelineOptions(do_ocr=True, do_table_structure=True)`), leaving text-selectable pages untouched and fast. All OCR-derived blocks carry `extraction_flags = ["ocr_fallback"]`. Pass `--ocr-backend auto` to fall back to local `tesseract` if Docling v2 is not installed.

## Quickstart Commands (Verified from a Clean Index)

```bash
# Ingest PDF, DOCX, PPTX, HTML, CSV/TSV, Markdown, or plain text (incremental leaf-level vector reuse on updates)
rag ingest ./fixtures

# Ingest scanned PDFs with selective Docling v2.0 OCR on image-only pages
rag ingest ./scanned_docs --ocr --ocr-backend docling

# Inspect index health, vector RAM, link counts, and 0 to 100 graph/OCR health audit
rag status --health

# Rank candidate documents via Document Cards (rare names, years, BM25)
rag find-docs "Northwind Financial 2025"

# Compile a cited, deduplicated, token-budgeted context pack with zero answer LLM calls
rag context "How long are Enterprise logs kept?" --budget 1200 --mode adaptive

# Query in adaptive mode with full routing, glossary, card-routing, and traversal trace
rag ask "How long are Enterprise logs kept?" --mode adaptive --trace

# Plan and read a whole document losslessly at section boundaries (for global synthesis)
rag plan-read <doc_id> --chunk-tokens 3500
rag read-chunk <doc_id> 0 --chunk-tokens 3500

# Run a deterministic clause-level version diff with exact numeric deltas
rag diff version_policy_v1.md version_policy_v2.md

# Inspect any stored tree node, its children, and its outgoing/incoming links
rag inspect <node_id>

# View the append-only read and MCP audit log
rag audit --limit 20

# Start the 12-tool read-only local stdio MCP server for coding agents
rag serve-mcp --db ./.rag/index.sqlite3

# Delete a document and atomically invalidate its spans, cards, FTS rows, links, and vectors
rag delete <doc_id_or_path>

# Run the automated test suite (35 tests covering Waves 1 and 2, Docling v2 OCR, and SEC hardening)
pytest -q
```

## Connecting Coding Agents via MCP

Register `rag serve-mcp` in Claude Code, Cursor, or any stdio MCP client to grant read-only cited access to all 12 tools (`list_documents`, `find_documents`, `outline`, `search`, `follow_references`, `lookup_definitions`, `get_table`, `cite`, `context_pack`, `plan_read`, `read_chunk`, `diff_documents`):

```json
{
  "mcpServers": {
    "deeperrag": {
      "command": "/home/amos/amos_projects/deeperrag/.venv/bin/rag",
      "args": ["serve-mcp", "--db", "/home/amos/amos_projects/deeperrag/.rag/index.sqlite3"]
    }
  }
}
```

Every MCP call and `rag context` invocation appends a timestamped record (client name, tool name, arguments, returned IDs, latency) to the `audit_log` table in SQLite.

## Enabling a Real Chat Model

By default (`config.example.toml`), `models.provider = "offline"` uses the deterministic span-grounded test adapter for zero-cost offline testing and demos. Never treat offline test adapter responses as live QA accuracy.

To enable a live OpenAI-compatible model (OpenAI, proxy, or local Ollama/llama.cpp server) or Anthropic, set environment variables (never put keys in config files):

```bash
# OpenAI or compatible endpoint
export OPENAI_API_KEY="your-key"
export RAG_LLM_PROVIDER="openai_compatible"
export RAG_LLM_MODEL="gpt-4o-mini"
export RAG_PLANNER_MODEL="gpt-4.1-nano"
rag ask "How long are Enterprise logs kept?" --mode adaptive --max-cost-usd 0.05

# Zero-cost local Ollama OpenAI-compatible server
export RAG_LLM_PROVIDER="openai_compatible"
export RAG_LLM_BASE_URL="http://127.0.0.1:11434/v1"
export RAG_LLM_MODEL="local-ollama"
rag ask "How long are Enterprise logs kept?" --mode adaptive

# Native Anthropic Messages API (Claude 5.5 uses ephemeral prefix caching and output_config.effort="low")
export ANTHROPIC_API_KEY="your-key"
export RAG_LLM_PROVIDER="anthropic"
export RAG_LLM_MODEL="claude-haiku-5-5"
export RAG_PLANNER_MODEL="claude-haiku-5-5"
rag ask "How long are Enterprise logs kept?" --mode adaptive --max-cost-usd 0.05
```

## Running the Benchmark Harness and Replay Cassettes

The repository ships three reproducible offline benchmark suites:

1. `eval/corpus/` + `eval/heldout.jsonl` (6 disjoint document families: 2 dev, 4 held-out; 219 leaf spans; 36 held-out questions; frozen thresholds in `eval/frozen_config.toml`).
2. `eval/wave1_corpus/` + `eval/wave1_hard.jsonl` (6 borderless zero-ruling SEC 10-K PDFs across 3 companies and 2 years, 9 cross-document multi-hop operations files, and 18 competing historical postmortem/vendor/rollback/audit archives; 142 leaf spans; 14 hard questions).
3. `eval/wave2_corpus/` + `eval/wave2_hard.jsonl` (domain glossary acronym queries against full-phrase filings plus native `.docx`, `.pptx`, `.html`, and `.csv` documents and 15 distractors; 33 leaf spans; 10 questions).

Remote live-model benchmarking requires an explicit positive spend ceiling via `RAG_EVAL_MAX_USD` (defaults to `0.0`) or `--max-eval-usd`. Record responses once with `--record-cassettes` and replay them offline for free with `--replay-cassettes`:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 \
  rag eval --dataset ./eval/heldout.jsonl \
  --config ./eval/frozen_config.toml \
  --db ./.rag/benchmark.sqlite3 \
  --record-cassettes ./eval/live.cassette.jsonl \
  --out ./eval/results_live

rag eval --dataset ./eval/heldout.jsonl \
  --config ./eval/frozen_config.toml \
  --db ./.rag/benchmark.sqlite3 \
  --replay-cassettes ./eval/live.cassette.jsonl \
  --out ./eval/results_replay
```

## Latest Benchmark Snapshots

The three synthetic suites below run offline retrieval and routing (live LLM QA accuracy remains `unmeasured_offline` on those suites). Suite 4 runs BOTH offline retrieval across all 72 real public SEC filings questions AND a live OpenAI `gpt-4o-mini` recorded-cassette benchmark on 25 stratified questions with deterministic `$0` offline replay.

### 1. Frozen Held-Out Suite (`eval/heldout.jsonl`, N = 36, 4 disjoint families)

From `eval/results/report.md` (schema v2, 219 leaf spans, `BAAI/bge-small-en-v1.5`, config SHA `9bf0cae018ef75c9`):

| Mode | Complete coverage | Hard coverage | Escalation rate | Mean packed tok | Warm p95 ms | Projected cost ratio vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 31/33 (93.9%) | 20/22 (90.9%) | 0.0% | 1047.1 | 108.1 | 1.098x |
| `hybrid` | 33/33 (100.0%) | 22/22 (100.0%) | 0.0% | 865.8 | 90.1 | 1.000x |
| `hybrid_matched` | 33/33 (100.0%) | 22/22 (100.0%) | 0.0% | 1965.2 | 101.1 | 1.728x |
| `adaptive` | 33/33 (100.0%) | 22/22 (100.0%) | 22.2% | 646.9 | 140.9 | 0.824x |
| `adaptive_no_planner` | 33/33 (100.0%) | 22/22 (100.0%) | 22.2% | 646.9 | 180.9 | 0.798x |
| `deep` | 33/33 (100.0%) | 22/22 (100.0%) | 100.0% | 1812.9 | 184.7 | 1.679x |

Across Baseline (709.9 tok, 0.931x) to Wave 1 (688.9 tok, 0.851x) to Wave 2 (**646.9 tok, 0.824x**), `adaptive` kept 33/33 (100.0%) while cutting packed tokens by 400.2 vs `dense` (95% CI `[-735.2, -67.0]`), 1,318.3 vs `hybrid_matched` (`[-1595.3, -1032.8]`), and 1,166.0 vs `deep` (`[-1460.5, -873.8]`).

### 2. Wave 1 Hard Multi-Doc and Borderless-PDF Suite (`eval/wave1_hard.jsonl`, N = 14)

From `eval/results_wave1/report.md` (6 borderless zero-ruling SEC 10-K PDFs + 3 multi-hop operational clue chains + 18 competing historical ops archives, 142 leaf spans):

| Mode | Complete coverage | Borderless tables | Multi-doc routing | Clue-chain multi-hop | Mean packed tok | Warm p95 ms | Projected cost ratio vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 7/12 (58.3%) | 3/3 (100.0%) | 3/3 (100.0%) | 1/6 (16.7%) | 350.3 | 51.5 | 0.983x |
| `hybrid` | 6/12 (50.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 0/6 (0.0%) | 346.4 | 58.7 | 1.000x |
| `hybrid_matched` | 8/12 (66.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 2/6 (33.3%) | 601.9 | 67.0 | 1.305x |
| `adaptive` | 11/12 (91.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 5/6 (83.3%) | 340.1 | 124.5 | 1.060x |
| `adaptive_no_planner` | 11/12 (91.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 5/6 (83.3%) | 340.1 | 124.0 | 1.060x |
| `deep` | 10/12 (83.3%) | 3/3 (100.0%) | 3/3 (100.0%) | 4/6 (66.7%) | 592.5 | 121.7 | 1.305x |

Paired bootstrap 95% CIs (5,000 resamples): `adaptive` beats `hybrid` by `+41.7` percentage points (`[+16.7%, +66.7%]`, 5 won / 0 lost / 7 tied) and beats `dense` by `+33.3` percentage points (`[+8.3%, +58.3%]`, 4 won / 0 lost / 8 tied) at `1.060x` hybrid cost and zero planner calls, while saving `261.8` tokens vs `hybrid_matched` (`[-436.9, -100.6]`) and `252.4` tokens vs `deep` (`[-422.1, -96.7]`).

### 3. Wave 2 Glossary Synonyms and Multi-Format Office Suite (`eval/wave2_hard.jsonl`, N = 10)

From `eval/results_wave2/report.md` (`.docx`, `.pptx`, `.html`, `.csv`, plus finance/security acronym queries against full-phrase text):

| Mode | Complete coverage | Glossary synonyms | Multi-format Office | Escalation rate | Mean packed tok | Warm p95 ms | Projected cost ratio vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 9/9 (100.0%) | 5/5 (100.0%) | 4/4 (100.0%) | 0.0% | 261.8 | 39.4 | 1.086x |
| `hybrid` | 9/9 (100.0%) | 5/5 (100.0%) | 4/4 (100.0%) | 0.0% | 225.1 | 26.0 | 1.000x |
| `hybrid_matched` | 9/9 (100.0%) | 5/5 (100.0%) | 4/4 (100.0%) | 0.0% | 410.3 | 43.9 | 1.391x |
| `adaptive` | 9/9 (100.0%) | 5/5 (100.0%) | 4/4 (100.0%) | 20.0% | 120.8 | 56.0 | 0.877x |
| `adaptive_no_planner` | 9/9 (100.0%) | 5/5 (100.0%) | 4/4 (100.0%) | 20.0% | 120.8 | 69.8 | 0.788x |
| `deep` | 9/9 (100.0%) | 5/5 (100.0%) | 4/4 (100.0%) | 100.0% | 412.8 | 100.6 | 1.483x |

Paired bootstrap 95% CIs (5,000 resamples): `adaptive` holds 9/9 (100.0%) while cutting `141.0` tokens vs `dense` (`[-200.3, -52.6]`), `289.5` tokens vs `hybrid_matched` (`[-441.1, -137.7]`), and `292.0` tokens vs `deep` (`[-441.3, -141.2]`) at `0.877x` hybrid projected cost.

### 4. Real-World Public SEC Filings Suite (FinanceBench 20-PDF / 2,954-Page Stress Test)

Reproduce locally with `python scripts/setup_financebench.py` (downloads 20 public `patronus-ai/financebench` SEC 10-K, 10-Q, 8-K, and earnings filings totaling 2,954 pages into gitignored `.rag/financebench/pdfs/`, including same-company multi-year and multi-form distractors across 3M, Amcor, Best Buy, Johnson & Johnson, and Pfizer; indexed into 15,415 nodes / 22.58 MB float32 vectors in `.rag/financebench/fb20.sqlite3`). Document Card routing achieves **70/72 (97.2%) top-1**, **71/72 (98.6%) top-3**, and **54/54 (100.0%) pinning precision** (zero bad pins).

#### 4a. Full 72-Question Offline Retrieval and Routing (`eval/financebench_20_all.jsonl`)

From `eval/results_financebench_offline/report.md` (15,415 vectors, `BAAI/bge-small-en-v1.5`, config SHA `c693c90d686d7843`):

| Mode | Evidence recall | Complete coverage | `metrics-generated` | `domain-relevant` | `novel-generated` | Escalation rate | Mean packed tok | Warm p50 ms | Warm p95 ms | Projected cost ratio vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.306 | 21/72 (29.2%) | 0/5 (0.0%) | 8/40 (20.0%) | 13/27 (48.1%) | 0.0% | 2296.7 | 311.1 | 825.3 | 1.023x |
| `hybrid` | 0.521 | 36/72 (50.0%) | 1/5 (20.0%) | 19/40 (47.5%) | 16/27 (59.3%) | 0.0% | 2165.8 | 159.5 | 313.2 | 1.000x |
| `adaptive` | 0.590 | 39/72 (54.2%) | 3/5 (60.0%) | 20/40 (50.0%) | 16/27 (59.3%) | 61.1% | 3302.9 | 299.4 | 628.9 | 1.399x |

Paired bootstrap 95% CIs (5,000 resamples): `adaptive` beats `dense` by `+25.0` percentage points in complete coverage (`[+12.5%, +37.5%]`, 22 won / 4 lost / 46 tied) and `+28.5` percentage points in evidence recall (`[+16.0%, +40.3%]`, 27 won / 4 lost / 41 tied), and improves over the SEC-hardened `hybrid` baseline by `+6.9` percentage points in evidence recall (`[+0.0%, +14.6%]`, 10 won / 2 lost / 60 tied) at `1.399x` hybrid projected cost and `299.4 ms` warm p50 latency.

#### 4b. Live Recorded-Cassette Benchmarks (`eval/financebench_20_live30.jsonl`, N = 25 stratified)

Primary live run with **Claude Haiku 5.5** (`claude-haiku-5-5`, Anthropic Messages API with ephemeral system-prefix prompt caching and `output_config.effort = "low"`, from `eval/results_financebench_haiku55/report.md`: 74 unique HTTP calls, 393,317 input tokens with 43,873 cached = 11.15% KV-cache hit rate, 81,268 output tokens; exact billed spend `$0.7602` for the recorded cassette / `$0.8101` including 4 smoke calls, inside the `$1.50` cap):

| Mode (`claude-haiku-5-5`) | Evidence recall | Complete coverage | Live supported accuracy | Citation validity | False answers | Mean live USD | Cost per correct USD | Live cost ratio vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.240 | 6/25 (24.0%) | 5/25 (20.0%) | 100.0% | 0.0% | $0.008222 | $0.0411 | 0.857x |
| `hybrid` | 0.580 | 13/25 (52.0%) | 12/25 (48.0%) | 100.0% | 0.0% | $0.009590 | $0.0200 | 1.000x |
| `adaptive` | 0.680 | 15/25 (60.0%) | 14/25 (56.0%) | 100.0% | 0.0% | $0.013219 | $0.0236 | 1.378x |

Paired bootstrap 95% CIs (5,000 resamples) with `claude-haiku-5-5`: `adaptive` beats `dense` by `+36.0` percentage points in complete coverage (`[+12.0%, +60.0%]`, 11 won / 2 lost / 12 tied) and **`+36.0` percentage points in live supported accuracy (`[+20.0%, +56.0%]`, 9 won / 0 lost / 16 tied)** while cutting cost per correct supported answer by 42.6% (`$0.0236` vs `$0.0411`). Against SEC-hardened `hybrid`, `adaptive` adds `+8.0` percentage points in live supported accuracy (3 fixed / 1 regressed / 21 tied) at `1.378x` hybrid live USD (inside the 1.5x target), converting 14 of 15 covered filings (93.3%) into verified verbatim-cited answers with 100.0% citation validity and 0.0% false answers.

Secondary budget comparison with **OpenAI `gpt-4o-mini`** (`gpt-4o-mini-2024-07-18`, from `eval/results_financebench_live/report.md`: 70 calls, `$0.0411` final cassette / `$0.0798` combined): `dense` 5/25 (20.0%, `$0.000517/q`), `hybrid` 6/25 (24.0%, `$0.000517/q`), `adaptive` 7/25 (28.0%, `$0.000746/q`, `1.443x` hybrid live USD, 100.0% citation validity). Switching the answer model from `gpt-4o-mini` to `claude-haiku-5-5` doubled `adaptive` live supported accuracy on identical 200-to-500-page SEC filings (`28.0%` to `56.0%`).

Replay the exact recorded live `claude-haiku-5-5` run offline at `$0` with no API key (`94` cassette hits, `0` misses):

```bash
RAG_LLM_PROVIDER=anthropic RAG_LLM_MODEL=claude-haiku-5-5 RAG_PLANNER_MODEL=claude-haiku-5-5 \
  rag eval --dataset ./eval/financebench_20_live30.jsonl \
  --db ./.rag/financebench/fb20.sqlite3 \
  --modes dense,hybrid,adaptive \
  --replay-cassettes ./eval/results_financebench_haiku55/live.cassette.jsonl \
  --out ./eval/results_financebench_replay
```
