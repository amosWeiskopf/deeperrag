# deeperrag

Cost-bounded, adaptive hierarchical RAG engine running in a single local Python process.

Ordinary questions take the fast hybrid path with minimal packed context. When initial passages miss a required fact, forward cross-reference, backward amendment, defined term, table unit/footnote, or conflicting clause, the engine traverses the stored document tree and link graph within strict pre-dispatch token, round, node-read, deadline, and dollar caps, then generates the final answer once with verified verbatim citations.

## Architecture Overview

`src/deeperrag/` separates responsibilities across focused, framework-free modules:

- `config.py` loads typed TOML configuration, pricing tables, environment overrides, and canonical config SHA-256 hashes.
- `tokens.py` provides a unified `tiktoken` (`cl100k_base`) BPE token counter shared by chunking, packing, and budget checks.
- `ingest/` parses layout/table-aware PDFs (`pymupdf`, with image-only scan detection, header/footer stripping, and cross-page stitching), Markdown, and plain text; builds the `document > section > subsection > table > leaf` tree; enriches leaf search text without altering verbatim spans; and extracts forward cross-references, backward `overrides_or_amends` links, and a defined-terms registry.
- `store.py` persists documents, tree nodes, verbatim spans, links, definitions, multi-column weighted SQLite FTS5 rows, and normalized `float32` vector blobs inside single ACID transactions, loaded into a contiguous NumPy cosine index (`VectorIndex` protocol).
- `retrieval.py` runs pre-filtered dense and weighted BM25 channels fused with RRF (`k = 60`), optional reranking, and slot-first value-of-information context packing with elastic fast-path sizing.
- `routing.py` builds a deterministic query requirement graph, checks local sentence/table-row co-binding, and classifies gaps into six orthogonal types (`MISSING_SLOT`, `UNRESOLVED_REFERENCE`, `MISSING_DEFINITION`, `INCOMPLETE_TABLE_OR_BOUNDARY`, `CONFLICTING_EVIDENCE`, `UNCERTAIN_RANKING`).
- `traversal.py` exposes compact scope-enforced operations (`search_nodes`, `get_parent`, `get_children`, `get_neighbors`, `follow_references`, `lookup_definitions`, `read_spans`), executes priority deterministic traversal with cycle guards, and optionally invokes one bounded planner call protected against prompt injection.
- `budget.py` enforces pre-dispatch token, call, round, node-read, deadline, and USD caps, reserving final-answer headroom before permitting any planner call.
- `grounding.py` builds prompt-cache-friendly static-prefix messages with escaped `<source_span>` tags, executes deterministic `Decimal` unit-aware arithmetic (distinguishing `pct_change` from `percentage_points`), and runs anti-laundering citation and claim validation.
- `engine.py`, `eval/`, and `cli.py` coordinate all six retrieval modes (`dense`, `hybrid`, `hybrid_matched`, `adaptive`, `adaptive_no_planner`, `deep`), honest benchmarking, and the `rag` CLI.

## Installation and First-Run Model Cache

Requires Python 3.11+ and `uv` (or `pip`).

```bash
uv sync --extra dev
```

When working inside a WSL2 `/mnt/*` NTFS mount where symlinks inside `.venv` are disallowed, place the virtual environment on native Linux storage while keeping `uv.lock` in the repo:

```bash
UV_PROJECT_ENVIRONMENT=~/.cache/deeperrag/venv uv sync --extra dev --python 3.12
export PATH="$HOME/.cache/deeperrag/venv/bin:$PATH"
```

The first `rag ingest` or `rag ask` downloads the ONNX CPU embedding weights for `BAAI/bge-small-en-v1.5` (about 67 MB) once and caches them under `~/.cache/deeperrag/models`. Subsequent runs and tests execute fully offline with zero paid API keys.

## Quickstart Commands (Verified from a Clean Index)

```bash
# Ingest the unit fixture corpus (PDFs, Markdown, plain text)
rag ingest ./fixtures

# Inspect index health, vector RAM, link counts, and scanned-page extraction warnings
rag status

# Query in adaptive mode with full routing and traversal trace
rag ask "How long are Enterprise logs kept?" --mode adaptive --trace

# Query in flat hybrid mode with structured JSON output
rag ask "How long are Standard logs kept?" --mode hybrid --json

# Inspect any stored tree node, its children, and its outgoing/incoming links
rag inspect <node_id>

# Delete a document and atomically invalidate its spans, FTS rows, links, and vectors
rag delete <doc_id_or_path>

# Run the automated test suite (19 tests covering routing, tables, math, security, budgets, eval split)
pytest -q
```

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

# Native Anthropic Messages API (uses ephemeral system prefix prompt caching)
export ANTHROPIC_API_KEY="your-key"
export RAG_LLM_PROVIDER="anthropic"
export RAG_LLM_MODEL="claude-3-5-haiku-latest"
rag ask "How long are Enterprise logs kept?" --mode adaptive --max-cost-usd 0.05
```

## Running the Benchmark Harness

The repository ships a reproducible 6-family, 213-leaf benchmark corpus (`eval/corpus/`), disjoint development (`eval/dev.jsonl`, 18 questions, 2 families) and held-out (`eval/heldout.jsonl`, 36 questions, 4 separate families) datasets, and frozen thresholds (`eval/frozen_config.toml`). Flat top-8 covers 3.76% of corpus leaves.

```bash
# Rebuild benchmark corpus and datasets if desired
python -m deeperrag.eval.corpus_builder

# Ingest benchmark corpus into a dedicated SQLite index
rag ingest ./eval/corpus --db ./.rag/benchmark.sqlite3 --rebuild

# Run offline retrieval, routing, packing, and cold/warm latency benchmark across all 6 modes
rag eval --dataset ./eval/heldout.jsonl \
  --config ./eval/frozen_config.toml \
  --db ./.rag/benchmark.sqlite3 \
  --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep \
  --out ./eval/results
```

Remote live-model benchmarking requires an explicit positive spend ceiling via `RAG_EVAL_MAX_USD` (defaults to `0.0`) or `--max-eval-usd`:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 \
  rag eval --dataset ./eval/heldout.jsonl \
  --config ./eval/frozen_config.toml \
  --db ./.rag/benchmark.sqlite3 \
  --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep \
  --out ./eval/results_live
```

## Budget Tuning Guide

All caps live under `[budget]` in `config.example.toml` and `eval/frozen_config.toml`:

- `fast_context_tokens` (default `3000`) and `retrieval.elastic_fast_pack` (`true`) control fast-path input volume. Keeping `elastic_fast_pack = true` trims direct lookups to the minimal sufficient span envelope (often 60 to 250 tokens), lowering mean fast-path cost while the post-pack recheck protects against dropping needed spans.
- `expanded_context_tokens` (default `6000`), `max_rounds` (`2`), and `max_additional_node_reads` (`12`) bound worst-case traversal depth and prompt growth on multi-hop questions.
- `planner_max_calls` (`1`), `planner_max_input_tokens` (`800`), `planner_max_output_tokens` (`128`), and `models.planner_model` cap fallback planning. Setting `traversal.planner_enabled = false` (or using `adaptive_no_planner`) removes planner latency and spend completely when deterministic graph links already cover your corpus.
- `total_generation_input_tokens` (`8000`), `answer_max_output_tokens` (`512`), `deadline_seconds` (`30.0`), and `max_cost_usd` enforce hard pre-dispatch safety ceilings. Under a hard dollar ceiling, any unpriced model is declined rather than assumed free.

## Vector Scaling Limits

Exact in-memory `float32` cosine search (`NumpyVectorIndex`) holds 384-dimensional vectors in contiguous RAM at 1.5 KB per vector (0.65 MB for the 440 benchmark vectors, 150 MB at 100,000 vectors with roughly 10 ms CPU dot-product latency). Above roughly 250,000 to 500,000 vectors, implement an ANN backend against the `VectorIndex` protocol in `src/deeperrag/store.py`.

## Latest Held-Out Benchmark Snapshot (Offline Retrieval and Routing)

From `eval/results/report.md` (`N = 36` held-out questions across 4 disjoint families, 213 leaf spans, `BAAI/bge-small-en-v1.5`, frozen config `867cc83917e17a41`; live LLM accuracy and spend remain `unmeasured_offline`):

| Mode | Complete coverage | Hard coverage | Escalation rate | Mean packed tok | Warm p95 ms | Cold p95 ms | Projected cost ratio vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 31/33 (93.9%) | 20/22 (90.9%) | 0.0% | 1069.4 | 102.2 | 89.7 | 1.141x |
| `hybrid` | 33/33 (100.0%) | 22/22 (100.0%) | 0.0% | 826.0 | 102.7 | 69.9 | 1.000x |
| `hybrid_matched` | 33/33 (100.0%) | 22/22 (100.0%) | 0.0% | 1930.3 | 124.6 | 87.5 | 1.757x |
| `adaptive` | 33/33 (100.0%) | 22/22 (100.0%) | 22.2% | 709.9 | 144.1 | 88.8 | 0.931x |
| `adaptive_no_planner` | 33/33 (100.0%) | 22/22 (100.0%) | 22.2% | 703.5 | 114.3 | 86.5 | 0.848x |
| `deep` | 33/33 (100.0%) | 22/22 (100.0%) | 100.0% | 1844.9 | 151.8 | 102.4 | 1.779x |
