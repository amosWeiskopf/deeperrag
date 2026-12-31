# deeperrag

Cost-bounded, adaptive hierarchical RAG engine and local context compiler running in a single Python process.

Ordinary questions take the fast hybrid path with minimal packed context. When initial passages miss a required fact, forward cross-reference, backward amendment, defined term, table unit or footnote, conflicting clause, or cross-document bridging clue, the engine traverses the stored document tree and link graph within strict pre-dispatch token, round, node-read, deadline, and dollar caps, then generates the final answer once with verified verbatim citations and PDF bounding boxes.

## Architecture Overview

`src/deeperrag/` separates responsibilities across focused, framework-free modules:

- `config.py` loads typed TOML configuration, pricing tables, environment overrides, and canonical config SHA-256 hashes.
- `tokens.py` provides a unified `tiktoken` (`cl100k_base`) BPE token counter shared by chunking, packing, and budget checks.
- `cards.py` builds compact Document Cards (title, filename words, top headings, cover text, covered years) and runs IDF-weighted rare-name and year routing across multi-document corpora (`auto` hard-pins when both a rare name and year match uniquely, otherwise soft-boosts top documents).
- `ingest/` parses layout-aware PDFs (`pymupdf`, with image-only scan detection, header/footer stripping, cross-page stitching, ruled table extraction, borderless whitespace-aligned SEC table detection in `pdf_tables.py`, row-level table indexing, and PDF bounding-box provenance), Markdown, and plain text; builds the `document > section > subsection > table > leaf` tree; enriches leaf search text without altering verbatim spans; and extracts forward cross-references, backward `overrides_or_amends` links, and a defined-terms registry.
- `store.py` (schema v2 with automatic v1 migration) persists documents, document cards (`cards_fts`), tree nodes, verbatim spans with `bbox_json`, links, definitions, multi-column weighted SQLite FTS5 rows (`nodes_fts`), append-only `audit_log` entries, and normalized `float32` vector blobs inside single ACID transactions, loaded into a contiguous NumPy cosine index (`VectorIndex` protocol).
- `retrieval.py` runs Document Card routing, pre-filtered dense and weighted BM25 channels fused with RRF (`k = 60`), optional reranking, and slot-first value-of-information context packing with calculation table preference and elastic fast-path sizing.
- `routing.py` builds a deterministic query requirement graph, checks local sentence and table-row co-binding, detects entity-anchored cross-document bridging clues (`clues.py`), and classifies gaps into six orthogonal types (`MISSING_SLOT`, `UNRESOLVED_REFERENCE`, `MISSING_DEFINITION`, `INCOMPLETE_TABLE_OR_BOUNDARY`, `CONFLICTING_EVIDENCE`, `UNCERTAIN_RANKING`).
- `traversal.py` exposes compact scope-enforced operations (`search_nodes`, `get_parent`, `get_children`, `get_neighbors`, `follow_references`, `lookup_definitions`, `read_spans`), executes priority deterministic traversal with cycle guards and 2-hop/3-hop cross-document clue chaining, and optionally invokes one bounded planner call protected against prompt injection.
- `budget.py` enforces pre-dispatch token, call, round, node-read, deadline, and USD caps, reserving final-answer headroom before permitting any planner call.
- `grounding.py` builds prompt-cache-friendly static-prefix messages with escaped `<source_span>` tags, executes deterministic `Decimal` unit-aware arithmetic (distinguishing `pct_change` from `percentage_points`), and runs anti-laundering citation validation returning `(char_start, char_end)` offsets and PDF `bbox` coordinates.
- `mcp_server.py` exposes 9 read-only JSON-RPC 2.0 stdio MCP tools (`list_documents`, `find_documents`, `outline`, `search`, `follow_references`, `lookup_definitions`, `get_table`, `cite`, `context_pack`) with append-only audit logging.
- `providers/cassettes.py` records real chat completions to JSONL cassettes and replays them offline at zero dollar cost for reproducible benchmarking.
- `engine.py`, `eval/`, and `cli.py` coordinate all six retrieval modes (`dense`, `hybrid`, `hybrid_matched`, `adaptive`, `adaptive_no_planner`, `deep`), the zero-LLM Context Compiler (`compile_context`), honest benchmarking with paired bootstrap 95% confidence intervals, and the `rag` CLI.

## Installation and First-Run Model Cache

Requires Python 3.11+ and `uv` (or `pip`).

```bash
uv sync --extra dev
```

The first `rag ingest`, `rag ask`, or `rag context` downloads the ONNX CPU embedding weights for `BAAI/bge-small-en-v1.5` (about 67 MB) once and caches them under `~/.cache/deeperrag/models`. Subsequent runs and tests execute fully offline with zero paid API keys.

## Quickstart Commands (Verified from a Clean Index)

```bash
# Ingest the unit fixture corpus (PDFs, Markdown, plain text)
rag ingest ./fixtures

# Inspect index health, vector RAM, link counts, and scanned-page extraction warnings
rag status

# Rank candidate documents via Document Cards (rare names, years, BM25)
rag find-docs "Northwind Financial 2025"

# Compile a cited, deduplicated, token-budgeted context pack with zero answer LLM calls
rag context "How long are Enterprise logs kept?" --budget 1200 --mode adaptive

# Query in adaptive mode with full routing, card-routing, and traversal trace
rag ask "How long are Enterprise logs kept?" --mode adaptive --trace

# Query in flat hybrid mode with structured JSON output
rag ask "How long are Standard logs kept?" --mode hybrid --json

# Inspect any stored tree node, its children, and its outgoing/incoming links
rag inspect <node_id>

# View the append-only read and MCP audit log
rag audit --limit 20

# Start the read-only local stdio MCP server for coding agents
rag serve-mcp --db ./.rag/index.sqlite3

# Delete a document and atomically invalidate its spans, cards, FTS rows, links, and vectors
rag delete <doc_id_or_path>

# Run the automated test suite (25 tests covering routing, borderless tables, cards, clue chains, MCP, cassettes)
pytest -q
```

## Connecting Coding Agents via MCP

Register `rag serve-mcp` in Claude Code, Cursor, or any stdio MCP client to grant read-only cited access to your local SQLite index:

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

# Native Anthropic Messages API (uses ephemeral system prefix prompt caching)
export ANTHROPIC_API_KEY="your-key"
export RAG_LLM_PROVIDER="anthropic"
export RAG_LLM_MODEL="claude-3-5-haiku-latest"
rag ask "How long are Enterprise logs kept?" --mode adaptive --max-cost-usd 0.05
```

## Running the Benchmark Harness and Replay Cassettes

The repository ships two reproducible offline benchmark suites:

1. `eval/corpus/` + `eval/heldout.jsonl` (6 disjoint document families: 2 dev, 4 held-out; 219 leaf spans; 36 held-out questions; frozen thresholds in `eval/frozen_config.toml`).
2. `eval/wave1_corpus/` + `eval/wave1_hard.jsonl` (6 borderless zero-ruling SEC 10-K PDFs across 3 companies and 2 years, 9 cross-document multi-hop operations files, and 18 competing historical postmortem/vendor/rollback/audit archives; 142 leaf spans; 14 hard questions).

```bash
# Run frozen held-out benchmark across all 6 modes (with 5,000-resample paired bootstrap 95% CIs)
rag ingest ./eval/corpus --db ./.rag/benchmark.sqlite3 --rebuild
rag eval --dataset ./eval/heldout.jsonl \
  --config ./eval/frozen_config.toml \
  --db ./.rag/benchmark.sqlite3 \
  --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep \
  --out ./eval/results

# Run Wave 1 hard multi-doc and borderless-PDF benchmark
python -m deeperrag.eval.wave1_benchmark
rag ingest ./eval/wave1_corpus --db ./.rag/wave1_bench.sqlite3 --rebuild
rag eval --dataset ./eval/wave1_hard.jsonl \
  --db ./.rag/wave1_bench.sqlite3 \
  --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep \
  --out ./eval/results_wave1
```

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

## Budget Tuning Guide

All caps live under `[budget]` in `config.example.toml` and `eval/frozen_config.toml`:

- `fast_context_tokens` (default `3000`) and `retrieval.elastic_fast_pack` (`true`) control fast-path input volume. Keeping `elastic_fast_pack = true` trims direct lookups to the minimal sufficient span envelope while the post-pack recheck protects against dropping needed spans.
- `expanded_context_tokens` (default `6000`), `max_rounds` (`2`), and `max_additional_node_reads` (`12`) bound worst-case traversal depth and prompt growth on multi-hop questions.
- `planner_max_calls` (`1`), `planner_max_input_tokens` (`800`), `planner_max_output_tokens` (`128`), and `models.planner_model` cap fallback planning. Setting `traversal.planner_enabled = false` (or using `adaptive_no_planner`) removes planner latency and spend completely when deterministic graph links and clue chaining already cover your corpus.
- `total_generation_input_tokens` (`8000`), `answer_max_output_tokens` (`512`), `deadline_seconds` (`30.0`), and `max_cost_usd` enforce hard pre-dispatch safety ceilings. Under a hard dollar ceiling, any unpriced model is declined rather than assumed free.

## Vector Scaling Limits

Exact in-memory `float32` cosine search (`NumpyVectorIndex`) holds 384-dimensional vectors in contiguous RAM at 1.5 KB per vector (0.65 MB for 446 benchmark vectors, 150 MB at 100,000 vectors with roughly 10 ms CPU dot-product latency). Above roughly 250,000 to 500,000 vectors, implement an ANN backend against the `VectorIndex` protocol in `src/deeperrag/store.py`.

## Latest Benchmark Snapshots (Offline Retrieval and Routing)

Live LLM QA accuracy and live API spend remain `unmeasured_offline` until run with an authorized live model.

### 1. Frozen Held-Out Suite (`eval/heldout.jsonl`, N = 36, 4 disjoint families)

From `eval/results/report.md` (schema v2, 219 leaf spans, `BAAI/bge-small-en-v1.5`, config SHA `284684e59aa88e6b`):

| Mode | Complete coverage | Hard coverage | Escalation rate | Mean packed tok | Warm p95 ms | Projected cost ratio vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 31/33 (93.9%) | 20/22 (90.9%) | 0.0% | 1047.1 | 86.5 | 1.082x |
| `hybrid` | 33/33 (100.0%) | 22/22 (100.0%) | 0.0% | 871.4 | 83.5 | 1.000x |
| `hybrid_matched` | 33/33 (100.0%) | 22/22 (100.0%) | 0.0% | 1927.8 | 108.2 | 1.680x |
| `adaptive` | 33/33 (100.0%) | 22/22 (100.0%) | 25.0% | 688.9 | 135.8 | 0.851x |
| `adaptive_no_planner` | 33/33 (100.0%) | 22/22 (100.0%) | 25.0% | 688.9 | 133.6 | 0.827x |
| `deep` | 33/33 (100.0%) | 22/22 (100.0%) | 100.0% | 1799.9 | 178.1 | 1.653x |

Paired bootstrap 95% CIs (5,000 resamples): `adaptive` saves `1,238.9` tokens vs `hybrid_matched` (`[-1519.2, -963.7]`) and `1,111.0` tokens vs `deep` (`[-1411.7, -814.7]`) while holding 33/33 (100.0%) coverage at `0.851x` hybrid projected cost (improved from `0.931x` and `709.9` tokens pre-Wave 1).

### 2. Wave 1 Hard Multi-Doc and Borderless-PDF Suite (`eval/wave1_hard.jsonl`, N = 14)

From `eval/results_wave1/report.md` (6 borderless zero-ruling SEC 10-K PDFs + 3 multi-hop operational clue chains + 18 competing historical ops archives, 142 leaf spans):

| Mode | Complete coverage | Borderless tables | Multi-doc routing | Clue-chain multi-hop | Mean packed tok | Warm p95 ms | Projected cost ratio vs `hybrid` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 7/12 (58.3%) | 3/3 (100.0%) | 3/3 (100.0%) | 1/6 (16.7%) | 350.3 | 46.3 | 0.968x |
| `hybrid` | 6/12 (50.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 0/6 (0.0%) | 347.3 | 49.9 | 1.000x |
| `hybrid_matched` | 8/12 (66.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 2/6 (33.3%) | 592.6 | 60.0 | 1.311x |
| `adaptive` | 11/12 (91.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 5/6 (83.3%) | 350.9 | 91.3 | 1.043x |
| `adaptive_no_planner` | 11/12 (91.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 5/6 (83.3%) | 350.9 | 95.2 | 1.043x |
| `deep` | 10/12 (83.3%) | 3/3 (100.0%) | 3/3 (100.0%) | 4/6 (66.7%) | 597.1 | 97.9 | 1.315x |

Paired bootstrap 95% CIs (5,000 resamples): `adaptive` beats `hybrid` by `+41.7` percentage points (`[+16.7%, +66.7%]`, 5 won / 0 lost / 7 tied) and beats `dense` by `+33.3` percentage points (`[+8.3%, +58.3%]`, 4 won / 0 lost / 8 tied) at `1.043x` hybrid projected cost and zero planner calls, while saving `241.7` tokens vs `hybrid_matched` (`[-414.2, -86.2]`) and `246.3` tokens vs `deep` (`[-411.9, -92.6]`).
