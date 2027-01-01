# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `2411850aaf876b01`
- Dataset SHA-256: `02c2ab7528d02f94`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 72 | 0.229 | 15/72 (20.8%) | 15/72 (20.8%) | 0/72 (0.0%) | 0 (0.0%) | 2359.3 | 185.8 | 248.1 | 309.9 |
| `hybrid` | 72 | 0.604 | 40/72 (55.6%) | 40/72 (55.6%) | 0/72 (0.0%) | 0 (0.0%) | 2395.6 | 195.4 | 298.9 | 241.7 |
| `adaptive` | 72 | 0.792 | 56/72 (77.8%) | 56/72 (77.8%) | 61/72 (84.7%) | 0 (0.0%) | 4696.4 | 356.2 | 569.2 | 656.1 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `adaptive` |
|---|---:|---:|---:|
| `domain-relevant` | 6/40 (15.0%) | 22/40 (55.0%) | 34/40 (85.0%) |
| `metrics-generated` | 0/5 (0.0%) | 2/5 (40.0%) | 4/5 (80.0%) |
| `novel-generated` | 9/27 (33.3%) | 16/27 (59.3%) | 18/27 (66.7%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 6, packing_drop: 17, retrieval_miss: 40 |
| `hybrid` | false_abstention: 26, packing_drop: 6, retrieval_miss: 26 |
| `adaptive` | false_abstention: 37, missed_escalation: 2, packing_drop: 4, traversal_stall: 10 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **18**
- Regressed (hybrid hit, adaptive miss): **2**
- Both hit: **38**
- Both missed: **14**
- Missed escalations: **2**
- Wasted escalations: **43**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.72x** (within 1.5x target: `False`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.0`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.5065`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.5694 | [+0.4444, +0.6944] | 42 / 1 / 29 |
| `adaptive_vs_dense` | `evidence_recall` | +0.5625 | [+0.4375, +0.6806] | 43 / 1 / 28 |
| `adaptive_vs_dense` | `packed_tokens` | +2337.0833 | [+2031.7080, +2625.8292] | 68 / 4 / 0 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.2222 | [+0.1111, +0.3333] | 18 / 2 / 52 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.1875 | [+0.0833, +0.2917] | 18 / 2 / 52 |
| `adaptive_vs_hybrid` | `packed_tokens` | +2300.7778 | [+2024.8885, +2554.1844] | 63 / 2 / 7 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000552 | $0.000552 | $0.000000 | $0.000552 |
| `hybrid` | `gpt-4o-mini` | $0.000575 | $0.000575 | $0.000000 | $0.000575 |
| `adaptive` | `gpt-4o-mini` | $0.000989 | $0.000674 | $0.001045 | $0.000989 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./eval/financebench_20_all.jsonl --db .rag/financebench/fb20_fresh.sqlite3 --modes dense,hybrid,adaptive
```
