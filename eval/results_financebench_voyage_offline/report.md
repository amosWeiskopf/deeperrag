# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `voyage-finance-2`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `3d26b5782e2a11cb`
- Dataset SHA-256: `02c2ab7528d02f94`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 72 | 0.514 | 35/72 (48.6%) | 35/72 (48.6%) | 0/72 (0.0%) | 0 (0.0%) | 1915.6 | 373.9 | 488.8 | 539.4 |
| `hybrid` | 72 | 0.660 | 44/72 (61.1%) | 44/72 (61.1%) | 0/72 (0.0%) | 0 (0.0%) | 2244.8 | 410.9 | 508.8 | 536.9 |
| `adaptive` | 72 | 0.826 | 58/72 (80.6%) | 58/72 (80.6%) | 59/72 (81.9%) | 0 (0.0%) | 4339.3 | 572.3 | 1709.5 | 1074.1 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `adaptive` |
|---|---:|---:|---:|
| `domain-relevant` | 14/40 (35.0%) | 23/40 (57.5%) | 35/40 (87.5%) |
| `metrics-generated` | 2/5 (40.0%) | 3/5 (60.0%) | 4/5 (80.0%) |
| `novel-generated` | 19/27 (70.4%) | 18/27 (66.7%) | 19/27 (70.4%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 22, packing_drop: 17, retrieval_miss: 20 |
| `hybrid` | false_abstention: 30, packing_drop: 12, retrieval_miss: 16 |
| `adaptive` | false_abstention: 39, packing_drop: 8, traversal_stall: 6 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **15**
- Regressed (hybrid hit, adaptive miss): **1**
- Both hit: **43**
- Both missed: **13**
- Missed escalations: **3**
- Wasted escalations: **44**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.68x** (within 1.5x target: `False`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.0`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.5306`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.3194 | [+0.1806, +0.4444] | 27 / 4 / 41 |
| `adaptive_vs_dense` | `evidence_recall` | +0.3125 | [+0.1806, +0.4375] | 29 / 4 / 39 |
| `adaptive_vs_dense` | `packed_tokens` | +2423.7083 | [+2139.3611, +2692.8628] | 68 / 4 / 0 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.1944 | [+0.0972, +0.2917] | 15 / 1 / 56 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.1667 | [+0.0764, +0.2569] | 15 / 1 / 56 |
| `adaptive_vs_hybrid` | `packed_tokens` | +2094.4583 | [+1817.3177, +2355.3892] | 60 / 5 / 7 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000500 | $0.000500 | $0.000000 | $0.000500 |
| `hybrid` | `gpt-4o-mini` | $0.000551 | $0.000551 | $0.000000 | $0.000551 |
| `adaptive` | `gpt-4o-mini` | $0.000925 | $0.000645 | $0.000987 | $0.000925 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./eval/financebench_20_all.jsonl --db .rag/financebench/fb20_voyage_fresh.sqlite3 --modes dense,hybrid,adaptive
```
