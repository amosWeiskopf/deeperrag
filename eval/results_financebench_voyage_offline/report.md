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
| `dense` | 72 | 0.514 | 35/72 (48.6%) | 35/72 (48.6%) | 0/72 (0.0%) | 0 (0.0%) | 1926.7 | 475.7 | 706.1 | 1089.7 |
| `hybrid` | 72 | 0.681 | 46/72 (63.9%) | 46/72 (63.9%) | 0/72 (0.0%) | 0 (0.0%) | 2198.6 | 530.9 | 690.0 | 643.7 |
| `adaptive` | 72 | 0.854 | 61/72 (84.7%) | 61/72 (84.7%) | 67/72 (93.1%) | 0 (0.0%) | 4943.6 | 1043.3 | 1630.6 | 1706.5 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `adaptive` |
|---|---:|---:|---:|
| `domain-relevant` | 15/40 (37.5%) | 25/40 (62.5%) | 35/40 (87.5%) |
| `metrics-generated` | 2/5 (40.0%) | 3/5 (60.0%) | 5/5 (100.0%) |
| `novel-generated` | 18/27 (66.7%) | 18/27 (66.7%) | 21/27 (77.8%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 23, packing_drop: 17, retrieval_miss: 20 |
| `hybrid` | false_abstention: 33, packing_drop: 9, retrieval_miss: 17 |
| `adaptive` | false_abstention: 40, packing_drop: 5, traversal_stall: 6 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **15**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **46**
- Both missed: **11**
- Missed escalations: **2**
- Wasted escalations: **52**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.874x** (within 1.5x target: `False`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.0`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.4404`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.3611 | [+0.2361, +0.4861] | 28 / 2 / 42 |
| `adaptive_vs_dense` | `evidence_recall` | +0.3403 | [+0.2153, +0.4653] | 29 / 3 / 40 |
| `adaptive_vs_dense` | `packed_tokens` | +3016.8889 | [+2772.3524, +3246.7708] | 71 / 0 / 1 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.2083 | [+0.1250, +0.3056] | 15 / 0 / 57 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.1736 | [+0.0972, +0.2569] | 15 / 0 / 57 |
| `adaptive_vs_hybrid` | `packed_tokens` | +2744.9722 | [+2504.3663, +2975.5872] | 67 / 1 / 4 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000510 | $0.000510 | $0.000000 | $0.000510 |
| `hybrid` | `gpt-4o-mini` | $0.000546 | $0.000546 | $0.000000 | $0.000546 |
| `adaptive` | `gpt-4o-mini` | $0.001023 | $0.000635 | $0.001052 | $0.001023 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./eval/financebench_20_all.jsonl --db .rag/financebench/fb20_voyage_r2.sqlite3 --modes dense,hybrid,adaptive
```
