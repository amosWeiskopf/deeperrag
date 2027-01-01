# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `voyage-finance-2`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `6bcf6319d1bde8ec`
- Dataset SHA-256: `b8c56c09c9736fc8`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 72 | 0.528 | 36/72 (50.0%) | 36/72 (50.0%) | 0/72 (0.0%) | 0 (0.0%) | 1904.9 | 399.0 | 641.9 | 967.8 |
| `hybrid` | 72 | 0.562 | 39/72 (54.2%) | 39/72 (54.2%) | 0/72 (0.0%) | 0 (0.0%) | 2055.9 | 417.9 | 513.2 | 950.1 |
| `adaptive` | 72 | 0.694 | 48/72 (66.7%) | 48/72 (66.7%) | 47/72 (65.3%) | 0 (0.0%) | 3210.3 | 548.1 | 1352.1 | 1280.2 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `adaptive` |
|---|---:|---:|---:|
| `domain-relevant` | 17/40 (42.5%) | 20/40 (50.0%) | 24/40 (60.0%) |
| `metrics-generated` | 0/5 (0.0%) | 1/5 (20.0%) | 3/5 (60.0%) |
| `novel-generated` | 19/27 (70.4%) | 18/27 (66.7%) | 21/27 (77.8%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 23, packing_drop: 15, retrieval_miss: 21 |
| `hybrid` | false_abstention: 23, packing_drop: 17, retrieval_miss: 16 |
| `adaptive` | false_abstention: 31, missed_escalation: 6, packing_drop: 11, traversal_stall: 7 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **9**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **39**
- Both missed: **24**
- Missed escalations: **8**
- Wasted escalations: **38**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.428x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.0`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.7771`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.1667 | [+0.0556, +0.2917] | 16 / 4 / 52 |
| `adaptive_vs_dense` | `evidence_recall` | +0.1667 | [+0.0486, +0.2847] | 19 / 6 / 47 |
| `adaptive_vs_dense` | `packed_tokens` | +1305.4028 | [+1000.0389, +1633.2656] | 59 / 13 / 0 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.1250 | [+0.0556, +0.2083] | 9 / 0 / 63 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.1319 | [+0.0625, +0.2083] | 11 / 0 / 61 |
| `adaptive_vs_hybrid` | `packed_tokens` | +1154.3750 | [+911.2194, +1411.5469] | 50 / 7 / 15 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000479 | $0.000479 | $0.000000 | $0.000479 |
| `hybrid` | `gpt-4o-mini` | $0.000499 | $0.000499 | $0.000000 | $0.000499 |
| `adaptive` | `gpt-4o-mini` | $0.000712 | $0.000524 | $0.000813 | $0.000712 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=anthropic RAG_LLM_MODEL=claude-haiku-5-5 RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./eval/financebench_20_all.jsonl --db .rag/financebench/fb20_voyage.sqlite3 --modes dense,hybrid,adaptive
```
