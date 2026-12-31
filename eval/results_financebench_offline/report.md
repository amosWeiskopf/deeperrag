# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `c693c90d686d7843`
- Dataset SHA-256: `b8c56c09c9736fc8`
- Corpus SHA-256: `a865265f8b9edc6a`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 72 | 0.306 | 21/72 (29.2%) | 21/72 (29.2%) | 0/72 (0.0%) | 0 (0.0%) | 2296.7 | 311.1 | 825.3 | 1769.3 |
| `hybrid` | 72 | 0.521 | 36/72 (50.0%) | 36/72 (50.0%) | 0/72 (0.0%) | 0 (0.0%) | 2165.8 | 159.5 | 313.2 | 952.1 |
| `adaptive` | 72 | 0.590 | 39/72 (54.2%) | 39/72 (54.2%) | 44/72 (61.1%) | 0 (0.0%) | 3302.9 | 299.4 | 628.9 | 1160.8 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `adaptive` |
|---|---:|---:|---:|
| `domain-relevant` | 8/40 (20.0%) | 19/40 (47.5%) | 20/40 (50.0%) |
| `metrics-generated` | 0/5 (0.0%) | 1/5 (20.0%) | 3/5 (60.0%) |
| `novel-generated` | 13/27 (48.1%) | 16/27 (59.3%) | 16/27 (59.3%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 15, packing_drop: 12, retrieval_miss: 39 |
| `hybrid` | false_abstention: 28, packing_drop: 10, retrieval_miss: 26 |
| `adaptive` | false_abstention: 30, missed_escalation: 7, packing_drop: 11, traversal_stall: 15 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **5**
- Regressed (hybrid hit, adaptive miss): **2**
- Both hit: **34**
- Both missed: **31**
- Missed escalations: **10**
- Wasted escalations: **39**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.399x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.0`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.786`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.2500 | [+0.1250, +0.3750] | 22 / 4 / 46 |
| `adaptive_vs_dense` | `evidence_recall` | +0.2847 | [+0.1597, +0.4028] | 27 / 4 / 41 |
| `adaptive_vs_dense` | `packed_tokens` | +1006.2222 | [+686.7771, +1324.5281] | 55 / 16 / 1 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.0417 | [-0.0278, +0.1111] | 5 / 2 / 65 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.0694 | [+0.0000, +0.1458] | 10 / 2 / 60 |
| `adaptive_vs_hybrid` | `packed_tokens` | +1137.1528 | [+867.0097, +1420.4615] | 47 / 5 / 20 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000494 | $0.000494 | $0.000000 | $0.000494 |
| `hybrid` | `gpt-4o-mini` | $0.000483 | $0.000483 | $0.000000 | $0.000483 |
| `adaptive` | `gpt-4o-mini` | $0.000675 | $0.000505 | $0.000783 | $0.000675 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset /home/amos/amos_projects/deeperrag/eval/financebench_20_all.jsonl --db .rag/financebench/fb20.sqlite3 --modes dense,hybrid,adaptive
```
