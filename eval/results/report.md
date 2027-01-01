# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `2411850aaf876b01`
- Dataset SHA-256: `43e11b7ae9f216c3`
- Corpus SHA-256: `6e8beb8e1e4369b6`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 36 | 0.955 | 31/33 (93.9%) | 20/22 (90.9%) | 0/36 (0.0%) | 5 (100.0%) | 1049.6 | 43.0 | 73.0 | 126.7 |
| `hybrid` | 36 | 0.970 | 32/33 (97.0%) | 21/22 (95.5%) | 0/36 (0.0%) | 5 (100.0%) | 847.9 | 43.0 | 80.6 | 81.8 |
| `hybrid_matched` | 36 | 0.970 | 32/33 (97.0%) | 21/22 (95.5%) | 0/36 (0.0%) | 5 (100.0%) | 2062.5 | 60.2 | 96.4 | 89.3 |
| `adaptive` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 11/36 (30.6%) | 5 (100.0%) | 1369.4 | 52.2 | 117.0 | 87.6 |
| `deep` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 36/36 (100.0%) | 0 (0.0%) | 3095.2 | 84.8 | 130.0 | 128.4 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `hybrid_matched` | `adaptive` | `deep` |
|---|---:|---:|---:|---:|---:|
| `backward_amendment` | 3/4 (75.0%) | 3/4 (75.0%) | 3/4 (75.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `calculations` | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) |
| `cross_reference` | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) |
| `defined_term` | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `direct_lookup` | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) |
| `distractor_or_conflict` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `explicit_negative` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `multi_section_comparison` | 3/4 (75.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `unanswerable` | n=3 (abstain) | n=3 (abstain) | n=3 (abstain) | n=3 (abstain) | n=3 (abstain) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 6, retrieval_miss: 2 |
| `hybrid` | false_abstention: 6, packing_drop: 1 |
| `hybrid_matched` | false_abstention: 5, packing_drop: 1 |
| `adaptive` | false_abstention: 5 |
| `deep` | false_abstention: 5 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **1**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **32**
- Both missed: **0**
- Missed escalations: **0**
- Wasted escalations: **7**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.321x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.0408`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.4526`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.0606 | [+0.0000, +0.1515] | 2 / 0 / 31 |
| `adaptive_vs_dense` | `evidence_recall` | +0.0455 | [+0.0000, +0.1212] | 2 / 0 / 31 |
| `adaptive_vs_dense` | `packed_tokens` | +319.7500 | [-97.3153, +749.2250] | 16 / 17 / 3 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.0303 | [+0.0000, +0.0909] | 1 / 0 / 32 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.0303 | [+0.0000, +0.0909] | 1 / 0 / 32 |
| `adaptive_vs_hybrid` | `packed_tokens` | +521.4444 | [+169.0465, +899.5125] | 11 / 10 / 15 |
| `adaptive_vs_hybrid_matched` | `complete_coverage` | +0.0303 | [+0.0000, +0.0909] | 1 / 0 / 32 |
| `adaptive_vs_hybrid_matched` | `evidence_recall` | +0.0303 | [+0.0000, +0.0909] | 1 / 0 / 32 |
| `adaptive_vs_hybrid_matched` | `packed_tokens` | -693.1111 | [-1086.7778, -275.2174] | 9 / 25 / 2 |
| `adaptive_vs_deep` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 33 |
| `adaptive_vs_deep` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 33 |
| `adaptive_vs_deep` | `packed_tokens` | -1725.7778 | [-2167.7556, -1281.2757] | 5 / 25 / 6 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000353 | $0.000353 | $0.000000 | $0.000353 |
| `hybrid` | `gpt-4o-mini` | $0.000324 | $0.000324 | $0.000000 | $0.000324 |
| `hybrid_matched` | `gpt-4o-mini` | $0.000555 | $0.000555 | $0.000000 | $0.000555 |
| `adaptive` | `gpt-4o-mini` | $0.000428 | $0.000308 | $0.000702 | $0.000428 |
| `deep` | `gpt-4o-mini` | $0.000772 | $0.000000 | $0.000772 | $0.000772 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./eval/heldout.jsonl --db .rag/benchmark.sqlite3 --modes dense,hybrid,hybrid_matched,adaptive,deep
```
