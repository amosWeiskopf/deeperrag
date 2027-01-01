# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `b043ca8afee30f27`
- Dataset SHA-256: `ad0531546e0f209d`
- Corpus SHA-256: `f4beb82616f41a17`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 14 | 0.778 | 7/12 (58.3%) | 7/12 (58.3%) | 0/14 (0.0%) | 0 (0.0%) | 350.3 | 28.1 | 37.6 | 76.5 |
| `hybrid` | 14 | 0.764 | 6/12 (50.0%) | 6/12 (50.0%) | 0/14 (0.0%) | 0 (0.0%) | 345.3 | 36.5 | 45.9 | 41.0 |
| `hybrid_matched` | 14 | 0.847 | 8/12 (66.7%) | 8/12 (66.7%) | 0/14 (0.0%) | 0 (0.0%) | 601.9 | 42.0 | 54.0 | 47.5 |
| `adaptive` | 14 | 1.000 | 12/12 (100.0%) | 12/12 (100.0%) | 8/14 (57.1%) | 0 (0.0%) | 605.0 | 56.3 | 92.8 | 40.2 |
| `adaptive_no_planner` | 14 | 1.000 | 12/12 (100.0%) | 12/12 (100.0%) | 8/14 (57.1%) | 0 (0.0%) | 605.0 | 55.9 | 91.4 | 39.9 |
| `deep` | 14 | 0.972 | 11/12 (91.7%) | 11/12 (91.7%) | 14/14 (100.0%) | 0 (0.0%) | 971.4 | 62.7 | 94.2 | 74.3 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `hybrid_matched` | `adaptive` | `adaptive_no_planner` | `deep` |
|---|---:|---:|---:|---:|---:|---:|
| `borderless_table` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `clue_chain_multihop` | 1/6 (16.7%) | 0/6 (0.0%) | 2/6 (33.3%) | 6/6 (100.0%) | 6/6 (100.0%) | 5/6 (83.3%) |
| `multi_doc_routing` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `unanswerable` | n=2 (abstain) | n=2 (abstain) | n=2 (abstain) | n=2 (abstain) | n=2 (abstain) | n=2 (abstain) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_answer_on_unanswerable: 1, packing_drop: 4, retrieval_miss: 1 |
| `hybrid` | false_answer_on_unanswerable: 1, packing_drop: 6 |
| `hybrid_matched` | false_answer_on_unanswerable: 1, packing_drop: 4 |
| `adaptive` | false_answer_on_unanswerable: 1 |
| `adaptive_no_planner` | false_answer_on_unanswerable: 1 |
| `deep` | false_answer_on_unanswerable: 1, packing_drop: 1 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **6**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **6**
- Both missed: **0**
- Missed escalations: **0**
- Wasted escalations: **0**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.329x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.1006`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.8169`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.4167 | [+0.1667, +0.6667] | 5 / 0 / 7 |
| `adaptive_vs_dense` | `evidence_recall` | +0.2222 | [+0.0694, +0.4028] | 5 / 0 / 7 |
| `adaptive_vs_dense` | `packed_tokens` | +254.7143 | [+18.7089, +491.2143] | 8 / 6 / 0 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.5000 | [+0.2500, +0.7500] | 6 / 0 / 6 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.2361 | [+0.0972, +0.3750] | 6 / 0 / 6 |
| `adaptive_vs_hybrid` | `packed_tokens` | +259.7143 | [+23.8571, +495.1089] | 8 / 6 / 0 |
| `adaptive_vs_hybrid_matched` | `complete_coverage` | +0.3333 | [+0.0833, +0.5833] | 4 / 0 / 8 |
| `adaptive_vs_hybrid_matched` | `evidence_recall` | +0.1528 | [+0.0278, +0.2917] | 4 / 0 / 8 |
| `adaptive_vs_hybrid_matched` | `packed_tokens` | +3.1429 | [-265.7982, +246.1446] | 8 / 6 / 0 |
| `adaptive_vs_deep` | `complete_coverage` | +0.0833 | [+0.0000, +0.2500] | 1 / 0 / 11 |
| `adaptive_vs_deep` | `evidence_recall` | +0.0278 | [+0.0000, +0.0833] | 1 / 0 / 11 |
| `adaptive_vs_deep` | `packed_tokens` | -366.3571 | [-700.1446, -75.4696] | 4 / 6 / 4 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000286 | $0.000286 | $0.000000 | $0.000286 |
| `hybrid` | `gpt-4o-mini` | $0.000290 | $0.000290 | $0.000000 | $0.000290 |
| `hybrid_matched` | `gpt-4o-mini` | $0.000364 | $0.000364 | $0.000000 | $0.000364 |
| `adaptive` | `gpt-4o-mini` | $0.000386 | $0.000270 | $0.000473 | $0.000386 |
| `adaptive_no_planner` | `gpt-4o-mini` | $0.000386 | $0.000270 | $0.000473 | $0.000386 |
| `deep` | `gpt-4o-mini` | $0.000473 | $0.000000 | $0.000473 | $0.000473 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./eval/wave1_hard.jsonl --db .rag/wave1_bench.sqlite3 --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep
```
