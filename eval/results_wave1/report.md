# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `45d80ecbc1a7e647`
- Dataset SHA-256: `ad0531546e0f209d`
- Corpus SHA-256: `f4beb82616f41a17`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 14 | 0.778 | 7/12 (58.3%) | 7/12 (58.3%) | 0/14 (0.0%) | 0 (0.0%) | 350.3 | 36.7 | 51.5 | 62.6 |
| `hybrid` | 14 | 0.764 | 6/12 (50.0%) | 6/12 (50.0%) | 0/14 (0.0%) | 0 (0.0%) | 346.4 | 41.9 | 58.7 | 41.5 |
| `hybrid_matched` | 14 | 0.847 | 8/12 (66.7%) | 8/12 (66.7%) | 0/14 (0.0%) | 0 (0.0%) | 601.9 | 50.7 | 67.0 | 48.0 |
| `adaptive` | 14 | 0.944 | 11/12 (91.7%) | 11/12 (91.7%) | 8/14 (57.1%) | 0 (0.0%) | 340.1 | 49.8 | 124.5 | 41.5 |
| `adaptive_no_planner` | 14 | 0.944 | 11/12 (91.7%) | 11/12 (91.7%) | 8/14 (57.1%) | 0 (0.0%) | 340.1 | 60.8 | 124.0 | 43.8 |
| `deep` | 14 | 0.917 | 10/12 (83.3%) | 10/12 (83.3%) | 14/14 (100.0%) | 0 (0.0%) | 592.5 | 58.7 | 121.7 | 63.2 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `hybrid_matched` | `adaptive` | `adaptive_no_planner` | `deep` |
|---|---:|---:|---:|---:|---:|---:|
| `borderless_table` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `clue_chain_multihop` | 1/6 (16.7%) | 0/6 (0.0%) | 2/6 (33.3%) | 5/6 (83.3%) | 5/6 (83.3%) | 4/6 (66.7%) |
| `multi_doc_routing` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `unanswerable` | n=2 (abstain) | n=2 (abstain) | n=2 (abstain) | n=2 (abstain) | n=2 (abstain) | n=2 (abstain) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_answer_on_unanswerable: 1, packing_drop: 4, retrieval_miss: 1 |
| `hybrid` | false_answer_on_unanswerable: 1, packing_drop: 6 |
| `hybrid_matched` | false_answer_on_unanswerable: 1, packing_drop: 4 |
| `adaptive` | false_answer_on_unanswerable: 1, packing_drop: 1 |
| `adaptive_no_planner` | false_answer_on_unanswerable: 1, packing_drop: 1 |
| `deep` | false_answer_on_unanswerable: 1, packing_drop: 2 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **5**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **6**
- Both missed: **1**
- Missed escalations: **0**
- Wasted escalations: **1**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.06x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.4286`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `1.0`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.3333 | [+0.0833, +0.5833] | 4 / 0 / 8 |
| `adaptive_vs_dense` | `evidence_recall` | +0.1667 | [+0.0556, +0.2917] | 5 / 0 / 7 |
| `adaptive_vs_dense` | `packed_tokens` | -10.2143 | [-159.2946, +133.2875] | 8 / 6 / 0 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.4167 | [+0.1667, +0.6667] | 5 / 0 / 7 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.1805 | [+0.0694, +0.3055] | 5 / 0 / 7 |
| `adaptive_vs_hybrid` | `packed_tokens` | -6.2857 | [-155.4339, +136.1571] | 8 / 6 / 0 |
| `adaptive_vs_hybrid_matched` | `complete_coverage` | +0.2500 | [+0.0000, +0.5000] | 3 / 0 / 9 |
| `adaptive_vs_hybrid_matched` | `evidence_recall` | +0.0972 | [+0.0000, +0.2083] | 3 / 0 / 9 |
| `adaptive_vs_hybrid_matched` | `packed_tokens` | -261.7857 | [-436.8643, -100.5518] | 5 / 7 / 2 |
| `adaptive_vs_deep` | `complete_coverage` | +0.0833 | [+0.0000, +0.2500] | 1 / 0 / 11 |
| `adaptive_vs_deep` | `evidence_recall` | +0.0278 | [+0.0000, +0.0833] | 1 / 0 / 11 |
| `adaptive_vs_deep` | `packed_tokens` | -252.4286 | [-422.0804, -96.7143] | 4 / 8 / 2 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000235 | $0.000235 | $0.000000 | $0.000235 |
| `hybrid` | `gpt-4o-mini` | $0.000239 | $0.000239 | $0.000000 | $0.000239 |
| `hybrid_matched` | `gpt-4o-mini` | $0.000312 | $0.000312 | $0.000000 | $0.000312 |
| `adaptive` | `gpt-4o-mini` | $0.000254 | $0.000196 | $0.000297 | $0.000254 |
| `adaptive_no_planner` | `gpt-4o-mini` | $0.000254 | $0.000196 | $0.000297 | $0.000254 |
| `deep` | `gpt-4o-mini` | $0.000312 | $0.000000 | $0.000312 | $0.000312 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset /home/amos/amos_projects/deeperrag/eval/wave1_hard.jsonl --db .rag/wave1_bench.sqlite3 --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep
```
