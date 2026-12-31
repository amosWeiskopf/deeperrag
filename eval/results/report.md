# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `867cc83917e17a41`
- Dataset SHA-256: `43e11b7ae9f216c3`
- Corpus SHA-256: `6e8beb8e1e4369b6`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 36 | 0.955 | 31/33 (93.9%) | 20/22 (90.9%) | 0/36 (0.0%) | 5 (100.0%) | 1069.4 | 57.4 | 102.2 | 89.7 |
| `hybrid` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 0/36 (0.0%) | 5 (100.0%) | 826.0 | 55.8 | 102.7 | 69.9 |
| `hybrid_matched` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 0/36 (0.0%) | 5 (100.0%) | 1930.3 | 73.0 | 124.6 | 87.5 |
| `adaptive` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 8/36 (22.2%) | 5 (100.0%) | 709.9 | 51.5 | 144.1 | 88.8 |
| `adaptive_no_planner` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 8/36 (22.2%) | 5 (100.0%) | 703.5 | 50.4 | 114.3 | 86.5 |
| `deep` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 36/36 (100.0%) | 0 (0.0%) | 1844.9 | 79.6 | 151.8 | 102.4 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `hybrid_matched` | `adaptive` | `adaptive_no_planner` | `deep` |
|---|---:|---:|---:|---:|---:|---:|
| `backward_amendment` | 3/4 (75.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `calculations` | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) |
| `cross_reference` | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) |
| `defined_term` | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `direct_lookup` | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) |
| `distractor_or_conflict` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `explicit_negative` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `multi_section_comparison` | 3/4 (75.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `unanswerable` | n=3 (abstain) | n=3 (abstain) | n=3 (abstain) | n=3 (abstain) | n=3 (abstain) | n=3 (abstain) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 8, retrieval_miss: 2 |
| `hybrid` | false_abstention: 7 |
| `hybrid_matched` | false_abstention: 8 |
| `adaptive` | false_abstention: 9 |
| `adaptive_no_planner` | false_abstention: 9 |
| `deep` | false_abstention: 8 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **0**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **33**
- Both missed: **0**
- Missed escalations: **0**
- Wasted escalations: **5**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **0.931x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.2823`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.7161`

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000315 | $0.000315 | $0.000000 | $0.000315 |
| `hybrid` | `gpt-4o-mini` | $0.000276 | $0.000276 | $0.000000 | $0.000276 |
| `hybrid_matched` | `gpt-4o-mini` | $0.000485 | $0.000485 | $0.000000 | $0.000485 |
| `adaptive` | `gpt-4o-mini` | $0.000257 | $0.000186 | $0.000504 | $0.000257 |
| `adaptive_no_planner` | `gpt-4o-mini` | $0.000234 | $0.000186 | $0.000401 | $0.000234 |
| `deep` | `gpt-4o-mini` | $0.000491 | $0.000000 | $0.000491 | $0.000491 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset /home/amos/amos_projects/deeperrag/eval/heldout.jsonl --db .rag/benchmark.sqlite3 --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep
```
