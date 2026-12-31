# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `9bf0cae018ef75c9`
- Dataset SHA-256: `43e11b7ae9f216c3`
- Corpus SHA-256: `6e8beb8e1e4369b6`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 36 | 0.955 | 31/33 (93.9%) | 20/22 (90.9%) | 0/36 (0.0%) | 5 (100.0%) | 1047.1 | 53.0 | 108.1 | 95.4 |
| `hybrid` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 0/36 (0.0%) | 5 (100.0%) | 865.8 | 46.3 | 90.1 | 93.2 |
| `hybrid_matched` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 0/36 (0.0%) | 5 (100.0%) | 1965.2 | 62.1 | 101.1 | 148.1 |
| `adaptive` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 8/36 (22.2%) | 5 (100.0%) | 646.9 | 48.1 | 140.9 | 137.0 |
| `adaptive_no_planner` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 8/36 (22.2%) | 5 (100.0%) | 646.9 | 59.1 | 180.9 | 136.1 |
| `deep` | 36 | 1.000 | 33/33 (100.0%) | 22/22 (100.0%) | 36/36 (100.0%) | 0 (0.0%) | 1812.9 | 104.1 | 184.7 | 158.6 |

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
| `dense` | false_abstention: 6, retrieval_miss: 2 |
| `hybrid` | false_abstention: 6 |
| `hybrid_matched` | false_abstention: 5 |
| `adaptive` | false_abstention: 6 |
| `adaptive_no_planner` | false_abstention: 6 |
| `deep` | false_abstention: 5 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **0**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **33**
- Both missed: **0**
- Missed escalations: **0**
- Wasted escalations: **5**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **0.824x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.4688`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `1.0`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.0606 | [+0.0000, +0.1515] | 2 / 0 / 31 |
| `adaptive_vs_dense` | `evidence_recall` | +0.0455 | [+0.0000, +0.1212] | 2 / 0 / 31 |
| `adaptive_vs_dense` | `packed_tokens` | -400.1667 | [-735.1944, -67.0222] | 11 / 24 / 1 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 33 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 33 |
| `adaptive_vs_hybrid` | `packed_tokens` | -218.8889 | [-457.6153, +7.3035] | 8 / 24 / 4 |
| `adaptive_vs_hybrid_matched` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 33 |
| `adaptive_vs_hybrid_matched` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 33 |
| `adaptive_vs_hybrid_matched` | `packed_tokens` | -1318.3056 | [-1595.3215, -1032.7514] | 1 / 30 / 5 |
| `adaptive_vs_deep` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 33 |
| `adaptive_vs_deep` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 33 |
| `adaptive_vs_deep` | `packed_tokens` | -1166.0000 | [-1460.5007, -873.8014] | 4 / 29 / 3 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000315 | $0.000315 | $0.000000 | $0.000315 |
| `hybrid` | `gpt-4o-mini` | $0.000287 | $0.000287 | $0.000000 | $0.000287 |
| `hybrid_matched` | `gpt-4o-mini` | $0.000496 | $0.000496 | $0.000000 | $0.000496 |
| `adaptive` | `gpt-4o-mini` | $0.000236 | $0.000191 | $0.000396 | $0.000236 |
| `adaptive_no_planner` | `gpt-4o-mini` | $0.000229 | $0.000191 | $0.000363 | $0.000229 |
| `deep` | `gpt-4o-mini` | $0.000482 | $0.000000 | $0.000482 | $0.000482 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset /home/amos/amos_projects/deeperrag/eval/heldout.jsonl --db .rag/benchmark.sqlite3 --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep
```
