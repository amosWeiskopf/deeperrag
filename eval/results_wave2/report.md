# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `f37190be61339b06`
- Dataset SHA-256: `9ab1f7ea761138ee`
- Corpus SHA-256: `2fa8335953504ee8`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 0/10 (0.0%) | 0 (0.0%) | 261.8 | 25.6 | 39.4 | 97.8 |
| `hybrid` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 0/10 (0.0%) | 0 (0.0%) | 225.1 | 23.7 | 26.0 | 40.9 |
| `hybrid_matched` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 0/10 (0.0%) | 0 (0.0%) | 410.3 | 29.9 | 43.9 | 50.0 |
| `adaptive` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 2/10 (20.0%) | 0 (0.0%) | 120.8 | 21.6 | 56.0 | 36.5 |
| `adaptive_no_planner` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 2/10 (20.0%) | 0 (0.0%) | 120.8 | 28.4 | 69.8 | 39.1 |
| `deep` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 10/10 (100.0%) | 0 (0.0%) | 412.8 | 45.1 | 100.6 | 53.6 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `hybrid_matched` | `adaptive` | `adaptive_no_planner` | `deep` |
|---|---:|---:|---:|---:|---:|---:|
| `glossary_synonym` | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) |
| `multi_format_office` | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) |
| `unanswerable` | n=1 (abstain) | n=1 (abstain) | n=1 (abstain) | n=1 (abstain) | n=1 (abstain) | n=1 (abstain) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 3 |
| `hybrid` | false_abstention: 3 |
| `hybrid_matched` | false_abstention: 3 |
| `adaptive` | false_abstention: 3 |
| `adaptive_no_planner` | false_abstention: 3 |
| `deep` | false_abstention: 3 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **0**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **9**
- Both missed: **0**
- Missed escalations: **0**
- Wasted escalations: **1**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **0.877x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.3507`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.964`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_dense` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_dense` | `packed_tokens` | -141.0000 | [-200.3000, -52.6000] | 1 / 9 / 0 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_hybrid` | `packed_tokens` | -104.3000 | [-199.9025, +1.3125] | 2 / 6 / 2 |
| `adaptive_vs_hybrid_matched` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_hybrid_matched` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_hybrid_matched` | `packed_tokens` | -289.5000 | [-441.1050, -137.7000] | 1 / 6 / 3 |
| `adaptive_vs_deep` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_deep` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_deep` | `packed_tokens` | -292.0000 | [-441.3050, -141.1950] | 0 / 6 / 4 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000164 | $0.000164 | $0.000000 | $0.000164 |
| `hybrid` | `gpt-4o-mini` | $0.000151 | $0.000151 | $0.000000 | $0.000151 |
| `hybrid_matched` | `gpt-4o-mini` | $0.000210 | $0.000210 | $0.000000 | $0.000210 |
| `adaptive` | `gpt-4o-mini` | $0.000133 | $0.000108 | $0.000231 | $0.000133 |
| `adaptive_no_planner` | `gpt-4o-mini` | $0.000119 | $0.000108 | $0.000166 | $0.000119 |
| `deep` | `gpt-4o-mini` | $0.000224 | $0.000000 | $0.000224 | $0.000224 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset /home/amos/amos_projects/deeperrag/eval/wave2_hard.jsonl --db .rag/wave2_bench.sqlite3 --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep
```
