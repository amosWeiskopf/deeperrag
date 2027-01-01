# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `77cea4254c1ae82e`
- Dataset SHA-256: `9ab1f7ea761138ee`
- Corpus SHA-256: `2fa8335953504ee8`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 0/10 (0.0%) | 0 (0.0%) | 261.8 | 18.3 | 23.0 | 39.0 |
| `hybrid` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 0/10 (0.0%) | 0 (0.0%) | 273.5 | 21.0 | 26.0 | 22.7 |
| `hybrid_matched` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 0/10 (0.0%) | 0 (0.0%) | 539.6 | 24.3 | 26.8 | 27.6 |
| `adaptive` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 1/10 (10.0%) | 0 (0.0%) | 156.1 | 18.7 | 53.9 | 21.8 |
| `adaptive_no_planner` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 1/10 (10.0%) | 0 (0.0%) | 156.1 | 20.5 | 37.5 | 23.6 |
| `deep` | 10 | 1.000 | 9/9 (100.0%) | 9/9 (100.0%) | 10/10 (100.0%) | 0 (0.0%) | 932.8 | 32.0 | 63.9 | 39.6 |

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
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **0.908x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.1521`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.4358`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_dense` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_dense` | `packed_tokens` | -105.7000 | [-199.1000, +53.8000] | 1 / 9 / 0 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_hybrid` | `packed_tokens` | -117.4000 | [-222.9000, +54.1075] | 1 / 9 / 0 |
| `adaptive_vs_hybrid_matched` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_hybrid_matched` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_hybrid_matched` | `packed_tokens` | -383.5000 | [-490.7000, -201.5950] | 1 / 9 / 0 |
| `adaptive_vs_deep` | `complete_coverage` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_deep` | `evidence_recall` | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 9 |
| `adaptive_vs_deep` | `packed_tokens` | -776.7000 | [-884.3000, -592.9975] | 0 / 9 / 1 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000216 | $0.000216 | $0.000000 | $0.000216 |
| `hybrid` | `gpt-4o-mini` | $0.000216 | $0.000216 | $0.000000 | $0.000216 |
| `hybrid_matched` | `gpt-4o-mini` | $0.000306 | $0.000306 | $0.000000 | $0.000306 |
| `adaptive` | `gpt-4o-mini` | $0.000196 | $0.000158 | $0.000538 | $0.000196 |
| `adaptive_no_planner` | `gpt-4o-mini` | $0.000184 | $0.000158 | $0.000415 | $0.000184 |
| `deep` | `gpt-4o-mini` | $0.000446 | $0.000000 | $0.000446 | $0.000446 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./eval/wave2_hard.jsonl --db .rag/wave2_bench.sqlite3 --modes dense,hybrid,hybrid_matched,adaptive,adaptive_no_planner,deep
```
