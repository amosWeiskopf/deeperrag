# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `offline_test` (`offline retrieval and routing benchmark; LLM accuracy and live spend unmeasured_offline`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `2411850aaf876b01`
- Dataset SHA-256: `02c2ab7528d02f94`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 72 | 0.229 | 15/72 (20.8%) | 15/72 (20.8%) | 0/72 (0.0%) | 0 (0.0%) | 2356.3 | 315.7 | 426.5 | 542.9 |
| `hybrid` | 72 | 0.597 | 40/72 (55.6%) | 40/72 (55.6%) | 0/72 (0.0%) | 0 (0.0%) | 2361.7 | 319.4 | 456.4 | 393.5 |
| `adaptive` | 72 | 0.840 | 60/72 (83.3%) | 60/72 (83.3%) | 67/72 (93.1%) | 0 (0.0%) | 5142.7 | 740.7 | 1080.5 | 1279.1 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `adaptive` |
|---|---:|---:|---:|
| `domain-relevant` | 6/40 (15.0%) | 22/40 (55.0%) | 34/40 (85.0%) |
| `metrics-generated` | 0/5 (0.0%) | 2/5 (40.0%) | 5/5 (100.0%) |
| `novel-generated` | 9/27 (33.3%) | 16/27 (59.3%) | 21/27 (77.8%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | false_abstention: 6, packing_drop: 15, retrieval_miss: 42 |
| `hybrid` | false_abstention: 27, packing_drop: 7, retrieval_miss: 25 |
| `adaptive` | false_abstention: 40, missed_escalation: 2, packing_drop: 2, traversal_stall: 8 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `complete_evidence_coverage`)

- Fixed (hybrid miss, adaptive hit): **20**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **40**
- Both missed: **12**
- Missed escalations: **2**
- Wasted escalations: **47**
- Cost ratio (`adaptive / hybrid`, basis `simulated_token_projection`): **1.853x** (within 1.5x target: `False`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.0`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.5093`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.6250 | [+0.5139, +0.7361] | 45 / 0 / 27 |
| `adaptive_vs_dense` | `evidence_recall` | +0.6111 | [+0.5000, +0.7222] | 45 / 0 / 27 |
| `adaptive_vs_dense` | `packed_tokens` | +2786.3611 | [+2496.7767, +3071.2726] | 70 / 2 / 0 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.2778 | [+0.1806, +0.3750] | 20 / 0 / 52 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.2431 | [+0.1528, +0.3403] | 20 / 0 / 52 |
| `adaptive_vs_hybrid` | `packed_tokens` | +2781.0556 | [+2533.6351, +3004.9052] | 67 / 2 / 3 |

## Generation Accuracy and Cost Accounting

Live LLM accuracy, false-answer rate, and live API spend are **`unmeasured_offline`** because no authorized live chat model ran.

### Quarantined Synthetic Token-Cost Projection (Not Live Billing)

| Mode | Pricing model | Mean projected USD | Fast mean USD | Escalated mean USD | Decomposition check USD |
|---|---|---:|---:|---:|---:|
| `dense` | `gpt-4o-mini` | $0.000558 | $0.000558 | $0.000000 | $0.000558 |
| `hybrid` | `gpt-4o-mini` | $0.000573 | $0.000573 | $0.000000 | $0.000573 |
| `adaptive` | `gpt-4o-mini` | $0.001062 | $0.000616 | $0.001096 | $0.001062 |

Run a real live-model evaluation with an explicit spend cap:

```bash
RAG_LLM_PROVIDER=openai_compatible RAG_LLM_MODEL=gpt-4o-mini RAG_EVAL_MAX_USD=2.00 rag eval --dataset ./eval/financebench_20_all.jsonl --db .rag/financebench/fb20_r2.sqlite3 --modes dense,hybrid,adaptive
```
