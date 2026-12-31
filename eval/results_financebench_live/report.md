# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `live` (`live chat model`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `999203e835847e3f`
- Dataset SHA-256: `e2688f850254a502`
- Corpus SHA-256: `a865265f8b9edc6a`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 25 | 0.240 | 6/25 (24.0%) | 6/25 (24.0%) | 0/25 (0.0%) | 0 (0.0%) | 2294.6 | 2421.2 | 4180.5 | 12215.8 |
| `hybrid` | 25 | 0.580 | 13/25 (52.0%) | 13/25 (52.0%) | 0/25 (0.0%) | 0 (0.0%) | 2173.6 | 2393.9 | 5368.9 | 11399.8 |
| `adaptive` | 25 | 0.680 | 15/25 (60.0%) | 15/25 (60.0%) | 17/25 (68.0%) | 0 (0.0%) | 3514.3 | 2273.1 | 5165.9 | 9179.9 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `adaptive` |
|---|---:|---:|---:|
| `domain-relevant` | 0/10 (0.0%) | 5/10 (50.0%) | 6/10 (60.0%) |
| `metrics-generated` | 0/5 (0.0%) | 1/5 (20.0%) | 3/5 (60.0%) |
| `novel-generated` | 6/10 (60.0%) | 7/10 (70.0%) | 6/10 (60.0%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | citation_validation_reject: 1, false_abstention: 2, packing_drop: 2, retrieval_miss: 17 |
| `hybrid` | citation_validation_reject: 3, false_abstention: 6, packing_drop: 2, retrieval_miss: 10 |
| `adaptive` | citation_validation_reject: 4, false_abstention: 6, missed_escalation: 1, packing_drop: 2, traversal_stall: 7 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `live_supported_accuracy`)

- Fixed (hybrid miss, adaptive hit): **2**
- Regressed (hybrid hit, adaptive miss): **1**
- Both hit: **5**
- Both missed: **17**
- Missed escalations: **4**
- Wasted escalations: **15**
- Cost ratio (`adaptive / hybrid`, basis `live_usd`): **1.443x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.0766`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.7582`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.3600 | [+0.1200, +0.6000] | 11 / 2 / 12 |
| `adaptive_vs_dense` | `evidence_recall` | +0.4400 | [+0.1800, +0.6800] | 15 / 2 / 8 |
| `adaptive_vs_dense` | `packed_tokens` | +1219.7600 | [+653.8550, +1767.2960] | 19 / 6 / 0 |
| `adaptive_vs_dense` | `supported_accuracy` | +0.0800 | [-0.0800, +0.2400] | 3 / 1 / 21 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.0800 | [-0.0800, +0.2400] | 3 / 1 / 21 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.1000 | [-0.0600, +0.2600] | 5 / 1 / 19 |
| `adaptive_vs_hybrid` | `packed_tokens` | +1340.7600 | [+830.9720, +1826.5770] | 17 / 2 / 6 |
| `adaptive_vs_hybrid` | `supported_accuracy` | +0.0400 | [-0.0800, +0.1600] | 2 / 1 / 22 |

## Generation Accuracy and Cost Accounting

| Mode | Supported accuracy | Hard accuracy | False answers | Correct abstentions | Citation validity | Mean USD | Cost per correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 5 (20.0%) | 20.0% | 0.0% | 0.0% | 100.0% | $0.000517 | 0.0025848 |
| `hybrid` | 6 (24.0%) | 24.0% | 0.0% | 0.0% | 100.0% | $0.000517 | 0.00215337 |
| `adaptive` | 7 (28.0%) | 28.0% | 0.0% | 0.0% | 100.0% | $0.000746 | 0.00266276 |
