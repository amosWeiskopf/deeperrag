# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `live` (`live chat model`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `cdca98c499585437`
- Dataset SHA-256: `e2688f850254a502`
- Corpus SHA-256: `a865265f8b9edc6a`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 25 | 0.240 | 6/25 (24.0%) | 6/25 (24.0%) | 0/25 (0.0%) | 0 (0.0%) | 2294.6 | 414.2 | 940.2 | 1130.3 |
| `hybrid` | 25 | 0.580 | 13/25 (52.0%) | 13/25 (52.0%) | 0/25 (0.0%) | 0 (0.0%) | 2173.6 | 284.1 | 665.4 | 1378.2 |
| `adaptive` | 25 | 0.680 | 15/25 (60.0%) | 15/25 (60.0%) | 17/25 (68.0%) | 0 (0.0%) | 3493.2 | 317.6 | 663.5 | 1336.1 |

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
| `hybrid` | citation_validation_reject: 1, false_abstention: 3, packing_drop: 2, retrieval_miss: 10 |
| `adaptive` | citation_validation_reject: 1, false_abstention: 2, missed_escalation: 1, packing_drop: 2, traversal_stall: 7 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `live_supported_accuracy`)

- Fixed (hybrid miss, adaptive hit): **3**
- Regressed (hybrid hit, adaptive miss): **1**
- Both hit: **11**
- Both missed: **10**
- Missed escalations: **2**
- Wasted escalations: **14**
- Cost ratio (`adaptive / hybrid`, basis `live_usd`): **1.378x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.1637`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.8458`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.3600 | [+0.1200, +0.6000] | 11 / 2 / 12 |
| `adaptive_vs_dense` | `evidence_recall` | +0.4400 | [+0.1800, +0.6800] | 15 / 2 / 8 |
| `adaptive_vs_dense` | `packed_tokens` | +1198.6400 | [+667.3200, +1727.7120] | 18 / 7 / 0 |
| `adaptive_vs_dense` | `supported_accuracy` | +0.3600 | [+0.2000, +0.5600] | 9 / 0 / 16 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.0800 | [-0.0800, +0.2400] | 3 / 1 / 21 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.1000 | [-0.0600, +0.2600] | 5 / 1 / 19 |
| `adaptive_vs_hybrid` | `packed_tokens` | +1319.6400 | [+837.1180, +1785.9300] | 18 / 5 / 2 |
| `adaptive_vs_hybrid` | `supported_accuracy` | +0.0800 | [-0.0800, +0.2400] | 3 / 1 / 21 |

## Generation Accuracy and Cost Accounting

| Mode | Supported accuracy | Hard accuracy | False answers | Correct abstentions | Citation validity | Mean USD | Cost per correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 5 (20.0%) | 20.0% | 0.0% | 0.0% | 100.0% | $0.008222 | 0.0411089 |
| `hybrid` | 12 (48.0%) | 48.0% | 0.0% | 0.0% | 100.0% | $0.009590 | 0.01997812 |
| `adaptive` | 14 (56.0%) | 56.0% | 0.0% | 0.0% | 100.0% | $0.013219 | 0.02360546 |
