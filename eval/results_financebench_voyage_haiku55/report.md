# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `live` (`live chat model`)
- Embedding model: `voyage-finance-2`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `3a12c7dd55f90325`
- Dataset SHA-256: `e2688f850254a502`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 25 | 0.520 | 12/25 (48.0%) | 12/25 (48.0%) | 0/25 (0.0%) | 0 (0.0%) | 1815.5 | 370.6 | 475.9 | 969.8 |
| `hybrid` | 25 | 0.580 | 13/25 (52.0%) | 13/25 (52.0%) | 0/25 (0.0%) | 0 (0.0%) | 2096.1 | 402.0 | 477.9 | 913.6 |
| `adaptive` | 25 | 0.800 | 18/25 (72.0%) | 18/25 (72.0%) | 18/25 (72.0%) | 0 (0.0%) | 3306.1 | 502.6 | 1343.2 | 1145.8 |

## Category Complete-Coverage Breakdown

| Category | `dense` | `hybrid` | `adaptive` |
|---|---:|---:|---:|
| `domain-relevant` | 4/10 (40.0%) | 6/10 (60.0%) | 7/10 (70.0%) |
| `metrics-generated` | 0/5 (0.0%) | 1/5 (20.0%) | 3/5 (60.0%) |
| `novel-generated` | 8/10 (80.0%) | 6/10 (60.0%) | 8/10 (80.0%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `dense` | citation_validation_reject: 1, false_abstention: 8, packing_drop: 5, retrieval_miss: 8 |
| `hybrid` | citation_validation_reject: 2, false_abstention: 3, packing_drop: 8, retrieval_miss: 4 |
| `adaptive` | citation_validation_reject: 3, false_abstention: 4, missed_escalation: 1, packing_drop: 3, traversal_stall: 3 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `live_supported_accuracy`)

- Fixed (hybrid miss, adaptive hit): **3**
- Regressed (hybrid hit, adaptive miss): **1**
- Both hit: **10**
- Both missed: **11**
- Missed escalations: **3**
- Wasted escalations: **15**
- Cost ratio (`adaptive / hybrid`, basis `live_usd`): **1.363x** (within 1.5x target: `True`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.1214`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.946`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_dense` | `complete_coverage` | +0.2400 | [+0.0400, +0.4400] | 7 / 1 / 17 |
| `adaptive_vs_dense` | `evidence_recall` | +0.2800 | [+0.1000, +0.4800] | 10 / 1 / 14 |
| `adaptive_vs_dense` | `packed_tokens` | +1490.5600 | [+1000.9540, +1960.1630] | 21 / 4 / 0 |
| `adaptive_vs_dense` | `supported_accuracy` | +0.3200 | [+0.1600, +0.5200] | 8 / 0 / 17 |
| `adaptive_vs_hybrid` | `complete_coverage` | +0.2000 | [+0.0400, +0.3600] | 5 / 0 / 20 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.2200 | [+0.0800, +0.3800] | 7 / 0 / 18 |
| `adaptive_vs_hybrid` | `packed_tokens` | +1209.9600 | [+815.1880, +1612.4440] | 18 / 3 / 4 |
| `adaptive_vs_hybrid` | `supported_accuracy` | +0.0800 | [-0.0800, +0.2400] | 3 / 1 / 21 |

## Generation Accuracy and Cost Accounting

| Mode | Supported accuracy | Hard accuracy | False answers | Correct abstentions | Citation validity | Mean USD | Cost per correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 5 (20.0%) | 20.0% | 0.0% | 0.0% | 100.0% | $0.008448 | 0.04223755 |
| `hybrid` | 11 (44.0%) | 44.0% | 0.0% | 0.0% | 100.0% | $0.009261 | 0.02104862 |
| `adaptive` | 13 (52.0%) | 52.0% | 0.0% | 0.0% | 100.0% | $0.012623 | 0.02427476 |
