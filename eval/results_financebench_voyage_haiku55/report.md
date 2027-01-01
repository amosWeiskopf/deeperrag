# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `live` (`live chat model`)
- Embedding model: `voyage-finance-2`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `d05c6ceb4b534a60`
- Dataset SHA-256: `526ec1654ac7fa2e`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 25 | 0.660 | 15/25 (60.0%) | 15/25 (60.0%) | 0/25 (0.0%) | 0 (0.0%) | 2056.2 | 496.9 | 680.1 | 1210.3 |
| `adaptive` | 25 | 0.920 | 23/25 (92.0%) | 23/25 (92.0%) | 25/25 (100.0%) | 0 (0.0%) | 4943.4 | 1029.7 | 1773.0 | 1907.9 |

## Category Complete-Coverage Breakdown

| Category | `hybrid` | `adaptive` |
|---|---:|---:|
| `domain-relevant` | 6/10 (60.0%) | 10/10 (100.0%) |
| `metrics-generated` | 3/5 (60.0%) | 5/5 (100.0%) |
| `novel-generated` | 6/10 (60.0%) | 8/10 (80.0%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `hybrid` | false_abstention: 3, packing_drop: 2, retrieval_miss: 8 |
| `adaptive` | packing_drop: 1, traversal_stall: 1 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `live_supported_accuracy`)

- Fixed (hybrid miss, adaptive hit): **10**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **15**
- Both missed: **0**
- Missed escalations: **0**
- Wasted escalations: **15**
- Cost ratio (`adaptive / hybrid`, basis `live_usd`): **1.643x** (within 1.5x target: `False`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.6085`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.9128`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_hybrid` | `complete_coverage` | +0.3200 | [+0.1200, +0.5200] | 8 / 0 / 17 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.2600 | [+0.1000, +0.4200] | 8 / 0 / 17 |
| `adaptive_vs_hybrid` | `packed_tokens` | +2887.2400 | [+2608.2730, +3152.8000] | 25 / 0 / 0 |
| `adaptive_vs_hybrid` | `supported_accuracy` | +0.4000 | [+0.2000, +0.6000] | 10 / 0 / 15 |

## Generation Accuracy and Cost Accounting

| Mode | Supported accuracy | Hard accuracy | False answers | Correct abstentions | Citation validity | Mean USD | Cost per correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 15 (60.0%) | 60.0% | 0.0% | 0.0% | 100.0% | $0.010383 | 0.01730576 |
| `adaptive` | 25 (100.0%) | 100.0% | 0.0% | 0.0% | 100.0% | $0.017063 | 0.01706271 |
