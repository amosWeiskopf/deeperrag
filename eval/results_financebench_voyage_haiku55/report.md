# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `live` (`live chat model`)
- Embedding model: `voyage-finance-2`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `8a833382f9dbf61c`
- Dataset SHA-256: `526ec1654ac7fa2e`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 25 | 0.680 | 15/25 (60.0%) | 15/25 (60.0%) | 0/25 (0.0%) | 0 (0.0%) | 2215.1 | 370.1 | 473.5 | 519.8 |
| `adaptive` | 25 | 0.860 | 21/25 (84.0%) | 21/25 (84.0%) | 24/25 (96.0%) | 0 (0.0%) | 4567.1 | 598.6 | 1587.7 | 2020.5 |

## Category Complete-Coverage Breakdown

| Category | `hybrid` | `adaptive` |
|---|---:|---:|
| `domain-relevant` | 6/10 (60.0%) | 10/10 (100.0%) |
| `metrics-generated` | 3/5 (60.0%) | 4/5 (80.0%) |
| `novel-generated` | 6/10 (60.0%) | 7/10 (70.0%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `hybrid` | citation_validation_reject: 2, false_abstention: 4, packing_drop: 3, retrieval_miss: 7 |
| `adaptive` | citation_validation_reject: 1, false_abstention: 1, packing_drop: 2, traversal_stall: 2 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `live_supported_accuracy`)

- Fixed (hybrid miss, adaptive hit): **11**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **11**
- Both missed: **3**
- Missed escalations: **0**
- Wasted escalations: **13**
- Cost ratio (`adaptive / hybrid`, basis `live_usd`): **1.573x** (within 1.5x target: `False`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.2324`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.8676`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_hybrid` | `complete_coverage` | +0.2400 | [+0.0800, +0.4000] | 6 / 0 / 19 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.1800 | [+0.0600, +0.3200] | 6 / 0 / 19 |
| `adaptive_vs_hybrid` | `packed_tokens` | +2352.0400 | [+2022.5150, +2671.6020] | 24 / 0 / 1 |
| `adaptive_vs_hybrid` | `supported_accuracy` | +0.4400 | [+0.2400, +0.6400] | 11 / 0 / 14 |

## Generation Accuracy and Cost Accounting

| Mode | Supported accuracy | Hard accuracy | False answers | Correct abstentions | Citation validity | Mean USD | Cost per correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 11 (44.0%) | 44.0% | 0.0% | 0.0% | 100.0% | $0.009925 | 0.0225578 |
| `adaptive` | 22 (88.0%) | 88.0% | 0.0% | 0.0% | 100.0% | $0.015610 | 0.01773845 |
