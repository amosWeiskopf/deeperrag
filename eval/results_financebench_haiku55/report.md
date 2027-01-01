# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `live` (`live chat model`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `bd2ed0027ab4a02d`
- Dataset SHA-256: `526ec1654ac7fa2e`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 25 | 0.500 | 10/25 (40.0%) | 10/25 (40.0%) | 0/25 (0.0%) | 0 (0.0%) | 2342.2 | 176.8 | 268.8 | 294.9 |
| `adaptive` | 25 | 0.860 | 21/25 (84.0%) | 21/25 (84.0%) | 25/25 (100.0%) | 0 (0.0%) | 4937.6 | 399.0 | 649.8 | 772.6 |

## Category Complete-Coverage Breakdown

| Category | `hybrid` | `adaptive` |
|---|---:|---:|
| `domain-relevant` | 4/10 (40.0%) | 10/10 (100.0%) |
| `metrics-generated` | 2/5 (40.0%) | 4/5 (80.0%) |
| `novel-generated` | 4/10 (40.0%) | 7/10 (70.0%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `hybrid` | false_abstention: 4, packing_drop: 3, retrieval_miss: 12 |
| `adaptive` | citation_validation_reject: 1, false_abstention: 1, traversal_stall: 4 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `live_supported_accuracy`)

- Fixed (hybrid miss, adaptive hit): **12**
- Regressed (hybrid hit, adaptive miss): **1**
- Both hit: **9**
- Both missed: **3**
- Missed escalations: **0**
- Wasted escalations: **13**
- Cost ratio (`adaptive / hybrid`, basis `live_usd`): **1.728x** (within 1.5x target: `False`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.5789`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.8683`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_hybrid` | `complete_coverage` | +0.4400 | [+0.2400, +0.6400] | 11 / 0 / 14 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.3600 | [+0.2000, +0.5400] | 11 / 0 / 14 |
| `adaptive_vs_hybrid` | `packed_tokens` | +2595.4800 | [+2330.2400, +2874.6120] | 25 / 0 / 0 |
| `adaptive_vs_hybrid` | `supported_accuracy` | +0.4400 | [+0.2000, +0.6400] | 12 / 1 / 12 |

## Generation Accuracy and Cost Accounting

| Mode | Supported accuracy | Hard accuracy | False answers | Correct abstentions | Citation validity | Mean USD | Cost per correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 10 (40.0%) | 40.0% | 0.0% | 0.0% | 100.0% | $0.009698 | 0.02424413 |
| `adaptive` | 21 (84.0%) | 84.0% | 0.0% | 0.0% | 100.0% | $0.016753 | 0.01994383 |
