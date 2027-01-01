# Adaptive Hierarchical RAG Evaluation Report

- Adapter type: `live` (`live chat model`)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Tokenizer: `tiktoken:cl100k_base`
- Config SHA-256: `971dfbd768217145`
- Dataset SHA-256: `526ec1654ac7fa2e`
- Corpus SHA-256: `c0bd792ac06d3080`

## Overall Retrieval, Routing, and Latency Comparison

| Mode | N | Evidence recall | Complete coverage | Hard coverage | Escalation rate | Direct fast path | Mean packed tok | Warm p50 ms | Warm p95 ms | Cold p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 25 | 0.520 | 11/25 (44.0%) | 11/25 (44.0%) | 0/25 (0.0%) | 0 (0.0%) | 2221.0 | 323.6 | 445.3 | 494.6 |
| `adaptive` | 25 | 0.920 | 23/25 (92.0%) | 23/25 (92.0%) | 25/25 (100.0%) | 0 (0.0%) | 5162.2 | 757.8 | 1226.2 | 1589.5 |

## Category Complete-Coverage Breakdown

| Category | `hybrid` | `adaptive` |
|---|---:|---:|
| `domain-relevant` | 4/10 (40.0%) | 10/10 (100.0%) |
| `metrics-generated` | 2/5 (40.0%) | 5/5 (100.0%) |
| `novel-generated` | 5/10 (50.0%) | 8/10 (80.0%) |

## Root-Cause Failure Taxonomy

| Mode | Failure buckets |
|---|---|
| `hybrid` | false_abstention: 3, packing_drop: 3, retrieval_miss: 11 |
| `adaptive` | citation_validation_reject: 1, traversal_stall: 2 |

## Paired Comparison: `hybrid` vs `adaptive` (basis: `live_supported_accuracy`)

- Fixed (hybrid miss, adaptive hit): **11**
- Regressed (hybrid hit, adaptive miss): **0**
- Both hit: **13**
- Both missed: **1**
- Missed escalations: **0**
- Wasted escalations: **14**
- Cost ratio (`adaptive / hybrid`, basis `live_usd`): **1.782x** (within 1.5x target: `False`)
- Empirical break-even escalation rate `p` for 1.0x hybrid: `0.5612`
- Empirical break-even escalation rate `p` for 1.5x hybrid: `0.8418`

## Paired Bootstrap 95% Confidence Intervals (5,000 resamples)

| Comparison | Metric | Diff (adaptive - baseline) | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `adaptive_vs_hybrid` | `complete_coverage` | +0.4800 | [+0.2800, +0.6800] | 12 / 0 / 13 |
| `adaptive_vs_hybrid` | `evidence_recall` | +0.4000 | [+0.2200, +0.5800] | 12 / 0 / 13 |
| `adaptive_vs_hybrid` | `packed_tokens` | +2941.2800 | [+2722.3880, +3138.3240] | 25 / 0 / 0 |
| `adaptive_vs_hybrid` | `supported_accuracy` | +0.4400 | [+0.2400, +0.6400] | 11 / 0 / 14 |

## Generation Accuracy and Cost Accounting

| Mode | Supported accuracy | Hard accuracy | False answers | Correct abstentions | Citation validity | Mean USD | Cost per correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 13 (52.0%) | 52.0% | 0.0% | 0.0% | 100.0% | $0.009861 | 0.01896358 |
| `adaptive` | 24 (96.0%) | 96.0% | 0.0% | 0.0% | 100.0% | $0.017572 | 0.01830394 |
