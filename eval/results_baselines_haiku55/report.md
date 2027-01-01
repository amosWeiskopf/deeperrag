# Head-to-Head FinanceBench SEC Benchmark (20 Real Public Filings, 2,954 Pages)

All systems use the exact same 20 public SEC PDFs, pypdfium2 text, `BAAI/bge-small-en-v1.5` CPU embeddings, and live `claude-haiku-5-5`.

| System | 72-Q Gold-Page Coverage | 25-Q Gold-Page Coverage | 25-Q Live Haiku 5.5 Accuracy | Confident Wrong Answers | Verbatim Citation Gate | Mean USD / Query | Cost / Correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| LangChain Default (`RecursiveCharacterTextSplitter` 1000/200) | 30/72 (41.7%) | 8/25 (32.0%) | 10/25 (40.0%) | 1/25 (4.0%) | 0.0% (unverified) | $0.0071 | $0.0179 |
| LlamaIndex Default (`SentenceSplitter` 512/50) | 25/72 (34.7%) | 8/25 (32.0%) | 12/25 (48.0%) | 2/25 (8.0%) | 0.0% (unverified) | $0.0098 | $0.0203 |
| Naive Chunked Hybrid (BM25 + Dense RRF) | 25/72 (34.7%) | 8/25 (32.0%) | 10/25 (40.0%) | 2/25 (8.0%) | 0.0% (unverified) | $0.0065 | $0.0163 |
| **`deeperrag` (`hybrid`)** | 40/72 (55.6%) | 11/25 (44.0%) | 13/25 (52.0%) | 0/25 (0.0%) | 100.0% + PDF bbox | $0.0099 | $0.0190 |
| **`deeperrag` (`adaptive`)** | **60/72 (83.3%)** | **23/25 (92.0%)** | **24/25 (96.0%)** | **1/25 (4.0%)** | **100.0% + PDF bbox** | **$0.0176** | **$0.0183** |
| Full-Doc Context Stuffing (cost ref) | n/a | n/a | exceeds 200K on 4/25 | unverified | 0.0% | $0.1244 | n/a |

## Paired Bootstrap 95% Confidence Intervals (`deeperrag adaptive` vs Baselines, 5,000 resamples)

| Comparison | Metric | Diff | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `deeperrag_adaptive_vs_langchain_dense` | `live_accuracy` | +0.5600 | [+0.3600, +0.7600] | 14 / 0 / 11 |
| `deeperrag_adaptive_vs_langchain_dense` | `coverage_25` | +0.6000 | [+0.3600, +0.8000] | 16 / 1 / 8 |
| `deeperrag_adaptive_vs_llamaindex_dense` | `live_accuracy` | +0.4800 | [+0.2800, +0.6800] | 12 / 0 / 13 |
| `deeperrag_adaptive_vs_llamaindex_dense` | `coverage_25` | +0.6000 | [+0.3600, +0.8000] | 16 / 1 / 8 |
| `deeperrag_adaptive_vs_naive_hybrid` | `live_accuracy` | +0.5600 | [+0.3600, +0.7600] | 14 / 0 / 11 |
| `deeperrag_adaptive_vs_naive_hybrid` | `coverage_25` | +0.6000 | [+0.3600, +0.8000] | 16 / 1 / 8 |
