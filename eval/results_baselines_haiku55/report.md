# Head-to-Head FinanceBench SEC Benchmark (20 Real Public Filings, 2,954 Pages)

All systems use the exact same 20 public SEC PDFs, PyMuPDF text, `BAAI/bge-small-en-v1.5` CPU embeddings, and live `claude-haiku-5-5`.

| System | 72-Q Gold-Page Coverage | 25-Q Gold-Page Coverage | 25-Q Live Haiku 5.5 Accuracy | Confident Wrong Answers | Verbatim Citation Gate | Mean USD / Query | Cost / Correct USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| LangChain Default (`RecursiveCharacterTextSplitter` 1000/200) | 29/72 (40.3%) | 8/25 (32.0%) | 9/25 (36.0%) | 3/25 (12.0%) | 0.0% (unverified) | $0.0072 | $0.0199 |
| LlamaIndex Default (`SentenceSplitter` 512/50) | 25/72 (34.7%) | 8/25 (32.0%) | 12/25 (48.0%) | 2/25 (8.0%) | 0.0% (unverified) | $0.0101 | $0.0210 |
| Naive Chunked Hybrid (BM25 + Dense RRF) | 25/72 (34.7%) | 8/25 (32.0%) | 9/25 (36.0%) | 1/25 (4.0%) | 0.0% (unverified) | $0.0067 | $0.0187 |
| **`deeperrag` (`hybrid`)** | 36/72 (50.0%) | 13/25 (52.0%) | 12/25 (48.0%) | 1/25 (4.0%) | 100.0% + PDF bbox | $0.0096 | $0.0200 |
| **`deeperrag` (`adaptive`)** | **39/72 (54.2%)** | **15/25 (60.0%)** | **14/25 (56.0%)** | **2/25 (8.0%)** | **100.0% + PDF bbox** | **$0.0132** | **$0.0236** |
| Full-Doc Context Stuffing (cost ref) | n/a | n/a | exceeds 200K on 4/25 | unverified | 0.0% | $0.1266 | n/a |

## Paired Bootstrap 95% Confidence Intervals (`deeperrag adaptive` vs Baselines, 5,000 resamples)

| Comparison | Metric | Diff | 95% CI | Won / Lost / Tied |
|---|---|---:|---|---|
| `deeperrag_adaptive_vs_langchain_dense` | `live_accuracy` | +0.2000 | [-0.0400, +0.4400] | 7 / 2 / 16 |
| `deeperrag_adaptive_vs_langchain_dense` | `coverage_25` | +0.2800 | [+0.0400, +0.5200] | 9 / 2 / 14 |
| `deeperrag_adaptive_vs_llamaindex_dense` | `live_accuracy` | +0.0800 | [-0.1600, +0.3200] | 5 / 3 / 17 |
| `deeperrag_adaptive_vs_llamaindex_dense` | `coverage_25` | +0.2800 | [+0.0400, +0.5200] | 9 / 2 / 14 |
| `deeperrag_adaptive_vs_naive_hybrid` | `live_accuracy` | +0.2000 | [-0.0400, +0.4400] | 7 / 2 / 16 |
| `deeperrag_adaptive_vs_naive_hybrid` | `coverage_25` | +0.2800 | [+0.0400, +0.5200] | 9 / 2 / 14 |
