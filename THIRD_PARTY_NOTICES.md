# Third-Party Notices and Licensing

`deeperrag` original source code in `src/deeperrag/`, `tests/`, `scripts/`, `fixtures/`, and `eval/corpus/` is licensed under the MIT License (see `LICENSE`).

`deeperrag` depends on third-party libraries, optional extensions, public pretrained models, and benchmark datasets whose own licenses govern their use and redistribution.

## Core Runtime Dependencies (`pyproject.toml`)

| Package | Author / Project | License | Notes |
|---|---|---|---|
| `pymupdf` (PyMuPDF / MuPDF) | Artifex Software, Inc. | **GNU AGPL-3.0 or Artifex Commercial License** | Default PDF parser backend. Deployments using PyMuPDF are subject to AGPL-3.0 unless covered by a commercial license from Artifex Software. |
| `fastembed` | Qdrant | Apache-2.0 | Local CPU ONNX embedding and optional reranking runtime. |
| `httpx` | Encode OSS Ltd. | BSD-3-Clause | HTTP client for Anthropic, OpenAI-compatible, and Voyage APIs. |
| `numpy` | NumPy Developers | BSD-3-Clause | Contiguous float32 and int8 vector operations. |
| `pydantic` | Pydantic Services Inc. | MIT | Typed configuration and data schemas. |
| `tiktoken` | OpenAI | MIT | Local BPE tokenization (`cl100k_base`). |

Key transitive runtime packages include `onnxruntime` (Microsoft, MIT), `tokenizers` and `huggingface-hub` (Hugging Face, Apache-2.0), `certifi` (MPL-2.0), and `tqdm` (MPL-2.0 / MIT).

## Optional Extras (`pyproject.toml`)

| Extra | Package | Author / Project | License |
|---|---|---|---|
| `--extra ann` | `usearch` | Unum Cloud | Apache-2.0 |
| `--extra ocr` | `docling` | IBM Research / LF AI & Data | MIT |
| `--extra bench` | `langchain-text-splitters` | LangChain, Inc. | MIT |
| `--extra bench` | `llama-index-core` | LlamaIndex, Inc. | MIT |
| `--extra dev` | `pytest` | pytest-dev | MIT |

## Default Pretrained Model

- `BAAI/bge-small-en-v1.5` by Beijing Academy of Artificial Intelligence (BAAI), licensed under the **MIT License** (`https://huggingface.co/BAAI/bge-small-en-v1.5`). Downloaded locally on first run; weights are not redistributed in this repository.

## Benchmark Datasets and External Filings

- **FinanceBench (`eval/financebench_20_all.jsonl`, `eval/financebench_20_live30.jsonl`, and derived evaluation reports in `eval/results_financebench_*` and `eval/results_baselines_haiku55`)**:
  - Original dataset by **Patronus AI** (Pranab Islam, Anand Kannappan, Douwe Kiela, Rebecca Qian, Nino Scherrer, Bertie Vidgen, 2023, *FinanceBench: A New Benchmark for Financial Question Answering*, `arXiv:2311.11944`, `https://github.com/patronus-ai/financebench`, `https://huggingface.co/datasets/PatronusAI/financebench`).
  - Licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)** (`https://creativecommons.org/licenses/by-nc/4.0/`).
  - **Scope carve-out**: These evaluation files are **not** covered by `deeperrag`'s MIT License; they remain subject to CC BY-NC 4.0 (non-commercial evaluation and research use only) and are excluded from built PyPI wheels and source distributions.
  - **Modifications made**: Filtered the 150-question open-source set down to 72 questions spanning 20 filings (plus a 25-question stratified subset), resolved 1-indexed physical PDF page numbers, and added deterministic grading hints (`expected_facts` and `required_evidence`).
  - **Source SEC PDFs**: The 20 underlying corporate 10-K, 10-Q, 8-K, and earnings PDFs are public U.S. SEC filings; they are not committed to this repository and are downloaded on demand by `scripts/setup_financebench.py`.

## Architectural References

- **VectifyAI/PageIndex** (`https://github.com/VectifyAI/PageIndex`): Referenced during design as structural inspiration for hierarchical document outlines and coarse-to-fine tree navigation. `deeperrag` is an independent clean-room implementation containing no PageIndex source code.
