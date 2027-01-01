# Third-Party Notices and Licensing

`deeperrag` original source code in `src/deeperrag/`, `tests/`, `scripts/`, `fixtures/`, and synthetic `eval/corpus/` is licensed under the **MIT License** (see `LICENSE`).

All 6 core runtime dependencies and all optional extras use permissive open-source licenses (MIT, BSD-3-Clause, or Apache-2.0), with zero AGPL, GPL, or LGPL dependencies.

## Core Runtime Dependencies (`pyproject.toml`)

| Package | Author / Project | License | Role |
|---|---|---|---|
| `pypdfium2` (PDFium) | pypdfium2-team / Google PDFium | Apache-2.0 / BSD-3-Clause | Permissive layout-aware PDF text, bounding-box, image, and vector path extraction. |
| `fastembed` | Qdrant | Apache-2.0 | Local CPU ONNX embedding and optional reranking runtime. |
| `httpx` | Encode OSS Ltd. | BSD-3-Clause | HTTP client for Anthropic, OpenAI-compatible, and Voyage APIs. |
| `numpy` | NumPy Developers | BSD-3-Clause | Contiguous float32 and int8 vector operations. |
| `pydantic` | Pydantic Services Inc. | MIT | Typed configuration and data schemas. |
| `tiktoken` | OpenAI | MIT | Local BPE tokenization (`cl100k_base`). |

Key transitive runtime packages include `onnxruntime` (Microsoft, MIT), `pillow` (HPND / MIT-CMU), `tokenizers` and `huggingface-hub` (Hugging Face, Apache-2.0), `certifi` (MPL-2.0), and `tqdm` (MPL-2.0 / MIT).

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

- **FinanceBench (evaluation results in `eval/results_financebench_*` and `eval/results_baselines_haiku55`)**:
  - Original dataset by **Patronus AI** (Pranab Islam, Anand Kannappan, Douwe Kiela, Rebecca Qian, Nino Scherrer, Bertie Vidgen, 2023, *FinanceBench: A New Benchmark for Financial Question Answering*, `arXiv:2311.11944`, `https://github.com/patronus-ai/financebench`, `https://huggingface.co/datasets/PatronusAI/financebench`).
  - Licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)** (`https://creativecommons.org/licenses/by-nc/4.0/`).
  - **No dataset redistribution**: The Patronus AI dataset files (`financebench_open_source.jsonl`, `financebench_20_all.jsonl`, `financebench_20_live30.jsonl`) and public SEC EDGAR PDFs are **not** committed to this repository; `scripts/setup_financebench.py` downloads them directly from Patronus AI's GitHub on demand and applies our original grading-hint overlay (`eval/financebench_grading_patches.json`).
  - **Scope carve-out**: Any question excerpts appearing inside committed benchmark logs (`eval/results_financebench_*`, `eval/results_baselines_haiku55`) remain subject to Patronus AI's CC BY-NC 4.0 license (non-commercial evaluation and research only) and are excluded from built PyPI wheels and source distributions. See `eval/LICENSE_FINANCEBENCH.md` for full citation details.

## Architectural References

- **VectifyAI/PageIndex** (`https://github.com/VectifyAI/PageIndex`): Referenced during design as structural inspiration for hierarchical document outlines and coarse-to-fine tree navigation. `deeperrag` is an independent clean-room implementation containing no PageIndex source code.
