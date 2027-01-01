# FinanceBench Evaluation Data Notice (CC BY-NC 4.0)

`deeperrag`'s real-world SEC benchmark evaluates against the open-source **FinanceBench** dataset created by **Patronus AI**:

- Source repository: `https://github.com/patronus-ai/financebench`
- Hugging Face dataset: `https://huggingface.co/datasets/PatronusAI/financebench`
- Paper: Pranab Islam, Anand Kannappan, Douwe Kiela, Rebecca Qian, Nino Scherrer, Bertie Vidgen (2023), *FinanceBench: A New Benchmark for Financial Question Answering*, `arXiv:2311.11944`
- License: **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** (`https://creativecommons.org/licenses/by-nc/4.0/`)

## Redistribution and Scope

- The Patronus AI dataset files (`financebench_open_source.jsonl`, `eval/financebench_20_all.jsonl`, `eval/financebench_20_live30.jsonl`) and public SEC EDGAR PDFs are **not** redistributed in this repository. Running `python scripts/setup_financebench.py` downloads them directly from `patronus-ai/financebench` and applies our original grading-hint overlay (`eval/financebench_grading_patches.json`).
- Question excerpts quoted inside committed evaluation artifacts (`eval/results_financebench_*` and `eval/results_baselines_haiku55`) are carved out from `deeperrag`'s MIT License, remain licensed under CC BY-NC 4.0 for non-commercial benchmarking and research only, and are excluded from PyPI wheels and source distributions.

## Required Citation

```bibtex
@misc{islam2023financebench,
  title={FinanceBench: A New Benchmark for Financial Question Answering},
  author={Pranab Islam and Anand Kannappan and Douwe Kiela and Rebecca Qian and Nino Scherrer and Bertie Vidgen},
  year={2023},
  eprint={2311.11944},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```
