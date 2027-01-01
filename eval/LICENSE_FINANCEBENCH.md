# FinanceBench Evaluation Data Notice (CC BY-NC 4.0)

The files `eval/financebench_20_all.jsonl` and `eval/financebench_20_live30.jsonl` (and question excerpts quoted in `eval/results_financebench_*` and `eval/results_baselines_haiku55`) are adapted from the open-source **FinanceBench** dataset created by **Patronus AI**:

- Source repository: `https://github.com/patronus-ai/financebench`
- Hugging Face dataset: `https://huggingface.co/datasets/PatronusAI/financebench`
- Paper: Pranab Islam, Anand Kannappan, Douwe Kiela, Rebecca Qian, Nino Scherrer, Bertie Vidgen (2023), *FinanceBench: A New Benchmark for Financial Question Answering*, `arXiv:2311.11944`
- License: **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** (`https://creativecommons.org/licenses/by-nc/4.0/`)

These evaluation files are carved out from `deeperrag`'s MIT License and remain licensed under CC BY-NC 4.0 for non-commercial benchmarking and research only.

## Modifications Made

1. Selected a 20-filing subset (72 questions in `financebench_20_all.jsonl` and a 25-question stratified subset in `financebench_20_live30.jsonl`) from the 150-question open-source release.
2. Verified 1-indexed physical PDF page offsets against the downloaded SEC filings.
3. Added structured deterministic grading fields (`expected_facts` and `required_evidence`) for automated evaluation.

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
