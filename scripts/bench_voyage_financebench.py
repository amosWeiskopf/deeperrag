"""Re-indexes the 20 FinanceBench SEC PDFs with Voyage finance embeddings and runs 72-Q offline + 25-Q live Haiku 5.5 eval.

Designed to run on an ephemeral Hetzner server so the local workstation stays idle.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from deeperrag.config import AppConfig
from deeperrag.eval.runner import run_evaluation
from deeperrag.ingest import ingest_paths
from deeperrag.providers.embeddings import VoyageEmbedder
from deeperrag.store import IndexStore
from deeperrag.tokens import BpeTokenCounter

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark deeperrag with voyage-finance-2 on 20 FinanceBench SEC PDFs.")
    parser.add_argument("--embed-model", default="voyage-finance-2")
    parser.add_argument("--db", default=".rag/financebench/fb20_voyage.sqlite3")
    parser.add_argument("--live", action="store_true", help="Also run 25-Q live claude-haiku-5-5 recorded-cassette eval.")
    parser.add_argument("--max-eval-usd", type=float, default=1.20)
    args = parser.parse_args()

    pdf_dir = REPO_ROOT / ".rag" / "financebench" / "pdfs"
    if not pdf_dir.exists() or not list(pdf_dir.glob("*.pdf")):
        raise SystemExit(f"Missing PDFs in {pdf_dir}. Run `python scripts/setup_financebench.py` first.")

    cfg = AppConfig()
    cfg.storage.db_path = args.db
    cfg.embeddings.provider = "voyage"
    cfg.embeddings.model_name = args.embed_model
    cfg.embeddings.batch_size = 64

    db_path = REPO_ROOT / args.db
    tc = BpeTokenCounter()
    embedder = VoyageEmbedder(model_name=args.embed_model, batch_size=64)
    store = IndexStore(db_path, cfg)

    try:
        st = store.status_summary()
        if st["documents"] < 20:
            t0 = time.monotonic()
            pdfs = sorted(pdf_dir.glob("*.pdf"))
            print(f"Ingesting {len(pdfs)} FinanceBench SEC PDFs with {args.embed_model}...")
            rep = ingest_paths(pdf_dir, store, embedder, tc, cfg)
            dt = time.monotonic() - t0
            rate = 0.06 if "3.5" in args.embed_model else 0.12
            voyage_usd = embedder.total_tokens_used * rate / 1_000_000.0
            ingested = rep.docs_added + rep.docs_updated
            print(
                f"Ingested {ingested} docs, {rep.nodes_created} nodes in {dt:.1f}s "
                f"(Voyage tokens={embedder.total_tokens_used:,}, est_usd=${voyage_usd:.4f})"
            )
            (REPO_ROOT / "eval" / "results_financebench_voyage_offline").mkdir(parents=True, exist_ok=True)
            (REPO_ROOT / "eval" / "results_financebench_voyage_offline" / "ingest_cost.json").write_text(
                json.dumps(
                    {
                        "embed_model": args.embed_model,
                        "documents": ingested,
                        "nodes": rep.nodes_created,
                        "ingest_seconds": round(dt, 2),
                        "voyage_tokens": embedder.total_tokens_used,
                        "voyage_usd": round(voyage_usd, 6),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            print(f"Reusing existing {args.embed_model} index ({st['documents']} docs, {st['vectors']} vectors).")

        # 1. Offline 72-question retrieval eval ($0 LLM spend, tiny query-embedding spend)
        cfg_off = cfg.model_copy(deep=True)
        cfg_off.models.provider = "offline"
        print("\n=== Running 72-question offline retrieval benchmark with voyage-finance-2 ===")
        s72 = run_evaluation(
            dataset_path=REPO_ROOT / "eval" / "financebench_20_all.jsonl",
            store=store,
            config=cfg_off,
            modes=["dense", "hybrid", "adaptive"],
            out_dir=REPO_ROOT / "eval" / "results_financebench_voyage_offline",
        )
        for m in ("dense", "hybrid", "adaptive"):
            ms = s72["modes"][m]
            print(
                f"  {m:10s} | cov={ms['complete_coverage_count']}/72 ({ms['complete_coverage_pct']:5.1f}%) "
                f"| rec={ms['evidence_recall_mean']:.3f} | tok={ms['mean_packed_tokens']:.0f} | p95={ms['warm_p95_ms']:.0f}ms"
            )

        if args.live:
            cfg_live = cfg.model_copy(deep=True)
            cfg_live.models.provider = "anthropic"
            cfg_live.models.answer_model = "claude-haiku-5-5"
            cfg_live.models.planner_model = "claude-haiku-5-5"
            out_live = REPO_ROOT / "eval" / "results_financebench_voyage_haiku55"
            cass_path = out_live / "live.cassette.jsonl"
            print("\n=== Running 25-question live claude-haiku-5-5 benchmark with voyage-finance-2 ===")
            s25 = run_evaluation(
                dataset_path=REPO_ROOT / "eval" / "financebench_20_live30.jsonl",
                store=store,
                config=cfg_live,
                modes=["dense", "hybrid", "adaptive"],
                out_dir=out_live,
                max_eval_usd=args.max_eval_usd,
                record_cassettes=cass_path,
            )
            for m in ("dense", "hybrid", "adaptive"):
                ms = s25["modes"][m]
                lm = ms["live_metrics"]
                print(
                    f"  {m:10s} | cov={ms['complete_coverage_count']}/25 ({ms['complete_coverage_pct']:5.1f}%) "
                    f"| acc={lm['supported_accuracy_count']}/25 ({lm['supported_accuracy_pct']:5.1f}%) "
                    f"| mean_usd=${lm['mean_live_cost_usd']:.4f}"
                )
    finally:
        embedder.close()
        store.close()


if __name__ == "__main__":
    main()
