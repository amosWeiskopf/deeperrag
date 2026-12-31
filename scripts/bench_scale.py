"""Reproducible vector scale benchmark across 10K, 100K, 500K, and 1M vectors (numpy vs int8 vs usearch).

Generates clustered semantic-manifold unit embeddings (document centroids + local chunk variance,
matching real transformer embedding cosine distributions) so HNSW recall reflects real-world workloads.

Run on a workstation or ephemeral cloud box with >= 8 GB RAM:
  uv sync --extra ann
  python scripts/bench_scale.py --sizes 10000,100000,500000,1000000 --dim 384 --out eval/results_scale
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from deeperrag.vector_index import (
    Int8QuantizedVectorIndex,
    NumpyVectorIndex,
    USearchHnswVectorIndex,
    is_usearch_available,
)


def _eval_backend(
    name: str,
    idx: Any,
    queries: np.ndarray,
    exact_top10: list[set[str]],
    scoped_doc: str,
) -> dict[str, Any]:
    # Warmup
    _ = idx.search(queries[0], None, None, 10)

    lat_unfiltered: list[float] = []
    recalls: list[float] = []
    for qi, q in enumerate(queries):
        t0 = time.monotonic()
        hits = idx.search(q, None, None, 10)
        lat_unfiltered.append((time.monotonic() - t0) * 1000.0)
        got = {nid for nid, _ in hits}
        recalls.append(len(got & exact_top10[qi]) / 10.0)

    lat_scoped: list[float] = []
    for q in queries[:10]:
        t0 = time.monotonic()
        _ = idx.search(q, {scoped_doc}, {"leaf"}, 10)
        lat_scoped.append((time.monotonic() - t0) * 1000.0)

    return {
        "backend": name,
        "memory_mb": round(idx.memory_bytes() / (1024 * 1024), 2),
        "recall_at_10": round(float(np.mean(recalls)), 4),
        "p50_ms": round(float(np.percentile(lat_unfiltered, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_unfiltered, 95)), 2),
        "scoped_p95_ms": round(float(np.percentile(lat_scoped, 95)), 2),
    }


def _generate_clustered_embeddings(
    rng: np.random.Generator,
    n: int,
    dim: int,
    n_queries: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """Builds realistic clustered embeddings (topic centroids + per-chunk perturbation, top-1 cos around 0.72 to 0.85)."""
    n_docs = max(20, n // 500)
    n_topics = min(512, max(32, n_docs // 2))
    # Shared low-rank topic centroids (intrinsic manifold structure like real BGE/Voyage embeddings)
    topics = rng.standard_normal((n_topics, dim)).astype(np.float32)
    topics /= np.linalg.norm(topics, axis=1, keepdims=True)
    # Each document blends a primary topic + doc-specific signature
    doc_topic = np.arange(n_docs) % n_topics
    doc_noise = rng.standard_normal((n_docs, dim)).astype(np.float32)
    doc_noise /= np.linalg.norm(doc_noise, axis=1, keepdims=True)
    doc_centroids = 0.72 * topics[doc_topic] + 0.69 * doc_noise
    doc_centroids /= np.linalg.norm(doc_centroids, axis=1, keepdims=True)

    doc_idx_arr = np.arange(n, dtype=np.int64) % n_docs
    mat = np.empty((n, dim), dtype=np.float32)
    blk = 50_000
    for s in range(0, n, blk):
        e = min(n, s + blk)
        local_noise = rng.standard_normal((e - s, dim)).astype(np.float32)
        local_noise /= np.linalg.norm(local_noise, axis=1, keepdims=True)
        # 0.78 centroid + 0.62 chunk variance -> realistic semantic neighborhoods
        chunk = 0.78 * doc_centroids[doc_idx_arr[s:e]] + 0.62 * local_noise
        chunk /= np.linalg.norm(chunk, axis=1, keepdims=True)
        mat[s:e] = chunk

    # Queries target random existing chunks with natural query-to-passage paraphrase shift
    q_targets = rng.integers(0, n, size=n_queries)
    q_noise = rng.standard_normal((n_queries, dim)).astype(np.float32)
    q_noise /= np.linalg.norm(q_noise, axis=1, keepdims=True)
    queries = 0.80 * mat[q_targets] + 0.60 * q_noise
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    node_ids = [f"n_{i:07d}" for i in range(n)]
    doc_ids = [f"doc_{int(d)}" for d in doc_idx_arr]
    node_types = ["leaf" for _ in range(n)]
    return mat, queries, node_ids, doc_ids, node_types


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark deeperrag vector backends up to 1M vectors.")
    parser.add_argument("--sizes", default="10000,100000,500000,1000000")
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--queries", type=int, default=25)
    parser.add_argument("--out", default="eval/results_scale")
    args = parser.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    has_usearch = is_usearch_available()
    print(f"Scale benchmark (clustered manifold): sizes={sizes}, dim={args.dim}, usearch_available={has_usearch}")

    rng = np.random.default_rng(42)
    results: list[dict[str, Any]] = []
    for n in sizes:
        print(f"\n=== N = {n:,} vectors (dim={args.dim}) ===")
        t_gen = time.monotonic()
        mat, queries, node_ids, doc_ids, node_types = _generate_clustered_embeddings(
            rng, n, args.dim, args.queries
        )
        print(f"  Generated clustered matrix ({mat.nbytes / 1e6:.1f} MB) in {time.monotonic() - t_gen:.1f}s")

        # 1. Exact float32 NumPy
        exact = NumpyVectorIndex()
        exact.load_matrix(1, mat, node_ids, doc_ids, node_types)

        exact_top10: list[set[str]] = []
        top1_cos: list[float] = []
        lat_exact: list[float] = []
        _ = exact.search(queries[0], None, None, 10)
        for q in queries:
            t0 = time.monotonic()
            hits = exact.search(q, None, None, 10)
            lat_exact.append((time.monotonic() - t0) * 1000.0)
            exact_top10.append({nid for nid, _ in hits})
            top1_cos.append(hits[0][1])
        lat_exact_scoped: list[float] = []
        for q in queries[:10]:
            t0 = time.monotonic()
            _ = exact.search(q, {"doc_0"}, {"leaf"}, 10)
            lat_exact_scoped.append((time.monotonic() - t0) * 1000.0)

        mean_top1 = round(float(np.mean(top1_cos)), 3)
        row_exact = {
            "n_vectors": n,
            "dim": args.dim,
            "backend": "numpy_float32",
            "build_s": 0.0,
            "memory_mb": round(exact.memory_bytes() / (1024 * 1024), 2),
            "recall_at_10": 1.0,
            "p50_ms": round(float(np.percentile(lat_exact, 50)), 2),
            "p95_ms": round(float(np.percentile(lat_exact, 95)), 2),
            "scoped_p95_ms": round(float(np.percentile(lat_exact_scoped, 95)), 2),
            "mean_top1_cos": mean_top1,
        }
        results.append(row_exact)
        print(
            f"  numpy_float32  | ram={row_exact['memory_mb']:7.1f} MB | p50={row_exact['p50_ms']:6.2f} ms "
            f"| p95={row_exact['p95_ms']:6.2f} ms | scoped_p95={row_exact['scoped_p95_ms']:5.2f} ms "
            f"| recall@10=1.000 (top1_cos={mean_top1})"
        )

        # 2. Zero-dep Int8 Quantized NumPy
        t0 = time.monotonic()
        qidx = Int8QuantizedVectorIndex()
        qidx.load_matrix(1, mat, node_ids, doc_ids, node_types)
        build_i8 = round(time.monotonic() - t0, 2)
        m_i8 = _eval_backend("int8_quantized", qidx, queries, exact_top10, "doc_0")
        m_i8["n_vectors"] = n
        m_i8["dim"] = args.dim
        m_i8["build_s"] = build_i8
        results.append(m_i8)
        print(
            f"  int8_quantized | ram={m_i8['memory_mb']:7.1f} MB | p50={m_i8['p50_ms']:6.2f} ms "
            f"| p95={m_i8['p95_ms']:6.2f} ms | scoped_p95={m_i8['scoped_p95_ms']:5.2f} ms "
            f"| recall@10={m_i8['recall_at_10']:.3f} | build={build_i8}s"
        )
        del qidx

        # 3. Optional USearch HNSW (f16)
        if has_usearch:
            t0 = time.monotonic()
            hnsw = USearchHnswVectorIndex(dtype="f16", connectivity=16, expansion_add=128, expansion_search=128)
            hnsw.load_matrix(1, mat, node_ids, doc_ids, node_types)
            build_u = round(time.monotonic() - t0, 2)
            hnsw_only_mb = round(getattr(hnsw._index, "memory_usage", 0) / (1024 * 1024), 2)
            m_u = _eval_backend("usearch_hnsw_f16", hnsw, queries, exact_top10, "doc_0")
            m_u["n_vectors"] = n
            m_u["dim"] = args.dim
            m_u["build_s"] = build_u
            m_u["hnsw_graph_mb"] = hnsw_only_mb
            results.append(m_u)
            print(
                f"  usearch_hnsw   | graph={hnsw_only_mb:6.1f} MB | p50={m_u['p50_ms']:6.2f} ms "
                f"| p95={m_u['p95_ms']:6.2f} ms | scoped_p95={m_u['scoped_p95_ms']:5.2f} ms "
                f"| recall@10={m_u['recall_at_10']:.3f} | build={build_u}s"
            )
            del hnsw

        del exact, mat

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    md = [
        "# Vector Scale Benchmark (384-dim Clustered Embeddings, 10K to 1M Vectors)",
        "",
        "| Vectors | Backend | Index RAM (MB) | Build (s) | Recall@10 vs Exact | Warm p50 (ms) | Warm p95 (ms) | Scoped 1-Doc p95 (ms) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        ram_str = f"{r['hnsw_graph_mb']:.1f} (graph)" if "hnsw_graph_mb" in r else f"{r['memory_mb']:.1f}"
        md.append(
            f"| {r['n_vectors']:,} | `{r['backend']}` | {ram_str} | {r['build_s']:.1f} | "
            f"{r['recall_at_10']:.3f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['scoped_p95_ms']:.2f} |"
        )
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote scale benchmark to {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
