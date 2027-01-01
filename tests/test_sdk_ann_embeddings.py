"""Tests for DeeperRAG Python SDK, Int8/USearch scalable vector indexes, and Voyage/OpenAI embedders."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from deeperrag import DeeperRAG, ScopeFilter
from deeperrag.config import AppConfig
from deeperrag.providers.embeddings import (
    DeterministicTestEmbedder,
    OpenAICompatibleEmbedder,
    VoyageEmbedder,
)
from deeperrag.vector_index import (
    Int8QuantizedVectorIndex,
    NumpyVectorIndex,
    USearchHnswVectorIndex,
    build_vector_index,
    is_usearch_available,
)


def test_python_sdk_end_to_end(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy_v1.md").write_text(
        "# Security Policy v1\n\n"
        "## Log Retention\n\n"
        "Standard audit logs are retained for 30 days. Enterprise logs are retained for 90 days.\n",
        encoding="utf-8",
    )
    (docs / "policy_v2.md").write_text(
        "# Security Policy v2\n\n"
        "## Log Retention\n\n"
        "Standard audit logs are retained for 60 days. Enterprise logs are retained for 180 days.\n",
        encoding="utf-8",
    )

    db = tmp_path / "sdk.sqlite3"
    with DeeperRAG(
        db,
        provider="offline",
        embed_provider="test_deterministic",
        vector_backend="int8",
    ) as rag:
        rep = rag.ingest(docs)
        assert rep.docs_added == 2

        st = rag.status(health=True)
        assert st["documents"] == 2
        assert st["vector_backend"] == "int8"
        assert "health" in st and 0 <= st["health"]["health_score"] <= 100

        cards = rag.find_docs("Security Policy v2", k=2)
        assert cards

        pack = rag.context("How long are Enterprise logs retained?", budget=1200)
        assert pack.items and pack.token_count <= 1200

        resp = rag.ask("How long are Enterprise logs retained?", mode="adaptive")
        assert resp.status == "answered"
        assert resp.citations

        plan = rag.plan_read(str(docs / "policy_v1.md"), chunk_tokens=1000)
        assert len(plan) >= 1
        chunk = rag.read_chunk(str(docs / "policy_v1.md"), 0, chunk_tokens=1000)
        assert chunk is not None and chunk["spans"]

        diff = rag.diff(str(docs / "policy_v1.md"), str(docs / "policy_v2.md"))
        assert diff["modified"] or diff["added"]

        assert rag.delete(str(docs / "policy_v1.md")) is True
        assert rag.status()["documents"] == 1


def test_int8_quantized_vector_index_recall_ram_and_filtering() -> None:
    rng = np.random.default_rng(7)
    n, dim = 4000, 128
    raw = rng.standard_normal((n, dim)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    node_ids = [f"n_{i:05d}" for i in range(n)]
    doc_ids = [f"doc_{i % 20}" for i in range(n)]
    node_types = ["leaf" if i % 5 != 0 else "section" for i in range(n)]
    rows = [(node_ids[i], doc_ids[i], node_types[i], raw[i].tobytes()) for i in range(n)]

    exact = NumpyVectorIndex()
    exact.load(1, dim, rows)
    qidx = Int8QuantizedVectorIndex(block_size=1024)
    qidx.load(1, dim, rows)

    assert qidx.memory_bytes() < exact.memory_bytes() * 0.30
    assert qidx.backend_name == "int8"

    # Recall@10 over 20 random queries
    recalls: list[float] = []
    for _ in range(20):
        q = rng.standard_normal(dim).astype(np.float32)
        q /= np.linalg.norm(q)
        top_exact = {nid for nid, _ in exact.search(q, None, None, 10)}
        top_int8 = {nid for nid, _ in qidx.search(q, None, None, 10)}
        recalls.append(len(top_exact & top_int8) / 10.0)
    assert float(np.mean(recalls)) >= 0.95

    # Filtered scoped search
    q = rng.standard_normal(dim).astype(np.float32)
    q /= np.linalg.norm(q)
    scoped_hits = qidx.search(q, {"doc_3"}, {"leaf"}, 8)
    assert len(scoped_hits) == 8
    idx_by_id = {nid: i for i, nid in enumerate(node_ids)}
    for nid, _ in scoped_hits:
        assert doc_ids[idx_by_id[nid]] == "doc_3"
        assert node_types[idx_by_id[nid]] == "leaf"

    # Auto threshold switches above ann_threshold
    auto_small = build_vector_index("auto", node_count=100, ann_threshold=500)
    auto_big = build_vector_index("auto", node_count=1000, ann_threshold=500)
    assert auto_small.backend_name == "numpy"
    assert auto_big.backend_name in ("usearch", "int8")


@pytest.mark.skipif(not is_usearch_available(), reason="Optional usearch extra not installed")
def test_usearch_hnsw_vector_index_filtered_and_persisted(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n, dim = 2500, 64
    raw = rng.standard_normal((n, dim)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    node_ids = [f"n_{i:05d}" for i in range(n)]
    doc_ids = [f"doc_{i % 25}" for i in range(n)]
    node_types = ["leaf" for _ in range(n)]

    sidecar = tmp_path / "test.sqlite3"
    hnsw = USearchHnswVectorIndex(sidecar_base_path=sidecar)
    hnsw.load_matrix(1, raw, node_ids, doc_ids, node_types)
    assert (tmp_path / "test.sqlite3.usearch.g1").exists()

    q = raw[42]
    hits = hnsw.search(q, None, None, 5)
    assert hits[0][0] == "n_00042"

    # Narrow 1-doc filter triggers exact fallback if HNSW over-fetch has few hits
    scoped = hnsw.search(q, {"doc_17"}, {"leaf"}, 8)
    assert len(scoped) == 8
    idx_by_id = {nid: i for i, nid in enumerate(node_ids)}
    assert all(doc_ids[idx_by_id[nid]] == "doc_17" for nid, _ in scoped)


def test_voyage_and_openai_embedders_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOYAGE_API_KEY", "test-voyage-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        n = len(body["input"])
        data = [{"index": i, "embedding": [float(i + 1), 2.0, 0.0, 0.0]} for i in range(n)]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": n * 10}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        v_emb = VoyageEmbedder(model_name="voyage-finance-2", batch_size=2, client=client)
        vecs = v_emb.embed_documents(["doc a", "doc b", "doc c"])
        qvec = v_emb.embed_query("query q")
        assert vecs.shape == (3, 4)
        assert qvec.shape == (4,)
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
        assert seen_payloads[0]["input_type"] == "document"
        assert seen_payloads[-1]["input_type"] == "query"
        assert v_emb.total_tokens_used == 40

        o_emb = OpenAICompatibleEmbedder(model_name="text-embedding-3-small", batch_size=2, client=client)
        ovecs = o_emb.embed_documents(["x", "y"])
        oq = o_emb.embed_query("z")
        assert ovecs.shape == (2, 4)
        assert oq.shape == (4,)
        assert o_emb.total_tokens_used == 30
    finally:
        client.close()


def test_repo_svgs_are_strict_xml_and_example_config_loads() -> None:
    import xml.etree.ElementTree as ET
    from deeperrag.config import load_config

    repo_root = Path(__file__).resolve().parent.parent
    svgs = sorted((repo_root / "docs" / "assets").glob("*.svg"))
    assert len(svgs) >= 3
    for svg in svgs:
        ET.fromstring(svg.read_text(encoding="utf-8"))

    cfg = load_config(repo_root / "config.example.toml")
    assert cfg.storage.vector_backend == "auto"
    assert "claude-haiku-5-5" in cfg.pricing
    assert "voyage-finance-2" in cfg.pricing


def test_readonly_sdk_and_streaming_int8_index(tmp_path: Path) -> None:
    import os
    from deeperrag.sdk import DeeperRAG

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "policy.md").write_text(
        "# Retention Policy\n\nEnterprise audit logs are retained for 400 days.\n",
        encoding="utf-8",
    )
    ro_dir = tmp_path / "ro_index"
    ro_dir.mkdir()
    db_path = ro_dir / "index.sqlite3"

    with DeeperRAG(
        db_path,
        provider="offline",
        embed_provider="test_deterministic",
        vector_backend="int8",
    ) as rag:
        rep = rag.ingest(docs_dir)
        assert rep.docs_added == 1
        # Switch to single-file DELETE journal mode before locking read-only
        rag.store._conn.execute("PRAGMA journal_mode=DELETE;")

    os.chmod(db_path, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        with DeeperRAG(
            db_path,
            provider="offline",
            embed_provider="test_deterministic",
            vector_backend="int8",
            read_only=True,
        ) as ro_rag:
            pack = ro_rag.context("How long are Enterprise audit logs retained?", budget=800)
            assert pack.span_count >= 1
            assert "400 days" in pack.items[0].original_text
            assert ro_rag.status()["vector_backend"] == "int8"
    finally:
        os.chmod(ro_dir, 0o755)
        os.chmod(db_path, 0o644)
