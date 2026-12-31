"""Tests verifying Unicode and Hebrew retrieval, card routing, and clue chaining."""

from __future__ import annotations

from pathlib import Path

from deeperrag.clues import extract_bridging_clues
from deeperrag.config import AppConfig
from deeperrag.engine import AdaptiveRAGEngine
from deeperrag.ingest.pipeline import ingest_paths
from deeperrag.models import EvidenceSpan
from deeperrag.providers.embeddings import DeterministicTestEmbedder
from deeperrag.routing import analyze_query
from deeperrag.store import IndexStore, sanitize_fts_query
from deeperrag.tokens import BpeTokenCounter


def test_hebrew_fts_sanitize_and_retrieval(tmp_path: Path) -> None:
    q = sanitize_fts_query("העברה תקציבית בוועדת הכספים למנהלת ההתיישבות 2026")
    assert "תקציבית" in q
    assert "התיישבות" in q or "למנהלת" in q
    assert "2026" in q

    docs_dir = tmp_path / "corpus"
    docs_dir.mkdir()
    (docs_dir / "decision_30.md").write_text(
        "# החלטה 30: תקציב תוכנית הפיתוח לחברה הערבית\n\n"
        "ביום 21.12.2026 ביטלה הממשלה את המגבלה שהעבירה 497 מיליון ש\"ח "
        "למשטרה ולשב\"כ במסגרת החלטה 4387 והחזירה את התקציב למשרדים אזרחיים.\n",
        encoding="utf-8",
    )
    (docs_dir / "bill_2246194.md").write_text(
        "# הצעת חוק מינויים בכירים בשירות המדינה\n\n"
        "סעיף 4 קובע פטור ממכרז למינוי מנכ\"ל ויועצים משפטיים במשרדי ממשלה.\n",
        encoding="utf-8",
    )

    cfg = AppConfig()
    store = IndexStore(tmp_path / "index.sqlite3", cfg)
    embedder = DeterministicTestEmbedder()
    tc = BpeTokenCounter()
    ingest_paths(docs_dir, store, embedder, tc, cfg)

    bm25_hits = store.search_bm25_nodes("ביטלה הממשלה 497 מיליון למשטרה", None, {"leaf"}, top_k=5)
    assert bm25_hits, "Hebrew FTS5 BM25 query must return hits"

    cards = store.find_documents("פטור ממכרז למינוי יועצים משפטיים", None, k=5)
    assert cards and "מינויים" in cards[0].title

    engine = AdaptiveRAGEngine(store=store, config=cfg, embedder=embedder, token_counter=tc)
    pack = engine.compile_context("מה נקבע בהחלטה 30 לגבי 497 מיליון ש\"ח?", budget_tokens=1500, mode="adaptive")
    assert pack.span_count >= 1
    assert any("497" in it.original_text for it in pack.items)
    store.close()


def test_hebrew_bridging_clues() -> None:
    span = EvidenceSpan(
        span_id="s1",
        node_id="n1",
        doc_id="d1",
        doc_title="החלטת ממשלה",
        source_path="dec30.md",
        revision=1,
        heading_path="סעיף 1",
        locator="line 1",
        original_text='החלטה 30 מתקנת את החלטה 4387 ומפנה לסעיף 40 בהסכם "תוכנית החומש" ולקוד CA38-4partners:c0034.',
        token_count=30,
        source_channel="hybrid",
    )
    req = analyze_query("מה קרה בהחלטה 30?")
    clues = extract_bridging_clues([span], req, max_clues=6)
    assert any("CA38-4partners:c0034" in c for c in clues)
    assert any("4387" in c for c in clues)
