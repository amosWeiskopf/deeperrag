"""Domain glossary query expansion, section-intent heading priors, and page-aware diversity controls."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Mapping, Sequence

from deeperrag.models import EvidenceSpan

_TERM_RE = re.compile(r"(?:[^\W_]|&)+", re.UNICODE)

DEFAULT_GLOSSARY: dict[str, list[str]] = {
    "capex": ["capital expenditures", "purchases of property plant and equipment"],
    "opex": ["operating expenses", "operating costs"],
    "fcf": ["free cash flow"],
    "ebitda": ["operating income", "depreciation amortization"],
    "cogs": ["cost of revenue", "cost of goods sold"],
    "r&d": ["research and development", "research development"],
    "d&a": ["depreciation and amortization"],
    "yoy": ["year over year", "annual"],
    "mfa": ["multi-factor authentication", "hardware token"],
    "sla": ["service level agreement", "delivery commitment", "response target"],
    "rto": ["recovery time objective", "disaster recovery"],
    "rpo": ["recovery point objective"],
    "soc2": ["soc 2", "attestation"],
    "ach": ["bank settlement", "clearing house"],
    "tls": ["transport layer security", "certificates"],
    "buyback": ["share repurchase", "common stock repurchase"],
    "dividend": ["cash dividends", "dividend policy"],
    "dividends": ["cash dividends", "dividend policy"],
    "outage": ["unavailability", "incident", "downtime"],
    "retention": ["archival", "archive window", "kept"],
}

# Maps query intent cues to expected document heading vocabulary.
SECTION_INTENT_PRIORS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "risk": (
        ("risk", "risks", "threat", "vulnerability", "exposure"),
        ("risk", "safeguard", "vulnerability", "control", "compliance"),
    ),
    "legal": (
        ("legal", "litigation", "lawsuit", "claims", "force majeure", "breach"),
        ("legal", "claims", "compliance", "breach", "sla", "article", "agreement"),
    ),
    "capital_return": (
        ("dividend", "dividends", "buyback", "repurchase", "capital allocation"),
        ("dividend", "buyback", "capital", "allocation", "shareholder"),
    ),
    "financial": (
        ("revenue", "sales", "margin", "ebitda", "income", "capex", "fcf", "cash flow", "r&d"),
        ("financial", "consolidated", "income", "operating", "performance", "highlights", "segment", "table"),
    ),
    "security": (
        ("mfa", "encryption", "password", "credential", "tls", "certificate", "access", "audit"),
        ("security", "identity", "access", "encryption", "audit", "compliance", "remediation"),
    ),
    "retention": (
        ("retention", "retain", "retained", "archive", "archival", "kept", "log", "logs"),
        ("retention", "archival", "telemetry", "storage", "audit", "exception"),
    ),
    "support_sla": (
        ("sla", "support", "response", "escalation", "outage", "uptime", "delivery"),
        ("sla", "support", "incident", "escalation", "response", "service", "tier"),
    ),
}


def expand_query_with_glossary(
    query: str,
    custom_glossary: Mapping[str, Sequence[str]] | None = None,
    max_expansions: int = 4,
) -> tuple[str, list[str]]:
    """Returns a BM25-augmented query string plus the list of applied glossary expansions."""
    glossary: dict[str, list[str]] = {k: list(v) for k, v in DEFAULT_GLOSSARY.items()}
    if custom_glossary:
        for k, vals in custom_glossary.items():
            glossary[k.strip().lower()] = [str(v).strip() for v in vals if str(v).strip()]

    q_low = query.lower()
    tokens = set(_TERM_RE.findall(q_low))
    # Also check hyphen/space normalized short phrases like "soc 2" or "r&d"
    added: list[str] = []
    seen_phrases: set[str] = set()
    for key, synonyms in glossary.items():
        matched = key in tokens or (len(key) >= 4 and re.search(rf"\b{re.escape(key)}\b", q_low) is not None)
        if not matched:
            continue
        for syn in synonyms:
            syn_low = syn.lower()
            if syn_low in q_low or syn_low in seen_phrases:
                continue
            seen_phrases.add(syn_low)
            added.append(syn)
            if len(added) >= max_expansions:
                break
        if len(added) >= max_expansions:
            break

    if not added:
        return query, []
    return f"{query} {' '.join(added)}", added


def infer_heading_intents(query: str) -> list[str]:
    q_low = query.lower()
    q_tokens = set(_TERM_RE.findall(q_low))
    matched_intents: list[str] = []
    for intent, (cues, _) in SECTION_INTENT_PRIORS.items():
        if any((c in q_tokens if " " not in c else c in q_low) for c in cues):
            matched_intents.append(intent)
    return matched_intents


def compute_heading_prior_multiplier(
    heading_path: str,
    intents: Sequence[str],
    boost_weight: float = 0.12,
) -> float:
    """Computes a bounded multiplicative score boost when a span's heading aligns with query intent."""
    if not intents or boost_weight <= 0.0:
        return 1.0
    h_low = heading_path.lower()
    hits = 0
    for intent in intents:
        spec = SECTION_INTENT_PRIORS.get(intent)
        if spec is None:
            continue
        _, heading_words = spec
        if any(hw in h_low for hw in heading_words):
            hits += 1
    if hits == 0:
        return 1.0
    return 1.0 + min(boost_weight, 0.08 * hits)


def apply_page_boost_and_diversity(
    candidates: Sequence[EvidenceSpan],
    page_boost_weight: float = 0.08,
    per_page_cap: int = 0,
    top_window: int = 20,
) -> list[EvidenceSpan]:
    """Applies multi-hit page concentration boost and optional per-page diversity capping."""
    if not candidates:
        return []

    updated = list(candidates)
    if page_boost_weight > 0.0:
        page_counts: Counter[tuple[str, int]] = Counter()
        for sp in updated[:top_window]:
            if sp.start_page is not None:
                page_counts[(sp.doc_id, sp.start_page)] += 1
        boosted: list[EvidenceSpan] = []
        for sp in updated:
            if sp.start_page is not None:
                cnt = page_counts.get((sp.doc_id, sp.start_page), 0)
                if cnt >= 2:
                    mult = 1.0 + min(0.20, page_boost_weight * math.log1p(cnt - 1))
                    sp = sp.model_copy(update={"rrf_score": sp.rrf_score * mult})
            boosted.append(sp)
        boosted.sort(key=lambda sp: (-sp.rrf_score, -sp.dense_score, sp.span_id))
        updated = boosted

    if per_page_cap > 0:
        kept_head: list[EvidenceSpan] = []
        deferred: list[EvidenceSpan] = []
        seen_per_page: Counter[tuple[str, int]] = Counter()
        for sp in updated:
            if sp.start_page is not None and len(kept_head) < top_window:
                key = (sp.doc_id, sp.start_page)
                if seen_per_page[key] >= per_page_cap:
                    deferred.append(sp)
                    continue
                seen_per_page[key] += 1
            kept_head.append(sp)
        updated = kept_head + deferred

    return updated
