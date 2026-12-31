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
    "capital expenditure": ["purchases of property plant and equipment", "capital expenditures"],
    "capital expenditures": ["purchases of property plant and equipment"],
    "capital-intensive": ["property plant and equipment", "capital expenditures", "total assets"],
    "opex": ["operating expenses", "operating costs"],
    "fcf": ["free cash flow", "operating activities", "purchases of property plant and equipment"],
    "cashflow": ["free cash flow", "cash flows from operating activities", "purchases of property plant and equipment"],
    "free cash flow": ["cash flows from operating activities", "purchases of property plant and equipment"],
    "ebitda": ["operating income", "depreciation amortization"],
    "ebit": ["operating income", "income from operations"],
    "operating margin": ["operating income", "net sales", "total revenue", "consolidated statements of income"],
    "cogs": ["cost of revenue", "cost of goods sold", "cost of sales"],
    "r&d": ["research and development", "research development"],
    "d&a": ["depreciation and amortization"],
    "pp&e": ["property plant and equipment"],
    "ppne": ["property plant and equipment"],
    "ppe": ["property plant and equipment"],
    "quick ratio": ["total current assets", "total current liabilities", "cash and cash equivalents", "accounts receivable"],
    "current ratio": ["total current assets", "total current liabilities"],
    "working capital": ["total current assets", "total current liabilities", "accounts receivable", "inventories"],
    "inventory turnover": ["cost of sales", "cost of goods sold", "inventories", "consolidated balance sheets"],
    "fixed asset turnover": ["property plant and equipment", "net sales", "total revenue"],
    "return on assets": ["net income", "total assets", "consolidated balance sheets"],
    "roa": ["net income", "total assets"],
    "roe": ["net income", "stockholders equity"],
    "liquidity": ["cash and cash equivalents", "total current assets", "total current liabilities"],
    "debt securities": ["registered pursuant to section 12", "trading symbol", "title of each class"],
    "yoy": ["year over year", "annual"],
    "mfa": ["multi-factor authentication", "hardware token"],
    "sla": ["service level agreement", "delivery commitment", "response target"],
    "rto": ["recovery time objective", "disaster recovery"],
    "rpo": ["recovery point objective"],
    "soc2": ["soc 2", "attestation"],
    "ach": ["bank settlement", "clearing house"],
    "tls": ["transport layer security", "certificates"],
    "buyback": ["share repurchase", "common stock repurchase"],
    "dividend": ["cash dividends", "dividend policy", "dividends paid"],
    "dividends": ["cash dividends", "dividend policy", "dividends paid"],
    "outage": ["unavailability", "incident", "downtime"],
    "retention": ["archival", "archive window", "kept"],
}

# Maps financial-statement queries to primary SEC statement markers on tables/pages.
STATEMENT_TARGETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "balance_sheet": (
        ("balance sheet", "financial position", "pp&e", "ppne", "ppe", "property plant", "quick ratio", "current ratio", "working capital", "inventory", "inventories", "total assets", "total debt", "stockholders equity", "liquidity", "capital-intensive", "roa", "roe", "accounts payable", "accounts receivable", "fixed asset", "largest liability"),
        ("balance shee", "financial position", "total current assets", "total assets", "total liabilities", "total current liabilities", "shareholders' equity", "stockholders' equity", "cash and cash equivalents"),
    ),
    "cash_flow": (
        ("cash flow", "cashflow", "fcf", "capex", "capital expenditure", "capital-intensive", "free cash", "dividends paid", "operating cash", "investing activities", "financing activities", "ebitda", "depreciation", "d&a"),
        ("cash flow", "operating activities", "investing activities", "financing activities", "purchases of property", "capital spending", "depreciation and amortization"),
    ),
    "income_statement": (
        ("income statement", "statement of income", "statement of operations", "p&l", "revenue", "net sales", "operating margin", "gross margin", "gross profit", "operating income", "net income", "ebitda", "ebit", "cogs", "cost of sales", "cost of goods", "inventory turnover", "fixed asset turnover", "eps", "r&d", "earnings"),
        ("statements of income", "statement of income", "statements of operations", "statement of operations", "statements of earnings", "statement of earnings", "operating income", "operating profit", "net sales", "net revenue", "total revenues", "cost of sales", "gross profit", "net income"),
    ),
    "cover_securities": (
        ("registered to trade", "national securities exchange", "trading symbol", "debt securities registered", "section 12(b)"),
        ("title of each class", "trading symbol", "registered pursuant to section 12"),
    ),
}

# Explicit statement / ratio cues that strongly indicate a primary SEC financial statement is required.
EXPLICIT_STATEMENT_CUES: tuple[str, ...] = (
    "balance sheet",
    "statement of financial position",
    "cash flow statement",
    "statement of cash flows",
    "income statement",
    "statement of income",
    "statement of operations",
    "p&l statement",
    "national securities exchange",
    "quick ratio",
    "inventory turnover",
    "fixed asset turnover",
    "return on assets",
    "roa",
    "ebitda",
    "free cashflow",
    "free cash flow",
    "capital-intensive",
    "largest liability",
    "ppne",
)

STATEMENT_SEARCH_QUERIES: dict[str, str] = {
    "balance_sheet": "Consolidated Balance Sheets Total Current Assets Total Current Liabilities Property Plant Equipment Inventories Total Assets",
    "cash_flow": "Consolidated Statements of Cash Flows Operating Activities Purchases of Property Plant and Equipment Free Cash Flow",
    "income_statement": "Consolidated Statements of Income Operations Net Sales Total Revenue Cost of Sales Operating Income Net Income",
    "cover_securities": "Title of each class Trading Symbol Name of each exchange registered pursuant to Section 12(b)",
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


def infer_statement_targets(query: str) -> list[str]:
    q_low = query.lower()
    targets: list[str] = []
    for key, (cues, _) in STATEMENT_TARGETS.items():
        if any(c in q_low for c in cues):
            targets.append(key)
    return targets


def normalize_kerning_splits(text: str) -> str:
    """Collapses common single-letter PDF kerning splits in SEC headings (e.g. 'Balance Shee t' to 'Balance Sheet')."""
    return re.sub(
        r"\b(shee|flow|incom|operat|asset|liabilit|statemen)\s+([a-z]{1,2})\b",
        r"\1\2",
        text.lower(),
    )


def score_statement_span(span: EvidenceSpan, statement_key: str) -> float:
    """Scores how strongly a span matches a target primary financial statement."""
    if statement_key == "cover_securities":
        if span.start_page != 1:
            return 0.0
        txt = normalize_kerning_splits(f"{span.heading_path} {span.original_text[:1200]}")
        _, markers = STATEMENT_TARGETS["cover_securities"]
        hits = sum(1 for m in markers if m in txt)
        return float(hits * 2) if hits > 0 else 0.0

    if not span.is_table:
        return 0.0
    head = normalize_kerning_splits(f"{span.heading_path} {span.original_text[:280]}")
    body = normalize_kerning_splits(span.original_text[:1600])
    _, markers = STATEMENT_TARGETS[statement_key]
    title_hits = 0
    if statement_key == "balance_sheet" and any(k in head for k in ("balance sheet", "financial position")):
        title_hits = 3
    elif statement_key == "cash_flow" and any(k in head for k in ("statement of cash flow", "statements of cash flow", "cash flows")):
        title_hits = 3
    elif statement_key == "income_statement" and any(k in head for k in ("statement of income", "statements of income", "statement of operations", "statements of operations", "statement of earnings", "statements of earnings")):
        title_hits = 3
    body_hits = sum(1 for m in markers if m in body)
    # Require either a strong statement heading OR at least 2 distinct GAAP line-item markers
    if title_hits == 0 and body_hits < 2:
        return 0.0
    # Slight preference for consolidated multi-year primary statements over small footnote schedules
    consol_bonus = 1.5 if ("consolidated" in head or "fiscal years ended" in head or "years ended" in head or "at december" in head) else 0.0
    return float(title_hits) + float(body_hits) + consol_bonus


def compute_statement_table_boost(
    span: EvidenceSpan,
    statement_targets: Sequence[str],
    boost_weight: float = 0.45,
) -> float:
    """Boosts primary financial statement tables (or cover page for securities) when a query targets them."""
    if not statement_targets or boost_weight <= 0.0:
        return 1.0
    head_and_body = normalize_kerning_splits(f"{span.heading_path} {span.original_text[:500]}")
    if "cover_securities" in statement_targets and span.start_page == 1:
        _, markers = STATEMENT_TARGETS["cover_securities"]
        if any(m in head_and_body for m in markers):
            return 1.0 + boost_weight * 1.5
    if not span.is_table:
        # Mild boost for primary statement header/title prose lines right above a statement table
        if any(k in head_and_body for k in ("consolidated statement", "consolidated balance", "statements of income", "statements of operations", "statements of cash flow")):
            return 1.0 + boost_weight * 0.45
        return 1.0
    best = 0.0
    for tgt in statement_targets:
        if tgt == "cover_securities":
            continue
        sc = score_statement_span(span, tgt)
        if sc > best:
            best = sc
    if best <= 0.0:
        return 1.0
    return 1.0 + min(0.75, boost_weight * min(2.0, best / 2.5))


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
