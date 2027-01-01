"""Domain glossary query expansion, section-intent heading priors, statement scoring, and outline cues."""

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
    "capital-intensive": ["property plant and equipment", "capital expenditures", "total assets", "net sales"],
    "capital intensive": ["property plant and equipment", "capital expenditures", "total assets", "net sales"],
    "opex": ["operating expenses", "operating costs"],
    "fcf": ["free cash flow", "operating activities", "purchases of property plant and equipment"],
    "cashflow": ["free cash flow", "cash flows from operating activities", "purchases of property plant and equipment"],
    "free cash flow": ["cash flows from operating activities", "purchases of property plant and equipment"],
    "ebitda": ["operating income", "depreciation and amortization", "operating profit"],
    "adjusted ebitda": ["reconciliation of non-gaap", "reconciliation of adjusted", "ebitda"],
    "non-gaap ebitda": ["reconciliation of non-gaap", "adjusted ebitda", "reconciliation of adjusted"],
    "non gaap ebitda": ["reconciliation of non-gaap", "adjusted ebitda", "reconciliation of adjusted"],
    "ebitdar": ["adjusted property ebitdar", "supplemental data", "segment"],
    "ebit": ["operating income", "income from operations"],
    "operating margin": ["operating income", "net sales", "total revenue", "consolidated statements of income"],
    "gross margin": ["gross profit", "cost of sales", "net sales", "gross profit rate"],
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
    "legal battles": ["legal proceedings", "litigation", "commitments and contingencies"],
    "acquisitions": ["business combinations", "acquired", "divestitures"],
    "m&a": ["acquisitions", "divestitures", "organic sales", "worldwide sales change"],
    "organic": ["organic sales", "worldwide sales change", "acquisitions", "divestitures"],
    "cyclicality": ["cyclical", "seasonality", "risk factors", "industry cycle"],
    "cyclical": ["cyclicality", "seasonality", "risk factors"],
    "spinning off": ["spin-off", "spinoff", "separation", "divestiture"],
    "spin off": ["spin-off", "spinoff", "separation", "divestiture"],
    "retain": ["retention", "attrition", "card member"],
    "effective tax rate": ["provision for income taxes", "effective tax rate", "income taxes"],
    "topline": ["net revenues", "net sales", "total revenue"],
    "stores": ["store count", "number of stores", "domestic stores"],
    "debt": ["long-term debt", "short-term debt", "total debt", "borrowings"],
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
        (
            "balance sheet",
            "financial position",
            "pp&e",
            "ppne",
            "ppe",
            "property plant",
            "quick ratio",
            "current ratio",
            "working capital",
            "inventory",
            "inventories",
            "total assets",
            "total debt",
            "debt on balance sheet",
            "increased its debt",
            "stockholders equity",
            "liquidity",
            "capital-intensive",
            "capital intensive",
            "asset-intensive",
            "roa",
            "return on assets",
            "roe",
            "return on equity",
            "accounts payable",
            "accounts receivable",
            "fixed asset",
            "largest liability",
            "cash & cash",
            "cash and cash",
        ),
        (
            "balance shee",
            "financial position",
            "total current assets",
            "total assets",
            "total liabilities",
            "total current liabilities",
            "shareholders' equity",
            "stockholders' equity",
            "cash and cash equivalents",
            "customer deposits",
            "long-term debt",
            "short-term debt",
            "property, plant and equipment",
            "inventories",
            "total liabilities and",
        ),
    ),
    "cash_flow": (
        (
            "cash flow",
            "cashflow",
            "fcf",
            "capex",
            "capital expenditure",
            "capital-intensive",
            "capital intensive",
            "free cash",
            "dividend",
            "dividends",
            "dividends paid",
            "operating cash",
            "investing activities",
            "financing activities",
            "ebitda",
            "depreciation",
            "d&a",
        ),
        (
            "cash flow",
            "operating activities",
            "investing activities",
            "financing activities",
            "purchases of property",
            "capital spending",
            "capital expenditures",
            "additions to property",
            "depreciation and amortization",
            "net cash provided by operating",
        ),
    ),
    "income_statement": (
        (
            "income statement",
            "statement of income",
            "statement of operations",
            "p&l",
            "revenue",
            "net sales",
            "operating margin",
            "gross margin",
            "gross profit",
            "operating income",
            "net income",
            "ebitda",
            "ebit",
            "cogs",
            "cost of sales",
            "cost of goods",
            "inventory turnover",
            "fixed asset turnover",
            "capital-intensive",
            "capital intensive",
            "roa",
            "return on assets",
            "roe",
            "return on equity",
            "effective tax rate",
            "eps",
            "r&d",
            "earnings",
        ),
        (
            "statements of income",
            "statement of income",
            "statements of operations",
            "statement of operations",
            "statements of earnings",
            "statement of earnings",
            "operating income",
            "operating profit",
            "net sales",
            "net revenue",
            "net revenues",
            "total revenue",
            "total revenues",
            "cost of sales",
            "cost of revenue",
            "cost of goods sold",
            "gross profit",
            "net income",
            "net loss",
            "income before income taxes",
            "provision for income taxes",
        ),
    ),
    "cover_securities": (
        (
            "registered to trade",
            "national securities exchange",
            "trading symbol",
            "debt securities registered",
            "section 12(b)",
        ),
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
    "roe",
    "ebitda",
    "free cashflow",
    "free cash flow",
    "capital-intensive",
    "capital intensive",
    "largest liability",
    "ppne",
    "operating margin",
    "gross margin",
    "increased its debt",
    "debt on balance sheet",
    "cash & cash",
    "cash and cash equivalents",
)

STATEMENT_SEARCH_QUERIES: dict[str, str] = {
    "balance_sheet": "Consolidated Balance Sheets Total Current Assets Total Current Liabilities Property Plant Equipment Inventories Total Assets Total Liabilities",
    "cash_flow": "Consolidated Statements of Cash Flows Operating Activities Depreciation and Amortization Purchases of Property Plant and Equipment Capital Spending",
    "income_statement": "Consolidated Statements of Income Operations Net Sales Total Revenue Cost of Sales Operating Income Net Income",
    "cover_securities": "Title of each class Trading Symbol Name of each exchange registered pursuant to Section 12(b)",
}

# Maps narrative / footnote / breakdown query topics to document outline heading patterns.
OUTLINE_TOPIC_CUES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "legal": (
        ("legal battle", "legal battles", "litigation", "lawsuit", "lawsuits", "legal proceedings", "contingenc"),
        ("legal proceedings", "commitments and contingencies", "litigation", "contingencies", "item 3", "subpoenas", "lawsuits"),
    ),
    "acquisitions": (
        ("acquisition", "acquisitions", "acquired", "merger", "mergers", "divestiture", "spinning off", "spin off", "spin-off"),
        ("acquisitions", "business combinations", "mergers", "divestitures", "separation", "spin-off", "goodwill", "operations"),
    ),
    "risk_cyclicality": (
        ("cyclical", "cyclicality", "seasonal", "seasonality", "risk factor", "macroeconomic"),
        ("item 1a", "risk factors", "cyclical", "seasonality", "industry", "business environment"),
    ),
    "non_gaap": (
        ("non gaap", "non-gaap", "adjusted ebitda", "adjusted ebit", "adjusted eps", "reconciliation"),
        ("reconciliation of non-gaap", "non-gaap", "reconciliation", "adjusted ebitda", "supplemental data"),
    ),
    "taxes": (
        ("effective tax rate", "tax rate", "income tax", "income taxes"),
        ("income taxes", "provision for income taxes", "effective tax", "consolidated results of operations", "tax"),
    ),
    "customers": (
        ("primary customer", "primary customers", "customer concentration", "major customer", "retain card member", "card member"),
        ("customers", "customer concentration", "concentration", "executive overview", "business environment", "card member", "retention", "item 1", "business"),
    ),
    "products_services": (
        ("major products", "products and services", "product categories", "service categories", "what products"),
        ("item 1", "business", "products", "segment", "disaggregation", "business segment", "our operations"),
    ),
    "geography_segment": (
        ("geograph", "which region", "region had", "organic sales", "segment", "ebitdar", "non gaap ebitda", "non-gaap ebitda", "topline", "m&a", "dragged down"),
        ("segment", "business segments", "worldwide sales change", "organic sales", "reportable segments", "our operations", "geographic", "geograph", "disaggregation", "supplemental data", "ebitdar", "non-gaap", "reconciliation", "financial highlights", "consolidated results", "results of operations", "business segment", "item 1"),
    ),
    "margin_drivers": (
        ("drove gross margin", "drove operating margin", "margin change", "margin profile", "gross margins historically"),
        ("results of operations", "management's discussion", "item 7", "analysis of consolidated earnings", "gross profit", "gross margin", "operating income", "net revenue"),
    ),
    "dividends": (
        ("dividend", "dividends", "dividend distribution", "share repurchase", "buyback"),
        ("dividend", "dividends", "financial condition", "liquidity", "capital allocation", "cash flows", "shareholders' equity"),
    ),
    "stores": (
        ("number of", "store count", "stores between", "retail stores"),
        ("store", "stores", "segment performance", "domestic segment", "item 1", "item 7", "results of operations"),
    ),
    "debt_schedule": (
        ("increased its debt", "debt on balance sheet", "total debt", "long-term debt", "short-term debt"),
        ("debt", "borrowings", "balance sheet", "financial position", "financing"),
    ),
}

_COMPARATIVE_BREAKDOWN_RE = re.compile(
    r"\b(?:highest|lowest|largest|biggest|smallest|worst|best|most|least|more\s+than|"
    r"exceed(?:s|ing)?|which\s+(?:region|segment|product|category|business|geography)|"
    r"dragged\s+down|organic\s+sales|drop\s+in|change\s+in\s+the\s+number|major\s+acquisitions|three\s+main)\b",
    re.IGNORECASE,
)

# Maps query intent cues to expected document heading vocabulary.
SECTION_INTENT_PRIORS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "risk": (
        ("risk", "risks", "threat", "vulnerability", "exposure"),
        ("risk", "safeguard", "vulnerability", "control", "compliance"),
    ),
    "legal": (
        ("legal", "litigation", "lawsuit", "battles", "claims", "force majeure", "breach"),
        ("legal", "proceedings", "contingencies", "litigation", "claims", "compliance", "breach", "sla", "article", "agreement"),
    ),
    "acquisitions": (
        ("acquisition", "acquisitions", "acquired", "merger"),
        ("acquisition", "business combination", "merger", "divestiture"),
    ),
    "taxes": (
        ("tax", "taxes"),
        ("income tax", "tax", "results of operations"),
    ),
    "capital_return": (
        ("dividend", "dividends", "buyback", "repurchase", "capital allocation"),
        ("dividend", "buyback", "capital", "allocation", "shareholder"),
    ),
    "financial": (
        ("revenue", "sales", "margin", "ebitda", "ebitdar", "income", "capex", "fcf", "cash flow", "r&d", "topline", "organic"),
        ("financial", "consolidated", "income", "operating", "performance", "highlights", "segment", "supplemental", "results of operations", "table"),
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


def is_comparative_or_breakdown_query(query: str) -> bool:
    return bool(_COMPARATIVE_BREAKDOWN_RE.search(query))


def infer_outline_topics(query: str) -> list[str]:
    q_low = query.lower()
    topics: list[str] = []
    for topic, (cues, _) in OUTLINE_TOPIC_CUES.items():
        if any(c in q_low for c in cues):
            topics.append(topic)
    return topics


def score_outline_node(
    title: str,
    heading_path: str,
    summary: str,
    query: str,
    topics: Sequence[str],
) -> float:
    """Scores a stored section/subsection/table outline node against query topic cues and keywords."""
    t_low = title.lower()
    hp_low = heading_path.lower()
    sum_low = summary.lower()
    score = 0.0

    for topic in topics:
        spec = OUTLINE_TOPIC_CUES.get(topic)
        if spec is None:
            continue
        _, heading_kws = spec
        for kw in heading_kws:
            if kw in t_low:
                score += 4.5
            elif kw in hp_low:
                score += 2.5
            elif kw in sum_low:
                score += 1.5

    q_words = [
        w
        for w in _TERM_RE.findall(query.lower())
        if len(w) >= 4
        and w
        not in {
            "what",
            "which",
            "does",
            "have",
            "from",
            "with",
            "that",
            "this",
            "there",
            "between",
            "based",
            "company",
            "fiscal",
            "year",
            "data",
            "report",
            "reported",
            "fy2021",
            "fy2022",
            "fy2023",
            "fy2024",
            "2021",
            "2022",
            "2023",
            "2024",
        }
    ]
    for qw in dict.fromkeys(q_words):
        if qw in t_low:
            score += 2.0
        elif qw in hp_low:
            score += 1.0
        elif qw in sum_low:
            score += 0.7
    return score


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
    """Scores how strongly a single span matches a target primary financial statement."""
    if statement_key == "cover_securities":
        if span.start_page != 1:
            return 0.0
        txt = normalize_kerning_splits(f"{span.heading_path} {span.original_text[:1200]}")
        _, markers = STATEMENT_TARGETS["cover_securities"]
        hits = sum(1 for m in markers if m in txt)
        return float(hits * 2) if hits > 0 else 0.0

    if not span.is_table:
        return 0.0
    head = normalize_kerning_splits(f"{span.heading_path} {span.original_text[:320]}")
    body = normalize_kerning_splits(span.original_text[:1800])
    _, markers = STATEMENT_TARGETS[statement_key]
    title_hits = 0
    if statement_key == "balance_sheet" and any(k in head for k in ("balance sheet", "financial position")):
        title_hits = 3
    elif statement_key == "cash_flow" and any(k in head for k in ("statement of cash flow", "statements of cash flow", "cash flows")):
        title_hits = 3
    elif statement_key == "income_statement" and any(
        k in head
        for k in (
            "statement of income",
            "statements of income",
            "statement of operations",
            "statements of operations",
            "statement of earnings",
            "statements of earnings",
        )
    ):
        title_hits = 3
    body_hits = sum(1 for m in markers if m in body)
    if title_hits == 0 and body_hits < 2:
        return 0.0
    # Penalize Parent Company Only / Schedule I condensed schedules so Consolidated Statements always win
    parent_penalty = (
        -4.0
        if any(k in head for k in ("parent company", "condensed financial", "schedule i"))
        and "consolidated" not in head
        else 0.0
    )
    # Slight preference for consolidated multi-year primary statements over small footnote schedules
    consol_bonus = (
        1.5
        if (
            "consolidated" in head
            or "fiscal years ended" in head
            or "years ended" in head
            or "at december" in head
            or "as of december" in head
        )
        else 0.0
    )
    return max(0.0, float(title_hits) + float(body_hits) + consol_bonus + parent_penalty)


def score_statement_group(spans: Sequence[EvidenceSpan], statement_key: str) -> float:
    """Scores an entire multi-block financial statement table (all sibling row blocks combined)."""
    if not spans:
        return 0.0
    if statement_key == "cover_securities":
        return max(score_statement_span(sp, statement_key) for sp in spans)
    if not any(sp.is_table for sp in spans):
        return 0.0
    head = normalize_kerning_splits(
        " ".join(f"{sp.heading_path} {sp.original_text[:280]}" for sp in spans[:2])
    )
    body = normalize_kerning_splits(" ".join(sp.original_text[:1500] for sp in spans[:8]))
    _, markers = STATEMENT_TARGETS[statement_key]
    title_hits = 0
    if statement_key == "balance_sheet" and any(k in head for k in ("balance sheet", "financial position")):
        title_hits = 3
    elif statement_key == "cash_flow" and any(k in head for k in ("statement of cash flow", "statements of cash flow", "cash flows")):
        title_hits = 3
    elif statement_key == "income_statement" and any(
        k in head
        for k in (
            "statement of income",
            "statements of income",
            "statement of operations",
            "statements of operations",
            "statement of earnings",
            "statements of earnings",
        )
    ):
        title_hits = 3
    # Penalize comprehensive-income-only tables and Parent Company Only / Schedule I condensed schedules
    comp_penalty = -3.0 if ("comprehensive income" in head and statement_key in ("balance_sheet", "income_statement") and "net sales" not in body and "total revenue" not in body and "total assets" not in body) else 0.0
    parent_penalty = (
        -4.0
        if any(k in head for k in ("parent company", "condensed financial", "schedule i"))
        and "consolidated statements" not in head
        and "consolidated balance" not in head
        else 0.0
    )
    body_hits = sum(1 for m in markers if m in body)
    if title_hits == 0 and body_hits < 2:
        return 0.0
    consol_bonus = (
        1.5
        if (
            "consolidated" in head
            or "fiscal years ended" in head
            or "years ended" in head
            or "at december" in head
            or "as of december" in head
        )
        else 0.0
    )
    # Multi-block full statements (2+ blocks) beat tiny 3-row summary snippets
    completeness_bonus = 0.75 if len(spans) >= 2 else 0.0
    return max(0.0, float(title_hits) + float(body_hits) + consol_bonus + completeness_bonus + comp_penalty + parent_penalty)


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
