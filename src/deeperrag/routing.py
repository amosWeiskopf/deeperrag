"""Deterministic query requirement graph, local co-binding, and 6-class gap detector."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Sequence

from deeperrag.clues import extract_bridging_clues
from deeperrag.config import AppConfig
from deeperrag.query_enhance import (
    DEFAULT_GLOSSARY,
    EXPLICIT_STATEMENT_CUES,
    OUTLINE_TOPIC_CUES,
    infer_outline_topics,
    infer_statement_targets,
    is_comparative_or_breakdown_query,
    score_statement_group,
    score_statement_span,
)
from deeperrag.models import (
    EvidenceCheckResult,
    EvidenceSpan,
    Gap,
    GapType,
    QueryRequirements,
    RequirementSlot,
    ScopeFilter,
)
from deeperrag.store import IndexStore

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENT_RE = re.compile(r"(?<!\bp\.)(?<!\bpp\.)(?<!\bvs\.)(?<!\bNo\.)(?<!\bSec\.)(?<=[.!?])\s+|\n+")

_PERIOD_RE = re.compile(
    r"\b(?:Q[1-4]\s*20\d{2}|FY\s*20\d{2}|FY\d{2}|H[12]\s*20\d{2}|20\d{2}-\d{2}-\d{2}|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"\b(?:v\d+(?:\.\d+)*|version\s+\d+(?:\.\d+)*|rev(?:ision)?\s+\d+)\b", re.IGNORECASE)
_EXPLICIT_TARGET_RE = re.compile(
    r"\b(?:Appendix\s+[A-Z0-9]+|Section\s+\d+(?:\.\d+)*|Clause\s+\d+(?:\.\d+)*|"
    r"Exhibit\s+[A-Z0-9]+|Annex\s+[A-Z0-9]+|Schedule\s+[A-Z0-9]+|Table\s+\d+(?:\.\d+)*|"
    r"Article\s+[IVX0-9]+|Rider\s+[A-Z0-9]+|Amendment\s+[A-Z0-9]+)\b",
    re.IGNORECASE,
)
_CAP_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z][a-zA-Z0-9_-]*){0,3})\b")
_QUOTED_RE = re.compile(r'["\u201c]([^"\u201d]{2,60})["\u201d]')
_COMPARE_PAIR_RE = re.compile(
    r"\b(?:between|compare)\s+([A-Za-z0-9][A-Za-z0-9 .-]{1,35}?)\s+(?:and|vs\.?|versus|to)\s+([A-Za-z0-9][A-Za-z0-9 .-]{1,35}?)(?:[?.!,]|$|\s+(?:in|for|on|under|by|regarding))",
    re.IGNORECASE,
)
_VS_PAIR_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9-]{1,25})\s+(?:vs\.?|versus)\s+([A-Z][A-Za-z0-9-]{1,25})\b"
)
_VALUE_WITH_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?P<prefix>\$|€|£)?\s*(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>%|percentage\s+points?|[a-z]+(?:\s+per\s+[a-z]+)?)?",
    re.IGNORECASE,
)
_POINTER_ONLY_RE = re.compile(
    r"\b(?:see|refer\s+to|referenced\s+in|defined\s+in|described\s+in|listed\s+in|specified\s+in|"
    r"detailed\s+in|set\s+forth\s+in|subject\s+to)\s+"
    r"(?:Appendix|Section|Clause|Exhibit|Annex|Schedule|Table|Article|Rider|Amendment)\b",
    re.IGNORECASE,
)
_NEGATION_FACT_RE = re.compile(
    r"\b(?:does\s+not|do\s+not|is\s+not|are\s+not|not\s+included|not\s+supported|"
    r"not\s+eligible|prohibited|excluded|never|no\s+[a-z]+)\b",
    re.IGNORECASE,
)
_CONTINUATION_CUE_RE = re.compile(
    r"(?:as\s+follows\s*:|including\s*:|subject\s+to\s+the\s+following|continued\s+in|however,\s*$)",
    re.IGNORECASE,
)

_LEADING_QWORDS = {
    "how",
    "what",
    "which",
    "when",
    "where",
    "who",
    "why",
    "does",
    "do",
    "did",
    "has",
    "have",
    "had",
    "is",
    "are",
    "was",
    "were",
    "can",
    "could",
    "will",
    "would",
    "should",
    "compare",
    "calculate",
    "compute",
    "find",
    "list",
    "explain",
    "describe",
    "summarize",
    "give",
    "assume",
    "answer",
    "based",
    "round",
    "define",
    "respond",
    "provide",
    "determine",
    "state",
    "identify",
    "evaluate",
    "estimate",
    "roughly",
    "using",
    "please",
    "note",
    "under",
    "according",
    "in",
    "for",
    "on",
    "from",
    "between",
    "if",
    "the",
    "a",
    "an",
}

_STOPWORDS = _LEADING_QWORDS | {
    "to",
    "of",
    "by",
    "with",
    "and",
    "or",
    "as",
    "at",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "their",
    "there",
    "any",
    "all",
    "both",
    "many",
    "much",
    "long",
    "kept",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "than",
    "per",
    "into",
    "about",
    "over",
    "after",
    "before",
    "during",
    "exact",
    "total",
    "value",
    "number",
    "amount",
    "policy",
    "document",
    "section",
    "appendix",
    "table",
    "percentage",
    "percent",
    "points",
    "point",
    "increase",
    "decrease",
    "difference",
    "change",
    "growth",
    "ratio",
    "higher",
    "lower",
    "more",
    "less",
    "dollar",
    "compared",
    "versus",
    "retained",
    "remain",
    "valid",
    "often",
    "must",
    "include",
    "included",
    "requiring",
    "required",
    "current",
    "baseline",
}


_NON_ENTITY_SINGLE_WORDS = {
    "usd",
    "eur",
    "gbp",
    "gaap",
    "non-gaap",
    "ebitda",
    "ebitdar",
    "ebit",
    "roa",
    "roe",
    "capex",
    "opex",
    "ppne",
    "ppe",
    "fcf",
    "eps",
    "cogs",
    "yoy",
    "qoq",
    "sec",
    "fy",
    "q1",
    "q2",
    "q3",
    "q4",
    "yes",
    "no",
    "item",
    "part",
    "form",
    "page",
    "fiscal",
    "year",
    "quarter",
    "annual",
    "adjusted",
    "unadjusted",
    "free",
    "quick",
    "fixed",
    "working",
    "capital",
    "cash",
    "cashflow",
    "balance",
    "sheet",
    "income",
    "statement",
    "statements",
    "consolidated",
    "operating",
    "margin",
    "margins",
    "gross",
    "net",
    "debt",
    "equity",
    "asset",
    "assets",
    "liability",
    "liabilities",
    "revenue",
    "revenues",
    "sales",
    "highest",
    "largest",
    "major",
    "segment",
    "business",
    "company",
    "corporation",
}


def _norm_tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 1 and w not in _STOPWORDS}


def _detect_calc_op(question: str) -> tuple[str | None, str | None]:
    q = question.lower()
    if any(p in q for p in ("percentage point", "percentage-point", "basis point", "bps")):
        unit = "bps" if ("basis point" in q or "bps" in q) else "percentage points"
        return "percentage_points", unit
    if any(
        p in q
        for p in (
            "percentage change",
            "percent change",
            "percentage increase",
            "percent increase",
            "percentage decrease",
            "percent decrease",
            "growth rate",
            "yoy growth",
            "% change",
            "% increase",
            "% growth",
        )
    ):
        return "pct_change", "%"
    if any(
        p in q
        for p in (
            "difference between",
            "difference in",
            "change from",
            "increase from",
            "decrease from",
            "how much more",
            "how much higher",
            "how much lower",
            "delta between",
        )
    ):
        return "subtract", None
    if any(p in q for p in ("ratio of", "ratio between", "times larger", "multiple of")):
        return "ratio", "x"
    if any(p in q for p in ("total of", "sum of", "combined total", "combined revenue")):
        return "sum", None
    if any(p in q for p in ("average of", "mean of")):
        return "avg", None
    return None, None


def analyze_query(question: str) -> QueryRequirements:
    q = question.strip()
    q_low = q.lower()

    explicit_targets = list(dict.fromkeys(m.group(0).strip() for m in _EXPLICIT_TARGET_RE.finditer(q)))
    periods = list(dict.fromkeys(m.group(0).strip() for m in _PERIOD_RE.finditer(q)))
    versions = list(dict.fromkeys(m.group(0).strip() for m in _VERSION_RE.finditer(q)))
    calc_op, target_unit = _detect_calc_op(q)

    # Extract comparison operands (skip pure period expressions already captured in `periods`)
    _PERIOD_NOISE_WORDS = {
        "the", "of", "in", "for", "fiscal", "period", "year", "years", "quarter",
        "fy", "cy", "calendar", "ended", "q1", "q2", "q3", "q4", "h1", "h2",
        "first", "second", "third", "fourth",
    }

    def _is_pure_period_phrase(text: str) -> bool:
        if not _PERIOD_RE.search(text):
            return False
        rem = _PERIOD_RE.sub(" ", text)
        rem_words = [w.lower() for w in _WORD_RE.findall(rem)]
        return all(w in _PERIOD_NOISE_WORDS for w in rem_words)

    operands: list[str] = []
    for m in _COMPARE_PAIR_RE.finditer(q):
        for grp in (m.group(1), m.group(2)):
            clean = grp.strip(" .,?:;")
            if (
                clean
                and clean.lower() not in _STOPWORDS
                and not _is_pure_period_phrase(clean)
                and clean not in operands
            ):
                operands.append(clean)
    for m in _VS_PAIR_RE.finditer(q):
        for grp in (m.group(1), m.group(2)):
            clean = grp.strip()
            if clean and not _is_pure_period_phrase(clean) and clean not in operands:
                operands.append(clean)

    # Extract entities from quoted phrases and capitalized phrases (ignoring sentence-initial question words)
    entities: list[str] = []
    for qt in _QUOTED_RE.findall(q):
        clean = qt.strip()
        if clean and clean not in entities:
            entities.append(clean)

    target_norms = {t.lower() for t in explicit_targets}
    period_norms = {p.lower() for p in periods}
    for m in _CAP_ENTITY_RE.finditer(q):
        phrase = m.group(1).strip()
        parts = phrase.split()
        # Strip leading question word if at start of sentence
        while parts and parts[0].lower() in _LEADING_QWORDS:
            parts = parts[1:]
        if not parts:
            continue
        cleaned = " ".join(parts)
        low = cleaned.lower()
        if (
            low in _STOPWORDS
            or low in _NON_ENTITY_SINGLE_WORDS
            or all(p.lower() in _NON_ENTITY_SINGLE_WORDS or p.lower() in _STOPWORDS for p in parts)
            or low in target_norms
            or low in period_norms
            or re.match(r"^(?:appendix|section|clause|exhibit|annex|schedule|table|article|rider|amendment)\b", low)
        ):
            continue
        if cleaned not in entities:
            entities.append(cleaned)

    # Attributes: remaining domain content tokens not already captured as entities/periods/versions
    used_tokens: set[str] = set()
    for item in entities + periods + versions + explicit_targets:
        used_tokens.update(_WORD_RE.findall(item.lower()))
    attr_tokens: list[str] = []
    for tok in _WORD_RE.findall(q_low):
        if len(tok) <= 2 or tok in _STOPWORDS or tok in used_tokens or tok.isdigit():
            continue
        if tok not in attr_tokens:
            attr_tokens.append(tok)

    # Query type
    is_open_ended = bool(
        re.search(r"\b(summarize|overview|explain\s+how|all\s+requirements|what\s+are\s+the\s+main)\b", q_low)
    )
    if calc_op is not None:
        qtype = "calculation"
    elif len(operands) >= 2 or len(periods) >= 2:
        qtype = "comparison"
    elif re.match(r"^(?:does|do|is|are|can|will|has|have)\b", q_low):
        qtype = "boolean_or_existence"
    elif is_open_ended:
        qtype = "synthesis"
    else:
        qtype = "lookup"

    # Build requirement slots
    slots: list[RequirementSlot] = []
    seen_slot_keys: set[tuple[str, str]] = set()

    def add_slot(kind: str, val: str, required: bool = True) -> None:
        norm = val.strip().lower()
        if not norm or (kind, norm) in seen_slot_keys:
            return
        seen_slot_keys.add((kind, norm))
        slots.append(
            RequirementSlot(
                slot_id=f"{kind}:{norm}",
                kind=kind,  # type: ignore[arg-type]
                value=val.strip(),
                normalized=norm,
                required=required,
            )
        )

    for opnd in operands:
        add_slot("operand", opnd, required=True)
    for per in periods:
        add_slot("period", per, required=True)
    for ver in versions:
        add_slot("version", ver, required=True)
    for ent in entities:
        if ent.lower() not in {o.lower() for o in operands}:
            add_slot("entity", ent, required=True)
    for tgt in explicit_targets:
        add_slot("section_target", tgt, required=True)
    if attr_tokens:
        # Top salient attributes as slots (required if no entities/operands exist)
        req_attr = len(slots) == 0
        for attr in attr_tokens[:3]:
            add_slot("attribute", attr, required=req_attr)

    return QueryRequirements(
        question=q,
        query_type=qtype,  # type: ignore[arg-type]
        entities=entities,
        attributes=attr_tokens,
        periods=periods,
        versions=versions,
        operands=operands,
        calc_op=calc_op,
        target_unit=target_unit,
        explicit_targets=explicit_targets,
        slots=slots,
        is_open_ended=is_open_ended,
    )


def _iter_local_windows(span: EvidenceSpan) -> list[str]:
    """Yields sentence windows or table-row windows (with table headers/caption attached)."""
    if span.is_table and span.table_meta:
        headers = " ".join(str(h) for h in span.table_meta.get("headers", []))
        caption = str(span.table_meta.get("caption", ""))
        units = str(span.table_meta.get("units", ""))
        prefix = f"{caption} {units} {headers}".strip()
        rows = span.table_meta.get("rows", [])
        windows = [f"{prefix} | {' | '.join(str(c) for c in r)}" for r in rows]
        if not windows:
            windows = [span.original_text]
        return windows

    sents = [s.strip() for s in _SENT_RE.split(span.original_text) if s.strip()]
    if not sents:
        return [span.original_text]
    return sents


def _contains_term(text_low: str, term_norm: str) -> bool:
    if len(term_norm) <= 3:
        if re.search(rf"\b{re.escape(term_norm)}\b", text_low):
            return True
        # Match glossary synonyms for short acronyms (FCF, MFA, RTO, RPO, SLA, TLS)
        for syn in DEFAULT_GLOSSARY.get(term_norm, ()):
            if syn.lower() in text_low:
                return True
        return False
    if term_norm in text_low:
        return True
    # Match FY2025 / FY22 against "fiscal year 2025" / "2025" / "2022"
    fy_m = re.fullmatch(r"fy\s*(\d{4})", term_norm)
    if fy_m and re.search(rf"\b{fy_m.group(1)}\b", text_low):
        return True
    fy_short = re.fullmatch(r"fy\s*(\d{2})", term_norm)
    if fy_short and re.search(rf"\b20{fy_short.group(1)}\b", text_low):
        return True
    # Match glossary synonyms for multi-letter acronyms (capex, buyback, ebitda, etc.)
    for syn in DEFAULT_GLOSSARY.get(term_norm, ()):
        if syn.lower() in text_low:
            return True
    # Match token stems for multi-word phrases
    parts = [p for p in _WORD_RE.findall(term_norm) if len(p) > 2]
    if len(parts) >= 2:
        return all(_contains_term(text_low, p) for p in parts)
    # English plural/morphological stem tolerance (logs to log, policies to policy, batches to batch)
    if term_norm.endswith("ies") and len(term_norm) >= 5:
        stem = term_norm[:-3] + "y"
        if re.search(rf"\b{re.escape(stem)}\b", text_low):
            return True
    if term_norm.endswith("es") and len(term_norm) >= 5:
        if re.search(rf"\b{re.escape(term_norm[:-2])}\b", text_low):
            return True
    if term_norm.endswith("s") and len(term_norm) >= 4:
        if re.search(rf"\b{re.escape(term_norm[:-1])}\b", text_low):
            return True
    return False


def _window_has_concrete_fact(window: str) -> bool:
    has_num = bool(re.search(r"\b\d+(?:[.,]\d+)?\b", window))
    has_neg = bool(_NEGATION_FACT_RE.search(window))
    is_ptr_only = bool(_POINTER_ONLY_RE.search(window)) and not has_num and not has_neg
    if is_ptr_only:
        return False
    return has_num or has_neg or len(window.split()) >= 7


def _span_locally_binds_slot(
    span: EvidenceSpan,
    slot: RequirementSlot,
    req: QueryRequirements,
) -> tuple[bool, bool]:
    """Returns (mentions_slot_locally, binds_concrete_value_or_fact)."""
    windows = _iter_local_windows(span)
    heading_low = f"{span.doc_title} {span.heading_path}".lower()
    attr_terms = set(req.attributes[:5])

    mentioned = False
    concrete_bound = False

    for idx, win in enumerate(windows):
        # Include immediate neighbor sentence for 2-sentence co-binding
        pair = win if idx + 1 >= len(windows) else f"{win} {windows[idx + 1]}"
        win_low = win.lower()
        pair_low = pair.lower()
        combined_ctx = f"{heading_low} {win_low}"

        slot_in_win = _contains_term(win_low, slot.normalized) or (
            slot.kind in ("section_target", "version", "entity", "operand")
            and _contains_term(combined_ctx, slot.normalized)
            and (
                any(_contains_term(win_low, part) for part in _WORD_RE.findall(slot.normalized) if len(part) > 2)
                or (
                    slot.kind == "entity"
                    and _contains_term(span.doc_title.lower(), slot.normalized)
                    and any(
                        _contains_term(win_low, other)
                        for other in (
                            [p.lower() for p in req.periods]
                            + [e.lower() for e in req.entities if e.lower() != slot.normalized]
                            + list(attr_terms)
                        )
                    )
                )
            )
        )
        if not slot_in_win:
            continue
        mentioned = True

        # Reject pure pointer sentences and Table of Contents entries ("Appendix B Enterprise Exceptions (p. 19)")
        if win_low.startswith("table of contents") or re.search(r"\btable\s+of\s+contents\s*:", win_low):
            continue
        win_no_page_refs = re.sub(r"\(\s*pp?\.\s*\d+(?:\s*(?:to|-)\s*\d+)?\s*\)", "", win, flags=re.IGNORECASE)
        has_num = bool(re.search(r"\b\d+(?:[.,]\d+)?\b", win_no_page_refs))
        has_neg = bool(_NEGATION_FACT_RE.search(win))
        if _POINTER_ONLY_RE.search(win) and not has_num and not has_neg:
            continue

        if slot.kind == "version" and span.doc_version and _contains_term(span.doc_version.lower(), slot.normalized):
            concrete_bound = True
            break

        # Structured table rows bind period/operand/entity slots directly when a numeric cell is present
        if span.is_table and has_num:
            concrete_bound = True
            break

        # Check attribute or concrete value/negation co-binding in the local window
        attr_match = (
            not attr_terms
            or any(_contains_term(pair_low, a) for a in attr_terms)
            or any(_contains_term(heading_low, a) for a in attr_terms)
            or (slot.kind in ("entity", "operand") and (has_num or has_neg))
        )
        if attr_match and _window_has_concrete_fact(win):
            concrete_bound = True
            break

    return mentioned, concrete_bound


_NON_UNIT_WORDS = {
    "of",
    "to",
    "in",
    "for",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "the",
    "a",
    "an",
    "must",
    "shall",
    "should",
    "will",
    "would",
    "can",
    "could",
    "may",
    "might",
    "have",
    "has",
    "had",
    "with",
    "from",
    "under",
    "through",
    "that",
    "this",
    "which",
    "when",
    "where",
    "who",
    "on",
    "at",
    "by",
    "as",
    "not",
    "no",
}


def _extract_primary_value_signature(text: str) -> tuple[str, str] | None:
    """Extracts primary (normalized_number, normalized_unit) from a declarative fact sentence."""
    # Strip version identifiers and structural numbering ("Section 4.1", "safeguard 6", "module 12")
    cleaned = re.sub(r"\bv\d+(?:\.\d+)*\b", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(?:section|clause|article|appendix|exhibit|schedule|rider|amendment|errata|note|table|item|module|procedure|safeguard|control|facility|unit|tier)\s+\d+(?:\.\d+)*\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    for m in _VALUE_WITH_UNIT_RE.finditer(cleaned):
        num_str = m.group("num").replace(",", "")
        unit = " ".join((m.group("unit") or m.group("prefix") or "").strip().lower().split())
        # Ignore bare years like 2024/2025 or section numbers
        if re.match(r"^(?:19|20)\d{2}$", num_str) and not m.group("prefix"):
            continue
        if unit in ("day", "days"):
            unit = "days"
        elif unit in ("hour", "hours"):
            unit = "hours"
        elif unit in ("month", "months"):
            unit = "months"
        elif unit in ("year", "years"):
            unit = "years"
        elif unit in ("%", "percent"):
            unit = "%"
        elif unit in ("$", "usd"):
            unit = "usd"
        elif unit in _NON_UNIT_WORDS or (unit and unit.split()[0] in _NON_UNIT_WORDS):
            unit = ""
        if unit or m.group("prefix"):
            return (num_str, unit)
    return None


def _is_link_relevant_to_query(
    context_clause: str,
    raw_target: str,
    req: QueryRequirements,
) -> bool:
    """Determines whether an outgoing cross-reference applies to the queried entity/attribute."""
    clause_low = f"{context_clause} {raw_target}".lower()
    # Explicit section/appendix requested directly by user
    for tgt in req.explicit_targets:
        if tgt.lower() in clause_low:
            return True

    # Check if clause explicitly mentions a queried entity/operand
    query_subjects = [s.lower() for s in (req.entities + req.operands)]
    if query_subjects:
        if any(_contains_term(clause_low, subj) for subj in query_subjects):
            return True
        # Check if clause names a DIFFERENT capitalized subject (e.g., "Enterprise exceptions..." when query asks "Standard")
        clause_caps = [
            c.strip().lower()
            for c in _CAP_ENTITY_RE.findall(context_clause)
            if c.strip().lower() not in _STOPWORDS
            and not re.match(r"^(?:appendix|section|clause|exhibit|annex|schedule|table|article|rider|amendment)\b", c.strip().lower())
        ]
        if clause_caps and not any(cc in query_subjects or any(qs in cc for qs in query_subjects) for cc in clause_caps):
            return False

    # Otherwise check attribute overlap when no conflicting subject restricts the clause
    if req.attributes and any(_contains_term(clause_low, a) for a in req.attributes[:4]):
        # Do not follow exception links if the clause explicitly says "exception" for another tier
        if not query_subjects:
            return True
    return False


def check_evidence(
    req: QueryRequirements,
    evidence: Sequence[EvidenceSpan],
    store: IndexStore,
    scope: ScopeFilter | None,
    config: AppConfig,
) -> EvidenceCheckResult:
    """Runs the 6-class deterministic evidence sufficiency and gap detector."""
    result = EvidenceCheckResult()
    if not evidence:
        result.gaps.append(
            Gap(
                gap_type=GapType.MISSING_SLOT,
                reason_code="no_in_scope_evidence",
                description="No in-scope passages matched the query.",
                missing_item=req.question,
                is_structural_impossibility=True,
            )
        )
        result.has_critical_gap = True
        result.has_structural_impossibility = True
        result.impossibility_reasons.append("No in-scope evidence found.")
        return result

    present_node_ids = {ev.node_id for ev in evidence}
    # Also track parent section IDs of present leaf spans so a resolved section target counts as present
    present_section_ids: set[str] = set(present_node_ids)
    for ev in evidence:
        meta = store.get_node_meta(ev.node_id, scope)
        if meta and meta.parent_id:
            present_section_ids.add(meta.parent_id)

    # 1. Local co-binding across all requirement slots
    slot_bindings: dict[str, list[str]] = {}
    bound_span_set: set[str] = set()
    missing_required_slots: list[RequirementSlot] = []

    for slot in req.slots:
        matched_ids: list[str] = []
        for ev in evidence:
            _, concrete = _span_locally_binds_slot(ev, slot, req)
            if concrete:
                matched_ids.append(ev.span_id)
                bound_span_set.add(ev.span_id)
        slot_bindings[slot.slot_id] = matched_ids
        if slot.required and not matched_ids:
            missing_required_slots.append(slot)

    result.slot_bindings = slot_bindings
    result.bound_span_ids = [ev.span_id for ev in evidence if ev.span_id in bound_span_set]

    # Emit Class 1: MISSING_SLOT
    for slot in missing_required_slots:
        # Check if explicit period or comparison operand is completely missing anywhere in text or filing metadata
        completely_absent = not any(
            _contains_term(f"{ev.doc_title} {ev.source_path} {ev.heading_path} {ev.original_text}".lower(), slot.normalized)
            for ev in evidence
        )
        # Fiscal quarter operands (e.g. "Q2 of FY2024") often appear in 10-Q tables by calendar end date
        # (e.g. "July 29, 2023") rather than verbatim "Q2 of FY2024", so do not hard-abstain before generation
        # when a quarterly filing is already present.
        is_fiscal_quarter_operand = bool(re.search(r"\bq[1-4]\b", slot.normalized)) and any(
            "10q" in f"{ev.source_path} {ev.doc_title}".lower()
            or "10-q" in f"{ev.source_path} {ev.doc_title}".lower()
            or "quarter" in ev.original_text.lower()
            for ev in evidence
        )
        # Only mark as structural impossibility for explicit multi-period / multi-operand missing inputs
        is_struct_imp = (
            completely_absent
            and not is_fiscal_quarter_operand
            and slot.kind in ("period", "operand")
            and (len(req.periods) >= 2 or len(req.operands) >= 2 or req.calc_op is not None)
        )
        result.gaps.append(
            Gap(
                gap_type=GapType.MISSING_SLOT,
                reason_code=f"missing_{slot.kind}",
                description=f"Missing concrete evidence bound to {slot.kind} '{slot.value}'.",
                missing_item=slot.value,
                is_structural_impossibility=is_struct_imp,
            )
        )

    # 1b. Missing or incomplete primary financial statement table on multi-page filing queries
    q_low_stmt = req.question.lower()
    is_multipage_filing = any((ev.start_page or 0) >= 8 for ev in evidence)
    if is_multipage_filing and any(cue in q_low_stmt for cue in EXPLICIT_STATEMENT_CUES):
        groups_by_tid: dict[str, list[EvidenceSpan]] = defaultdict(list)
        for ev in evidence:
            grp_key = ev.table_id if (ev.is_table and ev.table_id) else f"span:{ev.span_id}"
            groups_by_tid[grp_key].append(ev)
        for st_key in infer_statement_targets(req.question)[:3]:
            req_score = 2.0 if st_key == "cover_securities" else 3.5
            best_tid: str | None = None
            best_grp: list[EvidenceSpan] = []
            best_sc = 0.0
            for grp_key, grp in groups_by_tid.items():
                sc = score_statement_group(grp, st_key)
                if sc > best_sc:
                    best_sc = sc
                    best_tid = grp_key
                    best_grp = grp
            if best_sc < req_score:
                result.gaps.append(
                    Gap(
                        gap_type=GapType.MISSING_SLOT,
                        reason_code="missing_statement",
                        description=f"Primary financial statement '{st_key}' is not yet in evidence.",
                        missing_item=st_key,
                    )
                )
            elif st_key != "cover_securities" and best_tid and not best_tid.startswith("span:"):
                rg_count = int(best_grp[0].table_meta.get("row_group_count", 1))
                target_blocks = min(rg_count, 8)
                if len(best_grp) < target_blocks:
                    result.gaps.append(
                        Gap(
                            gap_type=GapType.MISSING_SLOT,
                            reason_code="missing_statement",
                            description=(
                                f"Primary financial statement '{st_key}' is incomplete "
                                f"({len(best_grp)}/{rg_count} row blocks in evidence)."
                            ),
                            missing_item=st_key,
                        )
                    )

    # 1c. Missing document outline section or missing salient query attribute on deep multi-page filings
    is_long_multipage = any((ev.start_page or 0) >= 12 for ev in evidence)
    outline_topics = infer_outline_topics(req.question) if is_long_multipage else []
    already_descended_outline = any(
        ev.source_channel in ("traversal:outline_descent", "traversal:attr_lookup")
        for ev in evidence
    )
    _GENERIC_DEEP_ATTRS = frozenset(
        {
            "based", "using", "fiscal", "company", "report", "reported", "financials",
            "financial", "overall", "business", "profile", "metric", "useful", "relevant",
            "healthy", "stable", "trend", "change", "between", "roughly", "primary",
            "major", "largest", "highest", "lowest", "worst", "best", "materially",
            "important", "ongoing", "performed", "represented", "represent", "exclude",
            "impact", "please", "state", "explain", "information", "provided", "primarily",
            "mentioned", "historical", "historically", "consistent", "fluctuating", "subject",
            "growth", "company", "companies", "segments", "segment", "large", "small", "three",
            "main", "period", "market", "domestic", "region", "product", "products", "service",
            "services", "category", "categories", "topline", "performance", "during",
        }
    )
    top8_text_low = " ".join(ev.original_text.lower() for ev in evidence[:8])
    missing_salient_attrs = [
        attr
        for attr in req.attributes[:5]
        if (len(attr) >= 5 or attr in DEFAULT_GLOSSARY)
        and attr not in _GENERIC_DEEP_ATTRS
        and not _contains_term(top8_text_low, attr)
    ]

    if outline_topics and not already_descended_outline:
        topic_kws: list[str] = []
        for topic in outline_topics:
            spec = OUTLINE_TOPIC_CUES.get(topic)
            if spec:
                topic_kws.extend(spec[1])
        strong_heading_hits = sum(
            1
            for ev in evidence[:8]
            if any(kw in ev.heading_path.lower() for kw in topic_kws)
        )
        if strong_heading_hits < 2 or not result.bound_span_ids or bool(missing_salient_attrs):
            result.gaps.append(
                Gap(
                    gap_type=GapType.MISSING_SLOT,
                    reason_code="missing_section_outline",
                    description=(
                        f"Document outline section for topic(s) {', '.join(outline_topics)} "
                        "is not strongly covered in initial hits."
                    ),
                    missing_item=",".join(outline_topics),
                )
            )
    if is_long_multipage and missing_salient_attrs and not already_descended_outline:
        for m_attr in missing_salient_attrs[:2]:
            result.gaps.append(
                Gap(
                    gap_type=GapType.MISSING_SLOT,
                    reason_code="missing_attribute_deep",
                    description=f"Salient query concept '{m_attr}' is absent from initial top hits.",
                    missing_item=m_attr,
                )
            )

    # 2. Class 2: UNRESOLVED_REFERENCE (outgoing relevant cross_ref + incoming overrides_or_amends)
    seen_ref_gaps: set[tuple[str, str]] = set()
    for ev in evidence:
        resolved_pairs, unresolved_links = store.get_links_for_node(
            ev.node_id, scope, direction="both"
        )
        # Outgoing unresolved links (target missing from index!)
        for lnk in unresolved_links:
            if not _is_link_relevant_to_query(lnk.context_clause, lnk.raw_target, req):
                continue
            key = ("unresolved", lnk.raw_target.lower())
            if key in seen_ref_gaps:
                continue
            seen_ref_gaps.add(key)
            # Structural impossibility if no concrete span already answers the missing required entity/slot
            has_alt = bool(result.bound_span_ids) and not missing_required_slots
            is_imp = not has_alt
            result.gaps.append(
                Gap(
                    gap_type=GapType.UNRESOLVED_REFERENCE,
                    reason_code="missing_reference_target",
                    description=(
                        f"Referenced target '{lnk.raw_target}' (from {ev.locator}) "
                        f"is missing from the index."
                    ),
                    missing_item=lnk.raw_target,
                    source_node_id=ev.node_id,
                    target_node_id=None,
                    raw_target=lnk.raw_target,
                    is_structural_impossibility=is_imp,
                )
            )

        # Resolved outgoing cross_ref AND incoming overrides_or_amends
        for lnk, target_meta in resolved_pairs:
            if target_meta is None:
                continue
            target_id = target_meta.node_id
            already_present = (
                target_id in present_section_ids
                or any(sid in {e.span_id for e in evidence} for sid in target_meta.span_ids)
            )
            if already_present:
                continue

            if lnk.link_type == "overrides_or_amends" and lnk.source_node_id != ev.node_id:
                # Only pull incoming amendments for spans that genuinely bind the queried entity/attributes
                span_matches_attrs = not req.attributes or any(
                    _contains_term(ev.original_text.lower(), a) for a in req.attributes[:3]
                )
                if (ev.span_id in bound_span_set and span_matches_attrs) or (
                    not bound_span_set and ev.span_id == evidence[0].span_id and span_matches_attrs
                ):
                    key = ("incoming_override", target_id)
                    if key not in seen_ref_gaps:
                        seen_ref_gaps.add(key)
                        result.gaps.append(
                            Gap(
                                gap_type=GapType.UNRESOLVED_REFERENCE,
                                reason_code="incoming_amendment_unretrieved",
                                description=(
                                    f"Active amendment/override '{target_meta.title}' modifies "
                                    f"retrieved section '{ev.heading_path}'."
                                ),
                                missing_item=target_meta.title,
                                source_node_id=ev.node_id,
                                target_node_id=target_id,
                                raw_target=lnk.raw_target,
                            )
                        )
            elif lnk.link_type == "cross_ref" and lnk.source_node_id == ev.node_id:
                if not _is_link_relevant_to_query(lnk.context_clause, lnk.raw_target, req):
                    continue
                key = ("outgoing_xref", target_id)
                if key not in seen_ref_gaps:
                    seen_ref_gaps.add(key)
                    result.gaps.append(
                        Gap(
                            gap_type=GapType.UNRESOLVED_REFERENCE,
                            reason_code="unresolved_cross_reference",
                            description=(
                                f"Relevant cross-reference to '{lnk.raw_target}' "
                                f"({target_meta.title}) is not yet in evidence."
                            ),
                            missing_item=lnk.raw_target,
                            source_node_id=ev.node_id,
                            target_node_id=target_id,
                            raw_target=lnk.raw_target,
                        )
                    )

    # 2b. Cross-document bridging clues: check missing query attributes ONLY against
    # the entity-anchored causal chain (required-entity bound + entity-mentioning + traversal spans),
    # so unrelated distractor docs matching only generic attributes cannot mask Hop-2 / Hop-3 gaps.
    if config.traversal.clue_chaining_enabled and req.attributes:
        trav_spans = [ev for ev in evidence if ev.source_channel.startswith("traversal:")]
        entity_terms = [e.lower() for e in (req.entities + req.operands) if len(e) >= 3]
        entity_bound_ids: set[str] = set()
        for slot in req.slots:
            if slot.kind in ("entity", "operand", "section_target"):
                entity_bound_ids.update(slot_bindings.get(slot.slot_id, []))
        # Rank initial entity-anchored spans by how many query entities they match (weighted by specificity)
        scored_hop1: list[tuple[int, EvidenceSpan]] = []
        for ev in evidence:
            if ev.source_channel.startswith("traversal:"):
                continue
            ev_low = ev.original_text.lower()
            ent_score = sum(
                (2 if " " in et or len(et) >= 5 else 1)
                for et in entity_terms
                if _contains_term(ev_low, et)
            )
            if ent_score > 0:
                scored_hop1.append((ent_score, ev))
            elif ev.span_id in entity_bound_ids:
                scored_hop1.append((1, ev))
        if scored_hop1:
            max_ent_score = max(sc for sc, _ in scored_hop1)
            hop1_anchored = [ev for sc, ev in scored_hop1 if sc == max_ent_score]
        else:
            hop1_anchored = []
        # Build causal chain: reached traversal spans + Hop-1 entity-anchored spans
        chain_spans: list[EvidenceSpan] = []
        seen_chain_ids: set[str] = set()
        for ev in (*trav_spans, *hop1_anchored):
            if ev.span_id not in seen_chain_ids:
                seen_chain_ids.add(ev.span_id)
                chain_spans.append(ev)
        if chain_spans:
            chain_blob_low = " ".join(ev.original_text.lower() for ev in chain_spans)
            missing_attrs = [a for a in req.attributes[:6] if not _contains_term(chain_blob_low, a)]
            if missing_attrs:
                chain_doc_ids = {ev.doc_id for ev in chain_spans}
                chain_node_ids = {ev.node_id for ev in chain_spans}
                prior_codes = re.findall(r"\b[A-Z]{2,6}-\d{2,6}(?:-[A-Z0-9]{1,6})?\b", chain_blob_low.upper())
                hop1_clues = extract_bridging_clues(hop1_anchored[:3], req, max_clues=4) if hop1_anchored else []
                clues = extract_bridging_clues(
                    chain_spans[:4],
                    req,
                    max_clues=config.traversal.max_bridging_clues + 1,
                    anchor_terms=prior_codes + hop1_clues,
                )
                for clue in clues:
                    is_code_clue = bool(re.fullmatch(r"[A-Z]{2,6}-\d{2,6}(?:-[A-Z0-9]{1,6})?", clue))
                    # Query FTS5 on the exact bridging clue alone so ubiquitous query attributes never dilute IDF
                    clue_hits = store.search_bm25_nodes(clue, scope, {"leaf"}, top_k=10)
                    for nid, _ in clue_hits:
                        if nid in chain_node_ids:
                            continue
                        meta = store.get_node_meta(nid, scope)
                        if meta is None:
                            continue
                        # Require cross-document bridge (or exact structured code bridge)
                        if meta.doc_id in chain_doc_ids and not is_code_clue:
                            continue
                        target_spans = store.get_evidence_spans_for_nodes([nid], scope).get(nid, [])
                        if not target_spans:
                            continue
                        t_low = " ".join(sp.original_text.lower() for sp in target_spans)
                        if _contains_term(t_low, clue.lower()) and any(
                            _contains_term(t_low, ma) for ma in missing_attrs
                        ):
                            key = ("clue_bridge", nid)
                            if key not in seen_ref_gaps:
                                seen_ref_gaps.add(key)
                                result.gaps.append(
                                    Gap(
                                        gap_type=GapType.UNRESOLVED_REFERENCE,
                                        reason_code="bridging_clue_unretrieved",
                                        description=(
                                            f"Bridging clue '{clue}' links to unretrieved evidence "
                                            f"'{meta.title}' covering missing attribute(s) {missing_attrs[:2]}."
                                        ),
                                        missing_item=clue,
                                        target_node_id=nid,
                                        raw_target=clue,
                                    )
                                )
                                break

    # 3. Class 3: MISSING_DEFINITION
    # Scope definition lookup strictly to retrieved documents so large corpora stay fast (< 5 ms).
    ev_doc_ids = sorted({ev.doc_id for ev in evidence})
    all_defs = store.list_definitions_for_docs(ev_doc_ids, scope)
    if all_defs:
        q_low = req.question.lower()
        defs_per_doc: dict[str, int] = defaultdict(int)
        for d in all_defs:
            defs_per_doc[d.doc_id] += 1
        _GENERIC_DEF_TERMS = {
            "united states",
            "common stock",
            "net income",
            "operating income",
            "cash flows",
            "total assets",
            "fair value",
            "long-term debt",
            "fiscal year",
            "income taxes",
            "balance sheet",
            "board of directors",
        }
        # Only inspect top relevant spans whose text aligns with query attributes
        def_candidate_spans = []
        for ev in (
            [e for e in evidence if e.span_id in bound_span_set] or list(evidence[:2])
        )[:3]:
            if not req.attributes or any(_contains_term(ev.original_text.lower(), a) for a in req.attributes[:4]):
                def_candidate_spans.append(ev)
        seen_defs: set[str] = set()
        for defn in all_defs:
            if defn.node_id in present_node_ids or defn.normalized_term in seen_defs:
                continue
            if defn.normalized_term in _GENERIC_DEF_TERMS:
                continue
            in_query = _contains_term(q_low, defn.normalized_term)
            # On massive filings with > 25 auto-extracted accounting terms, only escalate on explicit query terms
            if not in_query and defs_per_doc.get(defn.doc_id, 0) > 25:
                continue
            in_bound_same_doc = False
            if not in_query:
                for ev in def_candidate_spans:
                    if ev.doc_id != defn.doc_id:
                        continue
                    for win in _iter_local_windows(ev):
                        win_low = win.lower()
                        if _contains_term(win_low, defn.normalized_term) and (
                            not req.attributes
                            or any(_contains_term(win_low, a) for a in req.attributes[:4])
                            or any(_contains_term(win_low, e.lower()) for e in req.entities)
                        ):
                            in_bound_same_doc = True
                            break
                    if in_bound_same_doc:
                        break
            is_formal_term = " " in defn.term and defn.term[0].isupper()
            if in_query or (in_bound_same_doc and is_formal_term):
                seen_defs.add(defn.normalized_term)
                result.gaps.append(
                    Gap(
                        gap_type=GapType.MISSING_DEFINITION,
                        reason_code="missing_defined_term",
                        description=f"Defined term '{defn.term}' is referenced without its definition.",
                        missing_item=defn.term,
                        target_node_id=defn.node_id,
                    )
                )

    # 4. Class 4: INCOMPLETE_TABLE_OR_BOUNDARY
    present_span_ids = {ev.span_id for ev in evidence}
    seen_tables: set[str] = set()
    for ev in evidence:
        if ev.is_table and ev.table_id and ev.table_id not in seen_tables and ev.span_id in bound_span_set:
            seen_tables.add(ev.table_id)
            rg_count = int(ev.table_meta.get("row_group_count", 1))
            is_row_span = bool(ev.table_meta.get("is_row_span", False))
            needs_more_rows = (
                bool(missing_required_slots)
                or is_comparative_or_breakdown_query(req.question)
                or (not is_row_span and (req.calc_op is not None or req.query_type == "comparison"))
                or (is_row_span and len(req.operands) >= 2)
            )
            if rg_count > 1 and needs_more_rows:
                siblings = store.get_table_sibling_spans(ev.table_id, scope)
                missing_sibs = [s for s in siblings if s.span_id not in present_span_ids]
                if missing_sibs:
                    result.gaps.append(
                        Gap(
                            gap_type=GapType.INCOMPLETE_TABLE_OR_BOUNDARY,
                            reason_code="incomplete_split_table",
                            description=f"Split table '{ev.heading_path}' has unretrieved row groups.",
                            missing_item=ev.heading_path,
                            source_node_id=ev.node_id,
                            target_node_id=missing_sibs[0].node_id,
                        )
                    )
        elif not ev.is_table and ev.span_id in bound_span_set:
            sents = [s.strip() for s in _SENT_RE.split(ev.original_text) if s.strip()]
            tail = " ".join(sents[-config.routing.max_boundary_sentences :]) if sents else ""
            if _CONTINUATION_CUE_RE.search(tail):
                neighbors = store.get_neighbors(ev.node_id, scope, radius=1)
                unseen = [nb for nb in neighbors if nb.node_id not in present_node_ids]
                if unseen:
                    result.gaps.append(
                        Gap(
                            gap_type=GapType.INCOMPLETE_TABLE_OR_BOUNDARY,
                            reason_code="boundary_continuation",
                            description=f"Passage '{ev.heading_path}' ends with a continuation cue.",
                            missing_item=ev.heading_path,
                            source_node_id=ev.node_id,
                            target_node_id=unseen[0].node_id,
                        )
                    )

    # 4b. Cross-page reconciliation / financial table continuation (page P -> page P+1)
    if is_multipage_filing:
        present_pages = {(ev.doc_id, ev.start_page) for ev in evidence if ev.start_page is not None}
        seen_next_pages: set[tuple[str, int]] = set()
        for ev in evidence[:8]:
            if ev.start_page is None:
                continue
            ev_low = f"{ev.heading_path} {ev.original_text[:400]}".lower()
            is_recon_or_sched = any(
                k in ev_low
                for k in (
                    "reconciliation of non-gaap",
                    "reconciliation of adjusted",
                    "adjusted ebitda",
                    "worldwide sales change",
                    "the following table reconciles",
                )
            )
            if not is_recon_or_sched:
                continue
            next_p = ev.start_page + 1
            if (ev.doc_id, next_p) in present_pages or (ev.doc_id, next_p) in seen_next_pages:
                continue
            next_tbls = store.list_page_table_spans(ev.doc_id, next_p, scope, limit=4)
            if next_tbls:
                seen_next_pages.add((ev.doc_id, next_p))
                result.gaps.append(
                    Gap(
                        gap_type=GapType.INCOMPLETE_TABLE_OR_BOUNDARY,
                        reason_code="next_page_table_continuation",
                        description=f"Financial reconciliation/schedule on p. {ev.start_page} continues on p. {next_p}.",
                        missing_item=f"p. {next_p} continuation table",
                        source_node_id=ev.node_id,
                        target_node_id=next_tbls[0].node_id,
                    )
                )

    # 5. Class 5: CONFLICTING_EVIDENCE
    # Group bound spans by normalized value signature for the primary queried entity/attribute
    if len(result.bound_span_ids) >= 2 and req.query_type in ("lookup", "boolean_or_existence"):
        value_to_spans: dict[tuple[str, str], list[EvidenceSpan]] = defaultdict(list)
        bound_ev = [ev for ev in evidence if ev.span_id in bound_span_set]
        specific_entities = [e.lower() for e in req.entities if " " in e or len(e) >= 5] or [
            e.lower() for e in req.entities
        ]
        for ev in bound_ev:
            for win in _iter_local_windows(ev):
                win_low = win.lower()
                if specific_entities and not any(_contains_term(win_low, e) for e in specific_entities):
                    continue
                if req.attributes and not any(_contains_term(win_low, a) for a in req.attributes[:3]):
                    continue
                sig = _extract_primary_value_signature(win)
                if sig is not None:
                    value_to_spans[sig].append(ev)
                    break
        # Check if multiple distinct values exist for the SAME unit across different documents/versions
        by_unit: dict[str, list[tuple[str, EvidenceSpan]]] = defaultdict(list)
        for (num_s, unit_s), evs in value_to_spans.items():
            for ev in evs:
                by_unit[unit_s].append((num_s, ev))
        for unit_s, entries in by_unit.items():
            distinct_nums = {num_s for num_s, _ in entries}
            distinct_docs = {ev.doc_id for _, ev in entries}
            if len(distinct_nums) >= 2 and len(distinct_docs) >= 2:
                conflict_ids = list(dict.fromkeys(ev.span_id for _, ev in entries))
                result.conflict_span_ids = conflict_ids
                result.gaps.append(
                    Gap(
                        gap_type=GapType.CONFLICTING_EVIDENCE,
                        reason_code="conflicting_active_sources",
                        description=(
                            f"Active sources report conflicting values ({sorted(distinct_nums)} {unit_s}) "
                            f"for the same query."
                        ),
                        missing_item=f"conflict resolution ({', '.join(sorted(distinct_nums))})",
                        conflicting_span_ids=conflict_ids,
                    )
                )
                break

    # 6. Class 6: UNCERTAIN_RANKING (configurable secondary heuristic when no strong bound hit)
    if config.routing.enable_secondary_heuristics and not result.gaps and not result.bound_span_ids:
        top1 = evidence[0].rrf_score
        top4 = evidence[min(3, len(evidence) - 1)].rrf_score
        margin_ratio = ((top1 - top4) / top1) if top1 > 1e-9 else 0.0
        q_terms = _norm_tokens(req.question)
        top_text_terms = _norm_tokens(" ".join(ev.original_text for ev in evidence[:3]))
        coverage = (len(q_terms & top_text_terms) / len(q_terms)) if q_terms else 1.0
        if (
            (top1 > 0 and top1 < config.routing.min_top1_rrf_score)
            or (coverage < config.routing.min_entity_coverage)
            or (len(evidence) >= 4 and margin_ratio < config.routing.min_rank_margin_ratio and coverage < 0.75)
        ):
            result.gaps.append(
                Gap(
                    gap_type=GapType.UNCERTAIN_RANKING,
                    reason_code="weak_or_flat_ranking",
                    description=(
                        f"Weak initial coverage (coverage={coverage:.2f}, top1={top1:.4f}, "
                        f"margin={margin_ratio:.2f})."
                    ),
                    missing_item="stronger supporting section",
                )
            )

    result.has_critical_gap = len(result.gaps) > 0
    imposs = [g.description for g in result.gaps if g.is_structural_impossibility]
    result.has_structural_impossibility = len(imposs) > 0
    result.impossibility_reasons = imposs
    return result
