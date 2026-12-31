"""Cross-document clue extraction for SAG2-style multi-hop traversal without LLM calls."""

from __future__ import annotations

import re
from typing import Sequence

from deeperrag.models import EvidenceSpan, QueryRequirements

# Structured identifiers & bridge codes: INC-4412, CHG-882, SRV-01, PO-2025-11, CVE-2025-1234, Clause 7B
_CODE_CLUE_RE = re.compile(r"\b([A-Z]{2,6}-\d{2,6}(?:-[A-Z0-9]{1,6})?|CA\d{2}-[A-Za-z0-9:_-]+)\b")
_HE_REF_CLUE_RE = re.compile(r"(?:החלטה\s+(?:מס['׳]?\s*)?\d{1,5}|פ/\d{1,5}/26|סעיף\s+\d{1,4}[א-ת]?)")
# Capitalized multi-word named entities / services / reports / customers (2 to 4 title-cased words)
_ENTITY_CLUE_RE = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){1,3})\b")
_QUOTED_CLUE_RE = re.compile(r'["\u201c]([\u0590-\u05ffA-Za-z0-9][\u0590-\u05ffA-Za-z0-9 _\-/]{2,45})["\u201d]')

_GENERIC_CLUES = frozenset(
    {
        "effective date",
        "table of contents",
        "main policy",
        "standard tier",
        "enterprise tier",
        "business days",
        "calendar days",
        "united states",
        "annual report",
        "financial report",
        "service level agreement",
        "master services agreement",
        "change control board",
        "executive summary",
        "consolidated statements",
        "operating margin",
        "net income",
    }
)


_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_bridging_clues(
    spans: Sequence[EvidenceSpan],
    requirements: QueryRequirements,
    max_clues: int = 4,
    anchor_terms: Sequence[str] | None = None,
) -> list[str]:
    """Extracts high-signal bridging clues from Hop-1/Hop-2 spans not already named in the user query.

    Prioritizes sentences inside each span that mention queried entities/anchor terms so multi-entry
    tables or logs extract only the relevant row's bridge IDs and named entities.
    """
    q_low = requirements.question.lower()
    q_known = {e.lower() for e in (requirements.entities + requirements.operands + requirements.explicit_targets)}
    anchors = [
        a.lower()
        for a in list(requirements.entities) + list(requirements.operands) + list(anchor_terms or [])
        if len(a) >= 3
    ]

    code_clues: list[str] = []
    entity_clues: list[str] = []
    seen: set[str] = set()

    for sp in spans[:4]:
        # Prefer sentences locally containing a queried entity or prior-hop anchor term
        raw_sents = [s.strip() for s in _SENT_BOUNDARY_RE.split(sp.original_text) if s.strip()]
        if anchors and len(raw_sents) > 1:
            matched_sents = [s for s in raw_sents if any(anc in s.lower() for anc in anchors)]
            target_texts = matched_sents if matched_sents else raw_sents
        else:
            target_texts = raw_sents or [sp.original_text]

        text = "\n".join(target_texts)
        for code in _CODE_CLUE_RE.findall(text):
            low = code.lower()
            if low in q_low or low in seen:
                continue
            seen.add(low)
            code_clues.append(code)

        for href in _HE_REF_CLUE_RE.findall(text):
            clean_ref = " ".join(href.split()).strip()
            low = clean_ref.lower()
            if low in q_low or low in seen:
                continue
            seen.add(low)
            code_clues.append(clean_ref)

        for qt in _QUOTED_CLUE_RE.findall(text):
            clean = " ".join(qt.split()).strip()
            low = clean.lower()
            if len(clean) < 4 or low in q_low or low in q_known or low in _GENERIC_CLUES or low in seen:
                continue
            seen.add(low)
            entity_clues.append(clean)

        for ent in _ENTITY_CLUE_RE.findall(text):
            clean = " ".join(ent.split()).strip()
            low = clean.lower()
            if (
                len(clean) < 5
                or low in q_low
                or low in q_known
                or low in _GENERIC_CLUES
                or low in seen
                or re.match(r"^(?:section|appendix|exhibit|annex|schedule|table|article|rider|amendment|note)\b", low)
            ):
                continue
            # Skip document's own title repeated inside heading/prose
            if sp.doc_title and low in sp.doc_title.lower():
                continue
            seen.add(low)
            entity_clues.append(clean)

    combined = code_clues + entity_clues
    return combined[:max_clues]
