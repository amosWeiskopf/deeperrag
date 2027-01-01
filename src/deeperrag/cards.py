"""Document cards and IDF-weighted rare-name/year routing for multi-document corpora."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from deeperrag.models import DocumentCard

CARD_MAX_CHARS = 3000

_YEAR_RE = re.compile(r"(?<!\d)(19[5-9]\d|20\d\d)(?!\d)")
_PERIOD_YEAR_RE = re.compile(
    r"(?:(?:year|period|quarter|months)\s+ended|fiscal(?:\s+year)?|effective\s+date|as\s+of|fy)\s*"
    r"(?:[A-Za-z]+\s+\d{1,2},?\s+)?(19[5-9]\d|20\d\d)",
    re.IGNORECASE,
)
_YEAR_QUERY_RE = re.compile(r"(?<!\d)(?:fy|cy|q[1-4])?[\s'’]?(19[5-9]\d|20\d\d)(?!\d)", re.IGNORECASE)
_SHORT_FY_RE = re.compile(r"(?<!\d)(?:fy|cy|q[1-4])[\s'’]?(\d{2})(?!\d)", re.IGNORECASE)
_SHORT_QY_RE = re.compile(r"(?<!\d)q[1-4][\s'’](\d{2})(?!\d)", re.IGNORECASE)
_SPLIT_NAME_RE = re.compile(
    r"[_\-.\s]+|(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])"
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0590-\u05ff][A-Za-z0-9\u0590-\u05ff&.'\"-]*")
_HEBREW_RE = re.compile(r"[\u0590-\u05ff]")
_WORD_PARTS_RE = re.compile(r"[^\W_]+", re.UNICODE)
_HEBREW_STOPWORDS = frozenset(
    {
        "את", "של", "על", "עם", "אל", "מן", "לא", "גם", "כי", "או", "אם", "אשר",
        "הוא", "היא", "הם", "הן", "זה", "זו", "אלה", "אלו", "כל", "כדי", "בין",
        "לפי", "לפני", "אחרי", "תחת", "מתוך", "בנושא", "בדבר", "לעניין", "חוק",
        "הצעת", "סעיף", "ממשלה", "הממשלה", "כנסת", "הכנסת", "ועדת", "הוועדה",
        "ישראל", "מדינת", "המדינה", "שנת", "השר", "משרד", "המשרד",
    }
)
_SENT_START_RE = re.compile(r"(?:^|[.?!:]\s+)([A-Za-z0-9][A-Za-z0-9&.'-]*)")

_NOT_NAMES = frozenset(
    """
    fy fq q1 q2 q3 q4 cy usd eur gbp eps gaap ebit ebitda capex opex cogs r&d
    yoy qoq ttm ltm ceo cfo sec usa uk eu roe roa roi ar ap ppe sla api sdk
    pdf html csv json xml sql http tls ach swift hipaa soc mfa
    what which who whom whose when where why how is are was were do does did
    has have had can could will would should shall may might must please
    if assume assuming given calculate compute find list show explain describe
    summarize compare as for in on at by from with the a an this that these
    those there it its our we you your between since after before during under
    over about roughly total net give tell provide identify state answer
    standard enterprise section appendix exhibit annex schedule table article
    rider amendment note policy document report manual agreement specification
    free cash net gross total operating income revenue sales assets debt equity
    margin ratio flow flows statement statements balance sheet fiscal quarter
    """.split()
)
_PERIOD_TOKEN_RE = re.compile(r"^(?:fy|cy|q[1-4])[\s'’]?\d{2,4}$", re.IGNORECASE)


def filename_words(path: str | Path) -> str:
    """Converts 'AMCOR_2023Q4_10K.pdf' into 'AMCOR 2023 Q 4 10 K'."""
    stem = Path(path).stem
    return " ".join(w for w in _SPLIT_NAME_RE.split(stem) if w)


def extract_years(text: str) -> list[int]:
    years = {int(y) for y in _YEAR_RE.findall(text)}
    return sorted(years)


def extract_query_years(query: str) -> list[int]:
    found = {int(y) for y in _YEAR_QUERY_RE.findall(query)}
    for short in _SHORT_QY_RE.findall(query) + _SHORT_FY_RE.findall(query):
        yr = int(short)
        found.add(yr + (1900 if yr >= 50 else 2000))
    return sorted(found)


def extract_query_name_terms(query: str) -> list[str]:
    """Extracts capitalised entity/company/system names likely identifying a specific document."""
    sent_starts = {m.group(1) for m in _SENT_START_RE.finditer(query)}
    seen: set[str] = set()
    names: list[str] = []
    for tok in _TOKEN_RE.findall(query):
        clean = tok.strip(".,'\"():;")
        # Strip English possessive suffixes ("AES's" -> "AES", "3M's" -> "3M", "Boeing's" -> "Boeing")
        clean = re.sub(r"(?:['\u2019]s|s['\u2019])$", lambda m: "s" if m.group(0).startswith("s") else "", clean, flags=re.IGNORECASE)
        if len(clean) < 2:
            continue
        low = clean.lower()
        if low in _NOT_NAMES or _PERIOD_TOKEN_RE.match(low):
            continue
        is_hebrew = bool(_HEBREW_RE.search(clean))
        if is_hebrew:
            if len(clean) < 3 or clean in _HEBREW_STOPWORDS:
                continue
        else:
            is_cap = clean[0].isupper() or any(ch.isupper() for ch in clean[1:])
            is_alnum_code = bool(re.match(r"^[A-Z0-9]{2,}-[A-Z0-9]+$", clean)) or bool(
                re.match(r"^\d+[A-Z]$", clean)
            )
            if not (is_cap or is_alnum_code):
                continue
            # Drop single sentence-initial capitalized common verbs/starters
            if clean in sent_starts and clean.istitle() and low in _NOT_NAMES:
                continue
        if low not in seen:
            seen.add(low)
            names.append(low)
    return names


def build_document_card(
    doc_id: str,
    title: str,
    source_path: str,
    cover_text: str,
    top_headings: Sequence[str],
    effective_date: str | None = None,
) -> DocumentCard:
    fname = filename_words(source_path)
    cover = " ".join(cover_text.split())[:CARD_MAX_CHARS]
    headings_joined = " | ".join(h.strip() for h in top_headings[:40] if h.strip())
    years = sorted(
        set(extract_years(fname))
        | set(extract_years(title))
        | {int(y) for y in _PERIOD_YEAR_RE.findall(cover)}
        | set(extract_years(effective_date or ""))
    )
    card_text = "\n".join(x for x in (title, fname, headings_joined, cover) if x)
    return DocumentCard(
        doc_id=doc_id,
        title=title,
        filename_words=fname,
        top_headings=headings_joined,
        cover_text=cover,
        covered_years=years,
        card_text=card_text,
    )


@dataclass(frozen=True)
class RoutedDocument:
    doc_id: str
    title: str
    score: float
    bm25_score: float
    name_score: float
    year_score: float
    matched_names: list[str]
    matched_years: list[int]


_QUARTER_QUERY_RE = re.compile(
    r"\b(?:q([1-4])|([1-4])q|(first|second|third|fourth)\s+quarter)\b", re.IGNORECASE
)
_QUARTER_WORD_MAP = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
_FORM_QUERY_RE = re.compile(r"\b(10[\s-]?k|10[\s-]?q|8[\s-]?k|earnings)\b", re.IGNORECASE)


def _extract_query_quarters_and_forms(query: str) -> tuple[set[str], set[str]]:
    quarters: set[str] = set()
    for m in _QUARTER_QUERY_RE.finditer(query):
        qnum = m.group(1) or m.group(2) or _QUARTER_WORD_MAP.get((m.group(3) or "").lower())
        if qnum:
            quarters.add(f"q{qnum}")
    forms: set[str] = set()
    for f in _FORM_QUERY_RE.findall(query):
        forms.add(re.sub(r"[\s-]+", "", f.lower()))
    return quarters, forms


_ENTITY_ALIAS_SKIP = frozenset(
    {
        "inc", "incorporated", "corp", "corporation", "company", "co", "llc", "ltd",
        "limited", "plc", "group", "holdings", "holding", "form", "10k", "10q", "8k",
        "report", "annual", "quarterly", "filing", "filed", "for", "the", "of", "and",
        "united", "states", "sec", "exhibit", "earnings", "release", "subsidiaries",
        "subsidiary", "companies",
    }
)


def _generate_entity_aliases(text: str) -> set[str]:
    """Generates general acronyms and 2+2 portmanteaus from multi-word entity names (e.g. American Express -> amex, Johnson & Johnson -> jnj)."""
    aliases: set[str] = set()
    # Handle "Word1 & Word2" / "Word1 and Word2" initialisms (e.g., Johnson & Johnson -> jnj)
    for m in re.finditer(r"\b([A-Za-z]{3,})\s*(?:&|\band\b)\s*([A-Za-z]{3,})\b", text, re.IGNORECASE):
        w1, w2 = m.group(1).lower(), m.group(2).lower()
        if w1 not in _ENTITY_ALIAS_SKIP and w2 not in _ENTITY_ALIAS_SKIP:
            aliases.add(f"{w1[0]}n{w2[0]}")
            aliases.add(f"{w1[0]}{w2[0]}")
    # Extract contiguous entity word sequences from title / filename
    words = [
        w.lower()
        for w in _WORD_PARTS_RE.findall(text)
        if w.isalpha() and len(w) >= 2 and w.lower() not in _ENTITY_ALIAS_SKIP
    ]
    if len(words) >= 2:
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i + 1]
            aliases.add(w1 + w2)
            if len(w1) >= 4 and len(w2) >= 4:
                aliases.add(w1[:2] + w2[:2])
        if 2 <= len(words) <= 4:
            acr = "".join(w[0] for w in words)
            if len(acr) >= 3:
                aliases.add(acr)
    return aliases


def rank_document_cards(
    query: str,
    cards: Sequence[DocumentCard],
    bm25_scores: dict[str, float],
    name_bonus: float = 2.0,
    year_bonus: float = 1.0,
) -> list[RoutedDocument]:
    """Ranks document cards using BM25 + IDF-weighted rare names + primary/comparative year + form/quarter."""
    if not cards:
        return []

    q_names = extract_query_name_terms(query)
    q_years = set(extract_query_years(query))
    q_quarters, q_forms = _extract_query_quarters_and_forms(query)
    n_docs = len(cards)

    # Precompute document frequency of each query name term across cards
    card_tokens: dict[str, set[str]] = {}
    card_primary_years: dict[str, set[int]] = {}
    card_meta_low: dict[str, str] = {}
    for c in cards:
        toks = set(_WORD_PARTS_RE.findall(c.card_text.lower()))
        # Enrich card vocabulary with general entity acronyms / portmanteaus from title, filename, and cover header
        toks.update(_generate_entity_aliases(c.title))
        toks.update(_generate_entity_aliases(c.filename_words))
        toks.update(_generate_entity_aliases(c.cover_text[:400]))
        card_tokens[c.doc_id] = toks
        # Prefer filename year (e.g. 3M_2022_10K -> 2022) over PDF title filing date (e.g. filed 02/08/2023)
        fn_years = set(extract_years(c.filename_words))
        prim = fn_years if fn_years else (set(extract_years(c.title)) or set(c.covered_years))
        card_primary_years[c.doc_id] = prim
        card_meta_low[c.doc_id] = re.sub(r"[\s\-_]+", "", f"{c.filename_words} {c.title}".lower())

    name_idf: dict[str, float] = {}
    for nm in q_names:
        nm_parts = _WORD_PARTS_RE.findall(nm)
        if not nm_parts:
            continue
        df = sum(1 for c in cards if all(p in card_tokens[c.doc_id] for p in nm_parts))
        # Rare names across corpus get highest routing weight; ubiquitous names approach 0
        if df == 0:
            name_idf[nm] = 0.0
        else:
            name_idf[nm] = math.log((n_docs + 1.0) / (df + 0.5))

    total_idf = sum(name_idf.values())
    max_bm25 = max(bm25_scores.values(), default=0.0)

    ranked: list[RoutedDocument] = []
    for c in cards:
        raw_b = bm25_scores.get(c.doc_id, 0.0)
        norm_b = (raw_b / max_bm25) if max_bm25 > 1e-9 else 0.0

        matched_names: list[str] = []
        matched_idf = 0.0
        for nm in q_names:
            nm_parts = _WORD_PARTS_RE.findall(nm)
            if nm_parts and all(p in card_tokens[c.doc_id] for p in nm_parts):
                matched_names.append(nm)
                matched_idf += name_idf.get(nm, 0.0)

        n_score = (matched_idf / total_idf) if total_idf > 1e-9 else 0.0

        # Distinguish primary filing year (1.0 weight) from comparative prior-year cover mentions (0.35).
        # On multi-year comparative queries (e.g. FY20 vs FY21), the filing for the latest queried year
        # owns the full comparative financial statements and earns full primary year credit (1.0).
        prim_years = card_primary_years[c.doc_id]
        matched_prim = sorted(q_years & prim_years)
        matched_any = sorted(q_years & set(c.covered_years))
        if q_years:
            if matched_prim:
                y_score = 1.0 if max(q_years) in prim_years else (len(matched_prim) / len(q_years))
            elif matched_any:
                y_score = 0.35 * (len(matched_any) / len(q_years))
            else:
                y_score = 0.0
        else:
            y_score = 0.0

        # Quarter and SEC form disambiguation (e.g. FY2022 -> 10K; Q2 2023 -> 2023Q2 10Q)
        meta_compact = card_meta_low[c.doc_id]
        form_bonus = 0.0
        if q_quarters:
            if any(q in meta_compact for q in q_quarters):
                form_bonus += 0.90
            elif "10q" in meta_compact or "earnings" in meta_compact:
                form_bonus += 0.25
        elif q_forms:
            if any(f in meta_compact for f in q_forms):
                form_bonus += 0.70
        elif "10k" in meta_compact:
            # Prefer annual 10-K filings (which carry multi-year comparative financials) over interim 10-Qs
            # whenever the query does not ask for a specific quarter or form type.
            form_bonus += 0.45

        total = norm_b + (name_bonus * n_score) + (year_bonus * y_score) + form_bonus
        if total > 0.0:
            ranked.append(
                RoutedDocument(
                    doc_id=c.doc_id,
                    title=c.title,
                    score=round(total, 6),
                    bm25_score=round(norm_b, 4),
                    name_score=round(n_score, 4),
                    year_score=round(y_score, 4),
                    matched_names=matched_names,
                    matched_years=matched_prim or matched_any,
                )
            )

    ranked.sort(key=lambda r: (-r.score, -r.name_score, r.doc_id))
    return ranked


def select_document_route(
    ranked: Sequence[RoutedDocument],
    route_mode: str = "auto",
    route_docs: int = 3,
    route_sure: float = 0.75,
) -> tuple[list[str], str]:
    """Decides whether to pin retrieval to 1 sure document ('pinned'), boost top-k ('boost'), or none."""
    if not ranked or route_mode == "off" or route_docs <= 0:
        return [], "off"

    top1 = ranked[0]
    if route_mode == "filter":
        return [r.doc_id for r in ranked[:route_docs]], "pinned"

    if route_mode == "auto":
        # Hard-pin to one document when BOTH a rare entity name AND a year match and either:
        # (a) runner-up is clearly behind overall score, OR
        # (b) top1 uniquely owns the primary filing year (year_score >= 0.90) while runner-up lacks
        #     either the same rare company name or that primary year.
        runner_up = ranked[1] if len(ranked) > 1 else None
        runner_up_score = runner_up.score if runner_up is not None else 0.0
        unique_year_owner = (
            top1.year_score >= 0.90
            and (
                runner_up is None
                or runner_up.year_score < 0.50
                or (top1.name_score >= 0.50 and runner_up.name_score < top1.name_score * 0.65)
            )
        )
        if (
            top1.matched_names
            and top1.matched_years
            and top1.name_score >= 0.45
            and (runner_up_score < top1.score * route_sure or unique_year_owner)
        ):
            return [top1.doc_id], "pinned"

    return [r.doc_id for r in ranked[:route_docs]], "boost"
