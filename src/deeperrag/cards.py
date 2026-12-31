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
    """.split()
)


def filename_words(path: str | Path) -> str:
    """Converts 'AMCOR_2023Q4_10K.pdf' into 'AMCOR 2023 Q 4 10 K'."""
    stem = Path(path).stem
    return " ".join(w for w in _SPLIT_NAME_RE.split(stem) if w)


def extract_years(text: str) -> list[int]:
    years = {int(y) for y in _YEAR_RE.findall(text)}
    return sorted(years)


def extract_query_years(query: str) -> list[int]:
    found = {int(y) for y in _YEAR_QUERY_RE.findall(query)}
    for short in _SHORT_QY_RE.findall(query):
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
        if len(clean) < 2:
            continue
        low = clean.lower()
        if low in _NOT_NAMES:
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


def rank_document_cards(
    query: str,
    cards: Sequence[DocumentCard],
    bm25_scores: dict[str, float],
    name_bonus: float = 2.0,
    year_bonus: float = 1.0,
) -> list[RoutedDocument]:
    """Ranks document cards using normalized BM25 + IDF-weighted rare capitalized names + year match."""
    if not cards:
        return []

    q_names = extract_query_name_terms(query)
    q_years = set(extract_query_years(query))
    n_docs = len(cards)

    # Precompute document frequency of each query name term across cards
    card_tokens: dict[str, set[str]] = {}
    for c in cards:
        card_tokens[c.doc_id] = set(_WORD_PARTS_RE.findall(c.card_text.lower()))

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
        matched_years = sorted(q_years & set(c.covered_years))
        y_score = (len(matched_years) / len(q_years)) if q_years else 0.0

        total = norm_b + (name_bonus * n_score) + (year_bonus * y_score)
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
                    matched_years=matched_years,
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
        # Hard-pin to one document only when BOTH a rare entity name AND a year match
        # and the runner-up is clearly behind; otherwise soft-boost so multi-doc queries stay open.
        runner_up_score = ranked[1].score if len(ranked) > 1 else 0.0
        if (
            top1.matched_names
            and top1.matched_years
            and top1.name_score >= 0.50
            and runner_up_score < top1.score * route_sure
        ):
            return [top1.doc_id], "pinned"

    return [r.doc_id for r in ranked[:route_docs]], "boost"
