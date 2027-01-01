"""Unit tests for principled statement scoring, entity-alias routing, period operands, outline scoring, and grounding."""

from __future__ import annotations

from deeperrag.cards import build_document_card, rank_document_cards, select_document_route
from deeperrag.grounding import _verify_claim_anti_laundering
from deeperrag.models import EvidenceSpan
from deeperrag.query_enhance import (
    infer_outline_topics,
    infer_statement_targets,
    score_outline_node,
    score_statement_group,
)
from deeperrag.routing import analyze_query


def _make_table_span(
    span_id: str,
    table_id: str,
    heading_path: str,
    text: str,
    page: int = 50,
    order_index: int = 0,
) -> EvidenceSpan:
    return EvidenceSpan(
        span_id=span_id,
        node_id=f"n_{span_id}",
        doc_id="doc_1",
        doc_title="Acme Corp 10-K",
        source_path="ACME_2022_10K.pdf",
        revision=1,
        locator=f"p. {page}",
        start_page=page,
        end_page=page,
        heading_path=heading_path,
        original_text=text,
        token_count=120,
        order_index=order_index,
        is_table=True,
        table_id=table_id,
        table_meta={"row_group_count": 2, "headers": ["Line Item", "2022", "2021"]},
    )


def test_statement_group_scores_multi_block_and_penalizes_parent_company():
    # Multi-block Cash Flow table where Block 1 carries D&A and Block 2 carries Investing/CapEx
    cf_b1 = _make_table_span(
        "s1",
        "tbl_cf",
        "Acme 10-K > Consolidated Statements of Cash Flows",
        "Depreciation and amortization | 2,763 | 2,710\nNet income | 8,978 | 7,679",
        page=82,
        order_index=10,
    )
    cf_b2 = _make_table_span(
        "s2",
        "tbl_cf",
        "Acme 10-K > Consolidated Statements of Cash Flows",
        "Net cash provided by operating activities | 10,811 | 11,616\nCapital spending | (5,207) | (4,625)",
        page=82,
        order_index=11,
    )
    assert score_statement_group([cf_b1, cf_b2], "cash_flow") >= 6.0

    # Consolidated Statements of Income must beat Parent Company Only Schedule I
    consol_inc = _make_table_span(
        "s3",
        "tbl_inc",
        "Acme 10-K > Consolidated Statements of Income",
        "CONSOLIDATED STATEMENTS OF INCOME | Net revenue | 52,862 | Cost of sales | 20,100 | Operating income | 9,800 | Net income | 7,514",
        page=96,
        order_index=20,
    )
    parent_inc = _make_table_span(
        "s4",
        "tbl_parent",
        "Acme 10-K > NOTE 25 > PARENT COMPANY",
        "PARENT COMPANY CONDENSED FINANCIAL STATEMENTS | Net revenue | 52,862 | Cost of sales | 20,100 | Operating income | 9,800 | Net income | 7,514",
        page=156,
        order_index=90,
    )
    assert score_statement_group([consol_inc], "income_statement") > score_statement_group(
        [parent_inc], "income_statement"
    )

    # Multi-statement ratio cues must pull all required primary statements
    assert set(infer_statement_targets("Is Acme a capital-intensive business?")) >= {
        "balance_sheet",
        "cash_flow",
        "income_statement",
    }
    assert set(infer_statement_targets("What is FY2022 ROA for Acme?")) >= {
        "balance_sheet",
        "income_statement",
    }


def test_card_routing_entity_aliases_and_comparative_max_year():
    c_amex = build_document_card(
        doc_id="doc_amex",
        title="American Express Company Form 10-K",
        source_path="/data/AMERICANEXPRESS_2022_10K.pdf",
        cover_text="American Express Company Annual Report for the fiscal year ended December 31, 2022.",
        top_headings=["Consolidated Statements of Income"],
    )
    c_jnj = build_document_card(
        doc_id="doc_jnj",
        title="Form 10-K for Johnson & Johnson",
        source_path="/data/JOHNSON_JOHNSON_2022_10K.pdf",
        cover_text="Johnson & Johnson Annual Report for the fiscal year ended January 1, 2023.",
        top_headings=["Consolidated Statements of Earnings"],
    )
    c_pf21 = build_document_card(
        doc_id="doc_pf21",
        title="Pfizer Inc. Form 10-K",
        source_path="/data/PFIZER_2021_10K.pdf",
        cover_text="Pfizer Inc. Annual Report for the fiscal year ended December 31, 2021.",
        top_headings=["Consolidated Balance Sheets"],
    )
    c_pf23 = build_document_card(
        doc_id="doc_pf23",
        title="Pfizer Inc. Form 10-Q",
        source_path="/data/PFIZER_2023Q2_10Q.pdf",
        cover_text="Pfizer Inc. Quarterly Report for the period ended July 2, 2023.",
        top_headings=["Condensed Consolidated Balance Sheets"],
    )
    cards = [c_amex, c_jnj, c_pf21, c_pf23]

    # AMEX acronym routes cleanly to American Express 2022 10-K
    r_amex = rank_document_cards(
        "Does AMEX have an improving operating margin profile as of 2022?",
        cards,
        bm25_scores={},
    )
    assert r_amex and r_amex[0].doc_id == "doc_amex"
    routed_amex, dec_amex = select_document_route(r_amex)
    assert dec_amex == "pinned" and routed_amex == ["doc_amex"]

    # JnJ initialism routes cleanly to Johnson & Johnson 2022 10-K
    r_jnj = rank_document_cards(
        "What drove gross margin change as of FY2022 for JnJ?",
        cards,
        bm25_scores={},
    )
    assert r_jnj and r_jnj[0].doc_id == "doc_jnj"

    # Multi-year comparative query FY20 vs FY21 pins cleanly to Pfizer 2021 10-K (not 2023Q2 10-Q)
    r_pf = rank_document_cards(
        "Did Pfizer grow its PPNE between FY20 and FY21?",
        cards,
        bm25_scores={"doc_pf21": 5.0, "doc_pf23": 4.5},
    )
    assert r_pf and r_pf[0].doc_id == "doc_pf21"
    routed_pf, dec_pf = select_document_route(r_pf)
    assert dec_pf == "pinned" and routed_pf == ["doc_pf21"]


def test_compare_query_skips_pure_period_operands():
    req = analyze_query(
        "Has Verizon increased its debt on balance sheet between 2022 and the 2021 fiscal period?"
    )
    assert "2022" in req.periods and "2021" in req.periods
    assert req.operands == []

    req2 = analyze_query(
        "Was there any change in the number of Best Buy stores between Q2 of FY2024 and FY2023?"
    )
    assert req2.operands == []


def test_outline_topic_inference_and_scoring():
    q = "Has Acme reported any materially important ongoing legal battles from FY2022?"
    topics = infer_outline_topics(q)
    assert "legal" in topics
    legal_sc = score_outline_node(
        "Item 3. Legal Proceedings",
        "Acme 10-K > Part I > Item 3. Legal Proceedings",
        "Discussion of ongoing litigation and contingencies.",
        q,
        topics,
    )
    generic_sc = score_outline_node(
        "Item 5. Market for Common Equity",
        "Acme 10-K > Part II > Item 5. Market for Common Equity",
        "Dividend policy and share price range.",
        q,
        topics,
    )
    assert legal_sc >= 4.0 and legal_sc > generic_sc


def test_grounding_allows_analytical_negation_phrases():
    sp = _make_table_span(
        "s_inc",
        "tbl_inc",
        "Bank 10-K > Consolidated Statements of Income",
        "Units: (in millions) | Total revenues net of interest expense | 52,862 | Total expenses | 41,200 | Net income | 7,514",
        page=96,
    )
    req = analyze_query(
        "What drove gross margin change for Bank? If gross margin is not a useful metric, explain why."
    )
    claim = (
        "Gross margin is not a useful metric for a financial institution because its "
        "Consolidated Statements of Income report total revenues net of interest expense ($52,862 million) "
        "rather than cost of goods sold."
    )
    ok, reason = _verify_claim_anti_laundering(
        claim_text=claim,
        verified_quotes=["Total revenues net of interest expense | 52,862"],
        verified_calcs=[],
        requirements=req,
        cited_spans=[sp],
    )
    assert ok, f"Expected valid analytical negation claim, got rejection: {reason}"


def test_ctm_scaled_font_size_never_merges_distinct_table_rows():
    from deeperrag.ingest.pdf_backend import RawWord
    from deeperrag.ingest.pdf_parser import _words_to_styled_lines

    # Simulate a CTM-scaled PDF where raw Tf font_size is 416 pt while rendered glyph height is 6.3 pt
    words = [
        RawWord(text="Consolidated", x0=18.0, y0=33.0, x1=70.0, y1=39.3, font_size=416.0, bold=True),
        RawWord(text="Balance", x0=74.0, y0=33.0, x1=106.0, y1=39.3, font_size=416.0, bold=True),
        RawWord(text="Assets", x0=18.0, y0=106.0, x1=48.0, y1=112.3, font_size=352.0, bold=True),
        RawWord(text="Cash", x0=18.0, y0=117.0, x1=42.0, y1=123.3, font_size=352.0, bold=False),
        RawWord(text="$1,944", x0=480.0, y0=117.0, x1=510.0, y1=123.3, font_size=352.0, bold=False),
    ]
    lines = _words_to_styled_lines(words, [], page_height=792.0)
    assert len(lines) == 3
    assert lines[0]["text"] == "Consolidated Balance"
    assert lines[1]["text"] == "Assets"
    assert lines[2]["text"] == "Cash $1,944"


def test_grounding_parses_accounting_parens_multipliers_and_pairwise_arithmetic():
    from decimal import Decimal
    from deeperrag.grounding import _extract_normalized_numbers, _parse_answer_json_resilient

    # $(546) must parse both positive and negative accounting values; 0.85x must not truncate to 0
    nums_loss = _extract_normalized_numbers("| NET INCOME (LOSS) | $(546) | $(409) | $46 |")
    assert Decimal("-546") in nums_loss and Decimal("-409") in nums_loss
    nums_mult = _extract_normalized_numbers("Quick ratio is about 0.85x versus 1.0x.")
    assert Decimal("0.85") in nums_mult and Decimal("0") not in nums_mult

    # 1-step arithmetic over cited span numbers passes; hallucinated numbers still fail
    sp = _make_table_span(
        "s_cash",
        "tbl_bs",
        "Retailer 10-Q > Consolidated Balance Sheets",
        "Units: (in millions) | Cash and cash equivalents (2023 vs 2022) | $1,093 | $1,874",
        page=4,
    ).model_copy(update={"table_meta": {"row_group_count": 1, "headers": ["Line Item", "2023", "2022"]}})
    req = analyze_query("Was there any drop in Cash & Cash equivalents between 2022 and 2023?")
    ok_sub, _ = _verify_claim_anti_laundering(
        "Yes, cash fell from $1,874 million to $1,093 million, a decrease of $781 million.",
        ["Cash and cash equivalents | $1,093 | $1,874"],
        [],
        req,
        [sp],
    )
    assert ok_sub
    ok_fake, _ = _verify_claim_anti_laundering(
        "Cash fell by $999 million.",
        ["Cash and cash equivalents | $1,093 | $1,874"],
        [],
        req,
        [sp],
    )
    assert not ok_fake

    # Question percentage threshold applied to a cited figure passes (20% of $66,608 = $13,322); fake still fails
    sp_rev = _make_table_span(
        "s_rev",
        "tbl_seg",
        "Aero 10-K > Segment Revenue",
        "Units: (in millions) | Total revenues (2022) | $66,608",
        page=62,
    )
    req_pct = analyze_query("Do any segments exceed 20% of FY2022 total revenue?")
    ok_thresh, _ = _verify_claim_anti_laundering(
        "The 20% threshold of $66,608 million is $13,322 million.",
        ["Total revenues (2022) | $66,608"],
        [],
        req_pct,
        [sp_rev],
    )
    assert ok_thresh
    ok_bad_thresh, _ = _verify_claim_anti_laundering(
        "The 20% threshold is $19,999 million.",
        ["Total revenues (2022) | $66,608"],
        [],
        req_pct,
        [sp_rev],
    )
    assert not ok_bad_thresh
    ok_bad_pct, _ = _verify_claim_anti_laundering(
        "Total revenues grew 99.9% in 2022.",
        ["Total revenues (2022) | $66,608"],
        [],
        req_pct,
        [sp_rev],
    )
    assert not ok_bad_pct

    # Resilient JSON repair closes a missing ']' before ,"calculations":[
    broken = '{"status":"answered","claims":[{"text":"Yes.","evidence":[]},"calculations":[],"missing_evidence":[]}'
    parsed = _parse_answer_json_resilient(broken)
    assert parsed is not None and parsed["status"] == "answered" and len(parsed["claims"]) == 1


def test_possessive_entity_names_route_cleanly():
    from deeperrag.cards import extract_query_name_terms

    assert "aes" in extract_query_name_terms("What is AES's FY2022 return on assets?")
    assert "3m" in extract_query_name_terms("Which segment dragged down 3M's overall growth?")
    assert "boeing" in extract_query_name_terms("Is Boeing's business subject to cyclicality?")
    assert "jnj" in extract_query_name_terms("Are JnJ's FY2022 financials high growth?")
