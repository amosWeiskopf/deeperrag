"""Regression: accounting negatives such as ``$(546)`` must support a cited value of ``-546``."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from deeperrag.grounding import _extract_normalized_numbers, parse_and_validate_answer
from deeperrag.models import EvidenceSpan, QueryRequirements

INCOME_ROW = "Net income (loss) attributable to The AES Corporation | $(546) | $(409) | $46"
ASSETS_ROW = "TOTAL ASSETS | $38,363 | $32,963"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$(546)", "-546"),
        ("(505)", "-505"),
        ("| (1,577) |", "-1577"),
        ("$(546) | $(409)", "-409"),
        ("$(1,577) million", "-1577"),
    ],
)
def test_bracketed_numbers_read_as_negative(text: str, expected: str) -> None:
    assert Decimal(expected) in _extract_normalized_numbers(text)


def test_plain_positive_is_not_read_as_negative() -> None:
    assert Decimal("-546") not in _extract_normalized_numbers("Net income | $546 | $409")


def _span(span_id: str, text: str) -> EvidenceSpan:
    return EvidenceSpan(
        span_id=span_id,
        node_id=span_id,
        doc_id="doc",
        doc_title="AES 10-K FY22",
        source_path="aes.pdf",
        revision=1,
        heading_path="Financials",
        locator="p. 130",
        original_text=text,
        token_count=20,
        is_table=True,
        table_meta={"units": "in millions"},
    )


def test_return_on_assets_with_bracketed_loss_is_answered() -> None:
    def operand(value: str, span_id: str, quote: str) -> dict[str, str]:
        return {"name": quote, "value": value, "unit": "USD millions", "span_id": span_id, "quote": quote}

    reply = {
        "status": "answered",
        "claims": [
            {
                "text": "FY2022 ROA is approximately -1.53%.",
                "evidence": [
                    {"span_id": "s_income", "quote": INCOME_ROW},
                    {"span_id": "s_assets", "quote": ASSETS_ROW},
                ],
            }
        ],
        "calculations": [
            {
                "label": "avg_assets",
                "op": "avg",
                "inputs": [operand("38363", "s_assets", ASSETS_ROW), operand("32963", "s_assets", ASSETS_ROW)],
                "unit": "USD millions",
            },
            {
                "label": "roa",
                "op": "ratio",
                "inputs": [operand("-546", "s_income", INCOME_ROW), operand("35663", "calc", "avg_assets")],
                "unit": "percent",
            },
        ],
    }
    status, answer, _, _, calcs, _, warnings = parse_and_validate_answer(
        json.dumps(reply),
        [_span("s_income", INCOME_ROW), _span("s_assets", ASSETS_ROW)],
        [],
        QueryRequirements(question="What is AES's FY2022 ROA?", query_type="calculation"),
    )
    assert status == "answered"
    assert "-1.53%" in answer
    assert any(c.verified and c.result == "-0.0153" for c in calcs)
    assert not warnings
