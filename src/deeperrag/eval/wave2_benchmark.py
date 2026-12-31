"""Reproducible Wave 2 benchmark: domain glossary acronyms, heading priors, and multi-format DOCX/PPTX/HTML/CSV."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any


def _write_docx(path: Path, title: str, heading: str, body: str, rows: list[list[str]]) -> None:
    tr_xml = "".join(
        "<w:tr>"
        + "".join(f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in row)
        + "</w:tr>"
        for row in rows
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        f'<w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:t>{title}</w:t></w:r></w:p>'
        f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{heading}</w:t></w:r></w:p>'
        f"<w:p><w:r><w:t>{body}</w:t></w:r></w:p>"
        f"<w:tbl>{tr_xml}</w:tbl>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def _write_pptx(path: Path, slides: list[tuple[str, str]]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for idx, (stitle, sbody) in enumerate(slides, start=1):
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree>'
                '<p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
                f"<p:txBody><a:p><a:r><a:t>{stitle}</a:t></a:r></a:p></p:txBody></p:sp>"
                '<p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr>'
                f"<p:txBody><a:p><a:r><a:t>{sbody}</a:t></a:r></a:p></p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", xml)


def generate_wave2_benchmark(eval_dir: str | Path) -> dict[str, int]:
    """Generates eval/wave2_corpus/ and eval/wave2_hard.jsonl stressing glossary synonyms and Office/HTML/CSV."""
    root = Path(eval_dir)
    corpus = root / "wave2_corpus"
    gloss_dir = corpus / "glossary_filings"
    office_dir = corpus / "office_formats"
    dist_dir = corpus / "distractors"
    for d in (gloss_dir, office_dir, dist_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Glossary-synonym target docs (target prose uses full terminology, never the short acronym!)
    (gloss_dir / "aurora_2025_cashflow.md").write_text(
        """# Aurora Robotics FY2025 Cash Flow Statement

## Investing Activities

During fiscal year 2025, Aurora Robotics purchases of property plant and equipment totaled $94 million across robotic assembly lines.

## Operating Cash Summary

Aurora Robotics generated free cash flow of $128 million in fiscal year 2025 after deducting facility expansion outlays.
""",
        encoding="utf-8",
    )
    (gloss_dir / "aurora_security_controls.md").write_text(
        """# Aurora Robotics Security Controls Standard

## Identity and Authentication Controls

All production engineers must enroll physical hardware token multi-factor authentication with mandatory key rotation every 180 days.

## Disaster Recovery Objectives

Primary warehouse telemetry databases maintain a recovery time objective of 35 minutes and a recovery point objective of 5 minutes.
""",
        encoding="utf-8",
    )
    (gloss_dir / "aurora_capital_allocation.md").write_text(
        """# Aurora Robotics Shareholder Capital Allocation Policy

## Share Repurchase Program

In fiscal year 2025, the board authorized a common stock repurchase ceiling of $150 million over 24 months.
""",
        encoding="utf-8",
    )

    # 2. Native DOCX, PPTX, HTML, and CSV files
    _write_docx(
        office_dir / "aurora_enterprise_sla.docx",
        title="Aurora Enterprise Support Agreement",
        heading="Section 2: Incident Response Commitments",
        body="Version: v3.1 Effective Date: 2025-05-01. Priority 1 production incidents carry a 15 minute initial response target for Enterprise accounts.",
        rows=[
            ["Severity", "Standard Target", "Enterprise Target"],
            ["Priority 1", "4 hours", "15 minutes"],
            ["Priority 2", "12 hours", "1 hour"],
            ["Priority 3", "24 hours", "4 hours"],
            ["Priority 4", "48 hours", "8 hours"],
        ],
    )
    _write_pptx(
        office_dir / "aurora_q4_board_deck.pptx",
        slides=[
            ("Aurora Q4 Board Architecture Update", "Fleet firmware rollout reached 98.4% active robotics units across 12 logistics hubs."),
            ("Q4 Compute Infrastructure Spend", "Reserved GPU training cluster commitment for Q4 2025 is $6.4 million."),
        ],
    )
    (office_dir / "aurora_api_portal.html").write_text(
        """<html><head><title>Aurora Developer Portal Guide</title><script>console.log("ignore_me_999");</script></head>
        <body><h1>Aurora Developer Portal Guide</h1>
        <h2>Webhook Signature Rules</h2>
        <p>Production webhook payloads are signed with HMAC-SHA256 and expire after 300 seconds to block replay attacks.</p>
        <table><tr><th>Environment</th><th>Max Payload</th><th>Timeout</th></tr>
        <tr><td>Production</td><td>5 MB</td><td>10 seconds</td></tr>
        <tr><td>Sandbox</td><td>2 MB</td><td>15 seconds</td></tr></table></body></html>""",
        encoding="utf-8",
    )
    (office_dir / "aurora_region_pricing.csv").write_text(
        "Region,Storage_Per_TB_USD,Egress_Per_TB_USD,Archive_Per_TB_USD\n"
        "US-East,$21,$80,$4\n"
        "EU-Central,$24,$86,$5\n"
        "AP-Northeast,$27,$94,$6\n"
        "SA-East,$31,$112,$7\n",
        encoding="utf-8",
    )

    # 3. Fifteen realistic distractors
    for idx in range(1, 16):
        (dist_dir / f"aurora_regional_memo_{idx:02d}.md").write_text(
            f"# Aurora Regional Operations Memo {idx:02d}\n\n## Quarterly Facility Note {idx:02d}\n\n"
            f"Regional depot {idx:02d} audited general operating routines, quarterly staff onboarding, "
            f"safety signage, and routine packaging supplies during fiscal year 2025.\n",
            encoding="utf-8",
        )

    questions: list[dict[str, Any]] = [
        {
            "id": "w2_01",
            "family": "glossary_filings",
            "category": "glossary_synonym",
            "question": "What was Aurora Robotics FY2025 capex?",
            "expected_facts": ["$94 million"],
            "required_evidence": [{"doc_contains": "aurora_2025_cashflow", "phrase": "$94 million"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_02",
            "family": "glossary_filings",
            "category": "glossary_synonym",
            "question": "What was Aurora Robotics FY2025 FCF?",
            "expected_facts": ["$128 million"],
            "required_evidence": [{"doc_contains": "aurora_2025_cashflow", "phrase": "$128 million"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_03",
            "family": "glossary_filings",
            "category": "glossary_synonym",
            "question": "How often must Aurora Robotics production engineers rotate MFA keys?",
            "expected_facts": ["180 days"],
            "required_evidence": [{"doc_contains": "aurora_security_controls", "phrase": "180 days"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_04",
            "family": "glossary_filings",
            "category": "glossary_synonym",
            "question": "What are the Aurora Robotics warehouse database RTO and RPO targets?",
            "expected_facts": ["35 minutes", "5 minutes"],
            "required_evidence": [{"doc_contains": "aurora_security_controls", "phrase": "35 minutes"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_05",
            "family": "glossary_filings",
            "category": "glossary_synonym",
            "question": "What buyback ceiling did the Aurora Robotics board authorize in FY2025?",
            "expected_facts": ["$150 million"],
            "required_evidence": [{"doc_contains": "aurora_capital_allocation", "phrase": "$150 million"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_06",
            "family": "office_formats",
            "category": "multi_format_office",
            "question": "What is the Aurora Enterprise Priority 1 incident response target in the support agreement?",
            "expected_facts": ["15 minutes"],
            "required_evidence": [{"doc_contains": "aurora_enterprise_sla", "phrase": "15 minutes"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_07",
            "family": "office_formats",
            "category": "multi_format_office",
            "question": "What is the reserved GPU training cluster commitment for Q4 2025 in the Aurora board deck?",
            "expected_facts": ["$6.4 million"],
            "required_evidence": [{"doc_contains": "aurora_q4_board_deck", "phrase": "$6.4 million"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_08",
            "family": "office_formats",
            "category": "multi_format_office",
            "question": "After how many seconds do Aurora production webhook payloads expire?",
            "expected_facts": ["300 seconds"],
            "required_evidence": [{"doc_contains": "aurora_api_portal", "phrase": "300 seconds"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_09",
            "family": "office_formats",
            "category": "multi_format_office",
            "question": "What is Aurora SA-East egress pricing per TB in the region pricing CSV?",
            "expected_facts": ["$112"],
            "required_evidence": [{"doc_contains": "aurora_region_pricing", "phrase": "$112"}],
            "expect_abstain": False,
        },
        {
            "id": "w2_10",
            "family": "office_formats",
            "category": "unanswerable",
            "question": "What is Aurora Robotics FY2025 dividend payout ratio per share?",
            "expected_facts": [],
            "required_evidence": [],
            "expect_abstain": True,
        },
    ]

    with (root / "wave2_hard.jsonl").open("w", encoding="utf-8") as fh:
        for row in questions:
            fh.write(json.dumps(row) + "\n")

    return {"glossary_docs": 3, "office_docs": 4, "distractors": 15, "wave2_questions": len(questions)}


if __name__ == "__main__":
    print("Generated Wave 2 benchmark:", generate_wave2_benchmark(Path("eval")))
