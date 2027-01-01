"""Reproducible Wave 1 hard benchmark: borderless SEC PDFs, multi-company routing, and cross-doc clue chains."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from deeperrag.eval.pdf_writer import SimplePdfDoc, SimplePdfPage, SimpleRect


def _add_margins(page: SimplePdfPage, header: str, page_num: int) -> None:
    page.insert_text((54, 28), header, fontsize=8.5, fontname="helv", color=(0.45, 0.45, 0.45))
    page.insert_text(
        (54, page.rect.height - 24),
        f"Page {page_num}",
        fontsize=8.5,
        fontname="helv",
        color=(0.45, 0.45, 0.45),
    )


def _build_borderless_filing_pdf(
    out_path: Path,
    company: str,
    filing_year: int,
    prior_year: int,
    rows: list[list[str]],
    commentary_note: str,
) -> None:
    """Builds a 4-page borderless SEC-style annual filing PDF with zero table ruling lines."""
    doc = SimplePdfDoc()
    header = f"{company} Form 10-K Annual Report {filing_year}"
    toc: list[list[Any]] = []

    # Page 1: Cover
    p1 = doc.new_page()
    _add_margins(p1, header, 1)
    p1.insert_text((54, 86), f"{company} Annual Report FY{filing_year}", fontsize=19, fontname="hebo")
    p1.insert_text(
        (54, 118),
        f"Form 10-K | Fiscal Year Ended December 31, {filing_year}",
        fontsize=10.5,
        fontname="helv",
    )
    p1.insert_text(
        (54, 154),
        f"Consolidated financial statements and management discussion for {company} covering fiscal year {filing_year}.",
        fontsize=10.0,
        fontname="helv",
    )
    toc.append([1, f"{company} Annual Report FY{filing_year}", 1])

    # Page 2: Identical-template management commentary (deliberate dense-embedding look-alike!)
    p2 = doc.new_page()
    _add_margins(p2, header, 2)
    p2.insert_text((54, 70), "Item 7: Management Discussion and Analysis", fontsize=14, fontname="hebo")
    toc.append([1, "Item 7: Management Discussion and Analysis", 2])
    body_lines = [
        f"During fiscal year {filing_year}, {company} continued disciplined investment across cloud infrastructure, "
        f"hardware engineering, research and development, and enterprise customer support.",
        commentary_note,
        "Management evaluates quarterly performance using Cloud Revenue, Hardware Revenue, R&D Expense, "
        "Operating Margin, Capital Expenditures, and Free Cash Flow as core operating indicators.",
    ]
    y = 104.0
    for para in body_lines:
        rect = SimpleRect(54, y, p2.rect.width - 54, p2.rect.height - 60)
        p2.insert_textbox(rect, para, fontsize=10.0, fontname="helv")
        y += 66.0

    # Page 3: Purely whitespace-aligned borderless financial table (ZERO draw_rect / draw_line!)
    p3 = doc.new_page()
    _add_margins(p3, header, 3)
    p3.insert_text((54, 70), "Item 8: Consolidated Financial Highlights", fontsize=14, fontname="hebo")
    toc.append([1, "Item 8: Consolidated Financial Highlights", 3])
    p3.insert_text(
        (54, 102),
        f"Table 1: {company} Consolidated Financial Summary ($ in millions)",
        fontsize=10.5,
        fontname="hebo",
    )
    y = 130.0
    p3.insert_text((54, y), "Line Item", fontsize=9.5, fontname="hebo")
    p3.insert_text((310, y), f"FY{prior_year}", fontsize=9.5, fontname="hebo")
    p3.insert_text((420, y), f"FY{filing_year}", fontsize=9.5, fontname="hebo")
    y += 18.0
    for r in rows:
        p3.insert_text((54, y), r[0], fontsize=9.5, fontname="helv")
        p3.insert_text((310, y), r[1], fontsize=9.5, fontname="helv")
        p3.insert_text((420, y), r[2], fontsize=9.5, fontname="helv")
        y += 17.0
    p3.insert_text(
        (54, y + 14),
        "Note 1: Dollar figures are reported in USD millions; Operating Margin is reported as a percentage.",
        fontsize=9.0,
        fontname="helv",
    )

    # Page 4: Standard controls boilerplate
    p4 = doc.new_page()
    _add_margins(p4, header, 4)
    p4.insert_text((54, 70), "Item 9A: Controls and Procedures", fontsize=14, fontname="hebo")
    toc.append([1, "Item 9A: Controls and Procedures", 4])
    rect = SimpleRect(54, 104, p4.rect.width - 54, p4.rect.height - 60)
    p4.insert_textbox(
        rect,
        f"Internal controls over financial reporting for {company} were evaluated as of December 31, {filing_year} "
        "and found effective under applicable governance frameworks without material weakness.",
        fontsize=10.0,
        fontname="helv",
    )

    doc.set_toc(toc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    doc.close()


def generate_wave1_benchmark(eval_dir: str | Path) -> dict[str, int]:
    """Generates eval/wave1_corpus/ and eval/wave1_hard.jsonl for Wave 1 stress benchmarking."""
    root = Path(eval_dir)
    corpus = root / "wave1_corpus"
    sec_dir = corpus / "sec_borderless_filings"
    ops_dir = corpus / "ops_clue_chains"
    dist_dir = corpus / "ops_distractors"
    for d in (sec_dir, ops_dir, dist_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Six look-alike borderless SEC 10-K PDFs (3 companies x 2 years, identical line items!)
    filings = [
        (
            "Kestrel_2024_10K.pdf",
            "Kestrel Systems",
            2024,
            2023,
            [
                ["Cloud Revenue", "$160", "$200"],
                ["Hardware Revenue", "$110", "$120"],
                ["R&D Expense", "$32", "$40"],
                ["Operating Margin", "12%", "14%"],
                ["Capital Expenditures", "$22", "$28"],
                ["Free Cash Flow", "$31", "$40"],
            ],
            "Kestrel Systems completed regional datacenter expansion across 3 European availability zones in 2024.",
        ),
        (
            "Kestrel_2025_10K.pdf",
            "Kestrel Systems",
            2025,
            2024,
            [
                ["Cloud Revenue", "$200", "$250"],
                ["Hardware Revenue", "$120", "$135"],
                ["R&D Expense", "$40", "$52"],
                ["Operating Margin", "14%", "18%"],
                ["Capital Expenditures", "$28", "$34"],
                ["Free Cash Flow", "$40", "$62"],
            ],
            "Kestrel Systems achieved record enterprise renewals and expanded automated edge deployments in 2025.",
        ),
        (
            "Vanguardia_2024_10K.pdf",
            "Vanguardia Corp",
            2024,
            2023,
            [
                ["Cloud Revenue", "$280", "$320"],
                ["Hardware Revenue", "$190", "$210"],
                ["R&D Expense", "$55", "$64"],
                ["Operating Margin", "11%", "13%"],
                ["Capital Expenditures", "$41", "$49"],
                ["Free Cash Flow", "$58", "$71"],
            ],
            "Vanguardia Corp streamlined supply-chain logistics across 6 North American assembly hubs in 2024.",
        ),
        (
            "Vanguardia_2025_10K.pdf",
            "Vanguardia Corp",
            2025,
            2024,
            [
                ["Cloud Revenue", "$320", "$400"],
                ["Hardware Revenue", "$210", "$225"],
                ["R&D Expense", "$64", "$80"],
                ["Operating Margin", "13%", "19%"],
                ["Capital Expenditures", "$49", "$55"],
                ["Free Cash Flow", "$71", "$96"],
            ],
            "Vanguardia Corp launched next-generation telemetry appliances across enterprise fleet clients in 2025.",
        ),
        (
            "Solstice_2024_10K.pdf",
            "Solstice Energy",
            2024,
            2023,
            [
                ["Cloud Revenue", "$90", "$108"],
                ["Hardware Revenue", "$240", "$265"],
                ["R&D Expense", "$25", "$30"],
                ["Operating Margin", "15%", "17%"],
                ["Capital Expenditures", "$60", "$68"],
                ["Free Cash Flow", "$44", "$53"],
            ],
            "Solstice Energy commissioned 2 grid-scale battery storage facilities in Texas during 2024.",
        ),
        (
            "Solstice_2025_10K.pdf",
            "Solstice Energy",
            2025,
            2024,
            [
                ["Cloud Revenue", "$108", "$135"],
                ["Hardware Revenue", "$265", "$290"],
                ["R&D Expense", "$30", "$42"],
                ["Operating Margin", "17%", "22%"],
                ["Capital Expenditures", "$68", "$74"],
                ["Free Cash Flow", "$53", "$79"],
            ],
            "Solstice Energy expanded municipal microgrid software subscriptions across 19 utilities in 2025.",
        ),
    ]
    for fname, comp, yr, pyr, rows, note in filings:
        _build_borderless_filing_pdf(sec_dir / fname, comp, yr, pyr, rows, note)

    # 2. Cross-document 2-hop and 3-hop operational clue chains (ZERO explicit "see Section" syntax!)
    (ops_dir / "ops_incident_log_q3.md").write_text(
        """# Q3 Production Incident Log

## August Outage Ledger

On 2025-08-14, service Delta Relay experienced a 42 minute outage tracked under incident ticket INC-7741.

On 2025-08-29, service Harbor Queue experienced a 9 minute latency spike tracked under ticket INC-7780.
""",
        encoding="utf-8",
    )
    (ops_dir / "postmortem_archive_aug.md").write_text(
        """# Engineering Postmortem Archive August 2025

## Ticket INC-7741 Root Cause Analysis

Incident INC-7741 root cause was a firmware memory leak in hardware component Valve Controller v4.

## Ticket INC-7780 Root Cause Analysis

Incident INC-7780 root cause was a misconfigured connection pool limit in Redis Proxy Pool 2.
""",
        encoding="utf-8",
    )
    (ops_dir / "hardware_vendor_registry.md").write_text(
        """# Approved Hardware Component Supply Registry

## Precision Control Units

Component Valve Controller v4 is manufactured by vendor Helion Precision Systems under warranty code WTY-88.

Component Thermal Sensor Array 9 is manufactured by vendor Borealis Instruments under warranty code WTY-41.
""",
        encoding="utf-8",
    )
    (ops_dir / "enterprise_roster_emea.md").write_text(
        """# EMEA Enterprise Account Architecture Roster

## Dedicated Production Clusters

Enterprise account Egret Logistics runs exclusively on production cluster Estuary Sync under contract CTR-901.

Enterprise account Marigold Freight runs exclusively on production cluster Beacon Mesh under contract CTR-914.
""",
        encoding="utf-8",
    )
    (ops_dir / "change_advisory_oct.md").write_text(
        """# October 2025 Change Advisory Board Log

## Emergency Infrastructure Changes

Production cluster Estuary Sync underwent emergency kernel migration CHG-4410 on 2025-10-03.

Production cluster Beacon Mesh underwent routine certificate rotation CHG-4425 on 2025-10-11.
""",
        encoding="utf-8",
    )
    (ops_dir / "rollback_metrics_2025.md").write_text(
        """# Annual Deployment Rollback Metrics

## Automated Rollback Durations

Emergency migration CHG-4410 triggered an automated rollback completing in 11 minutes with zero data loss.

Routine rotation CHG-4425 completed forward deployment with no rollback required.
""",
        encoding="utf-8",
    )
    (ops_dir / "compliance_findings_q4.md").write_text(
        """# Q4 External Security Audit Findings

## Open Findings Register

External audit finding AUD-319 flagged stale mutual TLS certificates on service Beacon Gateway.

External audit finding AUD-324 flagged verbose debug headers on staging service Sandbox Echo.
""",
        encoding="utf-8",
    )
    (ops_dir / "remediation_tracker_2025.md").write_text(
        """# Security Remediation Assignment Tracker

## Active Owners and Deadlines

Audit finding AUD-319 is assigned to remediation owner Priya Nair with a mandatory patch deadline of 14 days.

Audit finding AUD-324 is assigned to remediation owner Tomas Lind with a mandatory patch deadline of 30 days.
""",
        encoding="utf-8",
    )
    (ops_dir / "owner_escalation_directory.md").write_text(
        """# Engineering Leadership Escalation Directory

## Remediation Escalation Contacts

Remediation owner Priya Nair reports to escalation director Marcus Vance in Platform Security.

Remediation owner Tomas Lind reports to escalation director Hannah Cho in Developer Productivity.
""",
        encoding="utf-8",
    )

    # 3. Eighteen realistic competing operational records (so flat top-8 cannot guess Hop 2 or Hop 3 by keyword overlap!)
    distractor_components = [
        ("Pump Controller v2", "Alpen Dynamics"),
        ("Optical Transceiver v5", "Kuroda Photonics"),
        ("Relay Board v3", "Nordic Circuits"),
        ("Pressure Actuator v7", "Vesper Mechanics"),
        ("Clock Module v6", "Lumen Timing Corp"),
        ("Power Inverter v4", "Solara Drives"),
        ("Flow Sensor v8", "Cascadia Instruments"),
        ("Thermal Switch v2", "Orchid Controls"),
        ("Signal Bridge v5", "Boreal Microelectronics"),
        ("Bus Isolator v3", "Cinder Systems"),
        ("Surge Limiter v9", "Tidal Hardware"),
        ("Line Driver v4", "Aether Devices"),
        ("Servo Module v2", "Kestrel Motion"),
        ("Filter Array v6", "Harbor Silicon"),
        ("Latch Matrix v3", "Granite Robotics"),
        ("Load Balancer v7", "Vertex Appliances"),
        ("Cache Module v5", "Quarry Semicon"),
        ("Gate Driver v8", "Pinnacle Electro"),
    ]
    for idx, (comp_name, vendor_name) in enumerate(distractor_components, start=1):
        t_id = f"INC-{7100 + idx}"
        chg_id = f"CHG-{4100 + idx}"
        aud_id = f"AUD-{200 + idx}"
        mins = 14 + idx
        days = 20 + (idx % 10)
        (dist_dir / f"ops_history_{idx:02d}.md").write_text(
            f"# Regional Operations Archive {idx:02d}\n\n"
            f"## Postmortem {t_id} Root Cause Analysis\n\n"
            f"Incident {t_id} root cause was a transient buffer overflow in hardware component {comp_name}.\n\n"
            f"## Hardware Vendor Entry {idx:02d}\n\n"
            f"Component {comp_name} is manufactured by vendor {vendor_name} under standard warranty schedule.\n\n"
            f"## Migration Rollback {chg_id}\n\n"
            f"Emergency migration {chg_id} triggered an automated rollback completing in {mins} minutes.\n\n"
            f"## Security Audit Finding {aud_id}\n\n"
            f"Audit finding {aud_id} on regional TLS certificates is assigned to remediation owner Engineer {idx:02d} "
            f"with a mandatory patch deadline of {days} days reporting to escalation director Lead {idx:02d}.\n",
            encoding="utf-8",
        )

    # 4. Fourteen Wave 1 hard evaluation items
    questions: list[dict[str, Any]] = [
        # --- Borderless SEC Tables + Multi-Company/Year Routing (6) ---
        {
            "id": "w1_01",
            "family": "sec_borderless",
            "category": "multi_doc_routing",
            "question": "What was Kestrel Systems Free Cash Flow in FY2025?",
            "expected_facts": ["$62"],
            "required_evidence": [{"doc_contains": "Kestrel_2025_10K", "phrase": "Free Cash Flow"}],
            "expect_abstain": False,
        },
        {
            "id": "w1_02",
            "family": "sec_borderless",
            "category": "multi_doc_routing",
            "question": "What were Vanguardia Corp Capital Expenditures in FY2024?",
            "expected_facts": ["$49"],
            "required_evidence": [{"doc_contains": "Vanguardia_2024_10K", "phrase": "Capital Expenditures"}],
            "expect_abstain": False,
        },
        {
            "id": "w1_03",
            "family": "sec_borderless",
            "category": "multi_doc_routing",
            "question": "What was Solstice Energy Operating Margin in FY2025?",
            "expected_facts": ["22%"],
            "required_evidence": [{"doc_contains": "Solstice_2025_10K", "phrase": "Operating Margin"}],
            "expect_abstain": False,
        },
        {
            "id": "w1_04",
            "family": "sec_borderless",
            "category": "borderless_table",
            "question": "What was the percentage increase in Kestrel Systems Cloud Revenue from 2024 to 2025?",
            "expected_facts": ["25"],
            "required_evidence": [{"doc_contains": "Kestrel_2025_10K", "phrase": "Cloud Revenue"}],
            "expect_abstain": False,
        },
        {
            "id": "w1_05",
            "family": "sec_borderless",
            "category": "borderless_table",
            "question": "How many percentage points did Vanguardia Corp Operating Margin increase from 2024 to 2025?",
            "expected_facts": ["6"],
            "required_evidence": [{"doc_contains": "Vanguardia_2025_10K", "phrase": "Operating Margin"}],
            "expect_abstain": False,
        },
        {
            "id": "w1_06",
            "family": "sec_borderless",
            "category": "borderless_table",
            "question": "What was the dollar difference in Solstice Energy R&D Expense from 2024 to 2025?",
            "expected_facts": ["12"],
            "required_evidence": [{"doc_contains": "Solstice_2025_10K", "phrase": "R&D Expense"}],
            "expect_abstain": False,
        },
        # --- Cross-Document 2-Hop and 3-Hop Clue Chaining (6) ---
        {
            "id": "w1_07",
            "family": "ops_clue_chains",
            "category": "clue_chain_multihop",
            "question": "What root-cause component caused the Delta Relay outage?",
            "expected_facts": ["Valve Controller v4"],
            "required_evidence": [
                {"doc_contains": "ops_incident_log_q3", "phrase": "INC-7741"},
                {"doc_contains": "postmortem_archive_aug", "phrase": "Valve Controller v4"},
            ],
            "expect_abstain": False,
        },
        {
            "id": "w1_08",
            "family": "ops_clue_chains",
            "category": "clue_chain_multihop",
            "question": "Which vendor manufactures the root-cause component behind the Delta Relay outage?",
            "expected_facts": ["Helion Precision Systems"],
            "required_evidence": [
                {"doc_contains": "ops_incident_log_q3", "phrase": "INC-7741"},
                {"doc_contains": "postmortem_archive_aug", "phrase": "Valve Controller v4"},
                {"doc_contains": "hardware_vendor_registry", "phrase": "Helion Precision Systems"},
            ],
            "expect_abstain": False,
        },
        {
            "id": "w1_09",
            "family": "ops_clue_chains",
            "category": "clue_chain_multihop",
            "question": "How long did the automated rollback take for the emergency migration on Estuary Sync?",
            "expected_facts": ["11 minutes"],
            "required_evidence": [
                {"doc_contains": "change_advisory_oct", "phrase": "CHG-4410"},
                {"doc_contains": "rollback_metrics_2025", "phrase": "11 minutes"},
            ],
            "expect_abstain": False,
        },
        {
            "id": "w1_10",
            "family": "ops_clue_chains",
            "category": "clue_chain_multihop",
            "question": "How long did the automated rollback take for the emergency migration affecting Egret Logistics?",
            "expected_facts": ["11 minutes"],
            "required_evidence": [
                {"doc_contains": "enterprise_roster_emea", "phrase": "Estuary Sync"},
                {"doc_contains": "change_advisory_oct", "phrase": "CHG-4410"},
                {"doc_contains": "rollback_metrics_2025", "phrase": "11 minutes"},
            ],
            "expect_abstain": False,
        },
        {
            "id": "w1_11",
            "family": "ops_clue_chains",
            "category": "clue_chain_multihop",
            "question": "Who is the remediation owner and patch deadline for the stale TLS certificates on Beacon Gateway?",
            "expected_facts": ["Priya Nair", "14 days"],
            "required_evidence": [
                {"doc_contains": "compliance_findings_q4", "phrase": "AUD-319"},
                {"doc_contains": "remediation_tracker_2025", "phrase": "Priya Nair"},
            ],
            "expect_abstain": False,
        },
        {
            "id": "w1_12",
            "family": "ops_clue_chains",
            "category": "clue_chain_multihop",
            "question": "Who is the escalation director for the remediation owner of the Beacon Gateway TLS finding?",
            "expected_facts": ["Marcus Vance"],
            "required_evidence": [
                {"doc_contains": "compliance_findings_q4", "phrase": "AUD-319"},
                {"doc_contains": "remediation_tracker_2025", "phrase": "Priya Nair"},
                {"doc_contains": "owner_escalation_directory", "phrase": "Marcus Vance"},
            ],
            "expect_abstain": False,
        },
        # --- Unanswerable Abstention Guards (2) ---
        {
            "id": "w1_13",
            "family": "sec_borderless",
            "category": "unanswerable",
            "question": "What was Kestrel Systems Free Cash Flow in FY2021?",
            "expected_facts": [],
            "required_evidence": [],
            "expect_abstain": True,
        },
        {
            "id": "w1_14",
            "family": "ops_clue_chains",
            "category": "unanswerable",
            "question": "Which vendor manufactures the component behind incident ticket INC-9999?",
            "expected_facts": [],
            "required_evidence": [],
            "expect_abstain": True,
        },
    ]

    ds_path = root / "wave1_hard.jsonl"
    with ds_path.open("w", encoding="utf-8") as fh:
        for row in questions:
            fh.write(json.dumps(row) + "\n")

    return {
        "borderless_pdfs": len(filings),
        "ops_chain_docs": 9,
        "distractor_docs": 18,
        "wave1_questions": len(questions),
    }


if __name__ == "__main__":
    print("Generated Wave 1 benchmark:", generate_wave1_benchmark(Path("eval")))
