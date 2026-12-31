"""Hierarchy tree builder, natural-boundary chunker, table splitter, and contextual enricher."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from deeperrag.config import ChunkingConfig
from deeperrag.ingest.pdf_parser import ParsedBlock, ParsedDocument, _table_rows_to_markdown
from deeperrag.models import ExtractionFlag, LinkRecord, SpanRecord, TreeNode
from deeperrag.tokens import TokenCounter

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ENTITY_TAG_RE = re.compile(
    r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z0-9]+){0,3}|[A-Z]{2,6}|v\d+(?:\.\d+)*|Q[1-4]\s*\d{4}|FY\d{2,4}|\d{4})\b"
)


def _stable_id(prefix: str, *parts: str) -> str:
    raw = "|".join(parts).encode("utf-8")
    return f"{prefix}_{hashlib.blake2b(raw, digest_size=8).hexdigest()}"


def _format_locator(
    file_type: str,
    start_page: int | None,
    end_page: int | None,
    start_line: int | None,
    end_line: int | None,
) -> tuple[str, str]:
    if file_type in ("pdf", "pptx"):
        sp = start_page or 1
        ep = end_page or sp
        return f"p. {sp}", f"p. {ep}"
    sl = start_line or 1
    el = end_line or sl
    return f"L{sl}", f"L{el}"


def _format_span_locator(
    file_type: str,
    start_page: int | None,
    end_page: int | None,
    start_line: int | None,
    end_line: int | None,
) -> str:
    if file_type in ("pdf", "pptx"):
        sp = start_page or 1
        ep = end_page or sp
        return f"p. {sp}" if sp == ep else f"pp. {sp}-{ep}"
    sl = start_line or 1
    el = end_line or sl
    return f"L{sl}" if sl == el else f"L{sl}-L{el}"


def _extract_entity_tags(text: str, title: str = "", heading_path: str = "") -> str:
    found = _ENTITY_TAG_RE.findall(f"{title} {heading_path} {text}")
    seen: set[str] = set()
    uniq: list[str] = []
    for item in found:
        low = item.lower()
        if low in seen or len(item) <= 1:
            continue
        seen.add(low)
        uniq.append(item)
        if len(uniq) >= 32:
            break
    return " ".join(uniq)


def _extractive_summary(title: str, texts: list[str], tc: TokenCounter, max_tokens: int = 80) -> str:
    if not texts:
        return title
    first_sents: list[str] = []
    for t in texts[:4]:
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(t.strip()) if s.strip()]
        if sents:
            first_sents.append(sents[0])
    combined = f"{title}. " + " ".join(first_sents)
    return tc.truncate(combined.strip(), max_tokens)


def _split_text_natural(
    text: str,
    tc: TokenCounter,
    target_min: int,
    target_max: int,
    hard_max: int,
    overlap_tokens: int,
) -> list[str]:
    if tc.count(text) <= target_max:
        return [text]
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]
    if not sentences:
        return [tc.truncate(text, hard_max)]

    chunks: list[str] = []
    curr: list[str] = []
    curr_tok = 0

    for sent in sentences:
        s_tok = tc.count(sent)
        if s_tok > hard_max:
            if curr:
                chunks.append(" ".join(curr))
                curr = []
                curr_tok = 0
            # Hard-split oversized sentence/block cleanly on token boundaries
            words = sent.split()
            sub: list[str] = []
            for w in words:
                cand = " ".join(sub + [w])
                if tc.count(cand) > hard_max and sub:
                    chunks.append(" ".join(sub))
                    sub = [w]
                else:
                    sub.append(w)
            if sub:
                chunks.append(" ".join(sub))
            continue

        if curr and curr_tok + s_tok > target_max:
            chunks.append(" ".join(curr))
            # Optional light tail sentence overlap for continuity
            overlap: list[str] = []
            ov_tok = 0
            for prev_s in reversed(curr):
                pt = tc.count(prev_s)
                if ov_tok + pt <= overlap_tokens:
                    overlap.insert(0, prev_s)
                    ov_tok += pt
                else:
                    break
            curr = overlap + [sent]
            curr_tok = ov_tok + s_tok
        else:
            curr.append(sent)
            curr_tok += s_tok

    if curr:
        # Merge tiny trailing fragment into previous chunk if within hard_max
        tail = " ".join(curr)
        if chunks and tc.count(tail) < max(60, target_min // 4):
            merged = f"{chunks[-1]} {tail}"
            if tc.count(merged) <= hard_max:
                chunks[-1] = merged
            else:
                chunks.append(tail)
        else:
            chunks.append(tail)
    return chunks


def _compose_leaf_search_text(
    doc: ParsedDocument,
    heading_path: str,
    parent_lead: str,
    original_text: str,
) -> str:
    header_parts = [f"Document: {doc.title}"]
    if doc.doc_version:
        header_parts.append(f"Version: {doc.doc_version}")
    if doc.effective_date:
        header_parts.append(f"Effective: {doc.effective_date}")
    header_parts.append(f"Path: {heading_path}")
    if parent_lead and parent_lead not in original_text:
        header_parts.append(f"Context: {parent_lead}")
    return "\n".join(header_parts) + "\n" + original_text


def build_tree_and_spans(
    doc_id: str,
    revision: int,
    parsed: ParsedDocument,
    tc: TokenCounter,
    cfg: ChunkingConfig,
) -> tuple[list[TreeNode], list[SpanRecord], list[LinkRecord]]:
    """Builds Document / Section / Subsection / Table / Leaf tree with verbatim spans."""
    nodes: list[TreeNode] = []
    spans: list[SpanRecord] = []
    links: list[LinkRecord] = []

    root_id = _stable_id("n", doc_id, "root")
    doc_start_loc, doc_end_loc = _format_locator(
        parsed.file_type,
        1 if parsed.file_type in ("pdf", "pptx") else None,
        max(1, parsed.page_count) if parsed.file_type in ("pdf", "pptx") else None,
        1 if parsed.file_type not in ("pdf", "pptx") else None,
        max((b.end_line or 1 for b in parsed.blocks), default=1) if parsed.file_type not in ("pdf", "pptx") else None,
    )
    root_node = TreeNode(
        node_id=root_id,
        doc_id=doc_id,
        revision=revision,
        node_type="document",
        title=parsed.title,
        heading_path=parsed.title,
        parent_id=None,
        order_index=0,
        start_locator=doc_start_loc,
        end_locator=doc_end_loc,
        start_page=1 if parsed.file_type in ("pdf", "pptx") else None,
        end_page=max(1, parsed.page_count) if parsed.file_type in ("pdf", "pptx") else None,
        summary=parsed.title,
        search_text=parsed.title,
        entity_tags=_extract_entity_tags(parsed.title),
        token_count=tc.count(parsed.title),
    )
    nodes.append(root_node)

    # Stack of (level, node_id, title, heading_path)
    section_stack: list[tuple[int, str, str, str]] = [(0, root_id, parsed.title, parsed.title)]
    section_texts: dict[str, list[str]] = {root_id: []}
    section_leads: dict[str, str] = {root_id: ""}
    section_counter = 0
    leaf_order = 0
    table_counter = 0

    def current_parent() -> tuple[str, str]:
        return section_stack[-1][1], section_stack[-1][3]

    def flush_prose_buffer(
        buf_blocks: list[ParsedBlock],
        parent_id: str,
        heading_path: str,
    ) -> None:
        nonlocal leaf_order
        if not buf_blocks:
            return
        # Group paragraphs up to target_max_tokens while keeping clean page/line boundaries
        groups: list[list[ParsedBlock]] = []
        curr_group: list[ParsedBlock] = []
        curr_tok = 0
        for blk in buf_blocks:
            b_tok = tc.count(blk.text)
            if curr_group and (
                curr_tok + b_tok > cfg.target_max_tokens
                or (
                    parsed.file_type == "pdf"
                    and curr_group[-1].end_page is not None
                    and blk.start_page is not None
                    and blk.start_page - curr_group[-1].end_page > 1
                )
            ):
                groups.append(curr_group)
                curr_group = [blk]
                curr_tok = b_tok
            else:
                curr_group.append(blk)
                curr_tok += b_tok
        if curr_group:
            groups.append(curr_group)

        for grp in groups:
            combined = "\n\n".join(b.text for b in grp)
            pieces = _split_text_natural(
                combined,
                tc,
                cfg.target_min_tokens,
                cfg.target_max_tokens,
                cfg.hard_max_tokens,
                cfg.overlap_tokens,
            )
            sp = grp[0].start_page
            ep = grp[-1].end_page
            sl = grp[0].start_line
            el = grp[-1].end_line
            printed = grp[0].printed_page
            grp_bboxes = [b.bbox for b in grp if b.bbox]
            span_bbox = (
                [
                    round(min(b[0] for b in grp_bboxes), 2),
                    round(min(b[1] for b in grp_bboxes), 2),
                    round(max(b[2] for b in grp_bboxes), 2),
                    round(max(b[3] for b in grp_bboxes), 2),
                ]
                if grp_bboxes and sp == ep
                else (grp_bboxes[0] if grp_bboxes else None)
            )
            flags: list[ExtractionFlag] = list(
                dict.fromkeys(f for b in grp for f in b.extraction_flags)
            ) or ["ok"]
            if len(flags) > 1 and "ok" in flags:
                flags = [f for f in flags if f != "ok"]

            parent_lead = section_leads.get(parent_id, "")
            if not parent_lead and pieces:
                first_sent = _SENT_SPLIT_RE.split(pieces[0].strip())[0]
                section_leads[parent_id] = tc.truncate(first_sent, cfg.parent_lead_max_tokens)

            for part_idx, piece in enumerate(pieces):
                leaf_order += 1
                node_id = _stable_id("n", doc_id, parent_id, str(leaf_order), str(part_idx))
                span_id = _stable_id("s", doc_id, node_id)
                st_loc, en_loc = _format_locator(parsed.file_type, sp, ep, sl, el)
                span_loc = _format_span_locator(parsed.file_type, sp, ep, sl, el)
                search_txt = _compose_leaf_search_text(
                    parsed, heading_path, section_leads.get(parent_id, ""), piece
                )
                tok_cnt = tc.count(piece)
                leaf_title = heading_path.split(" > ")[-1]
                nodes.append(
                    TreeNode(
                        node_id=node_id,
                        doc_id=doc_id,
                        revision=revision,
                        node_type="leaf",
                        title=leaf_title,
                        heading_path=heading_path,
                        parent_id=parent_id,
                        order_index=leaf_order,
                        start_locator=st_loc,
                        end_locator=en_loc,
                        start_page=sp,
                        end_page=ep,
                        start_line=sl,
                        end_line=el,
                        printed_page=printed,
                        summary=tc.truncate(piece, 60),
                        search_text=search_txt,
                        entity_tags=_extract_entity_tags(piece, leaf_title, heading_path),
                        token_count=tok_cnt,
                        extraction_flags=flags,
                    )
                )
                spans.append(
                    SpanRecord(
                        span_id=span_id,
                        node_id=node_id,
                        doc_id=doc_id,
                        revision=revision,
                        original_text=piece,
                        locator=span_loc,
                        start_page=sp,
                        end_page=ep,
                        start_line=sl,
                        end_line=el,
                        bbox=span_bbox,
                        token_count=tok_cnt,
                        is_table=False,
                    )
                )
                section_texts.setdefault(parent_id, []).append(piece)
                section_texts.setdefault(root_id, []).append(piece)

    prose_buffer: list[ParsedBlock] = []
    for blk in parsed.blocks:
        if blk.kind == "heading":
            pid, hpath = current_parent()
            flush_prose_buffer(prose_buffer, pid, hpath)
            prose_buffer = []

            lvl = max(1, min(3, blk.heading_level))
            while len(section_stack) > 1 and section_stack[-1][0] >= lvl:
                section_stack.pop()
            parent_id, parent_path = current_parent()
            section_counter += 1
            sec_id = _stable_id("n", doc_id, "sec", str(section_counter), blk.text)
            sec_path = f"{parent_path} > {blk.text}"
            st_loc, en_loc = _format_locator(
                parsed.file_type, blk.start_page, blk.end_page, blk.start_line, blk.end_line
            )
            sec_type = "section" if lvl == 1 else "subsection"
            nodes.append(
                TreeNode(
                    node_id=sec_id,
                    doc_id=doc_id,
                    revision=revision,
                    node_type=sec_type,
                    title=blk.text,
                    heading_path=sec_path,
                    parent_id=parent_id,
                    order_index=section_counter,
                    start_locator=st_loc,
                    end_locator=en_loc,
                    start_page=blk.start_page,
                    end_page=blk.end_page,
                    start_line=blk.start_line,
                    end_line=blk.end_line,
                    printed_page=blk.printed_page,
                    summary=blk.text,
                    search_text=f"{sec_path}\n{blk.text}",
                    entity_tags=_extract_entity_tags(blk.text, blk.text, sec_path),
                    token_count=tc.count(blk.text),
                    extraction_flags=list(blk.extraction_flags),
                )
            )
            section_stack.append((lvl, sec_id, blk.text, sec_path))
            section_texts[sec_id] = []
            section_leads[sec_id] = ""
            continue

        if blk.kind == "table":
            pid, hpath = current_parent()
            flush_prose_buffer(prose_buffer, pid, hpath)
            prose_buffer = []

            table_counter += 1
            table_id = _stable_id("tbl", doc_id, str(table_counter))
            table_node_id = _stable_id("n", doc_id, "table", str(table_counter))
            t_title = blk.table_caption or f"Table {table_counter}"
            t_path = f"{hpath} > {t_title}"
            st_loc, en_loc = _format_locator(
                parsed.file_type, blk.start_page, blk.end_page, blk.start_line, blk.end_line
            )
            span_loc = _format_span_locator(
                parsed.file_type, blk.start_page, blk.end_page, blk.start_line, blk.end_line
            )
            nodes.append(
                TreeNode(
                    node_id=table_node_id,
                    doc_id=doc_id,
                    revision=revision,
                    node_type="table",
                    title=t_title,
                    heading_path=t_path,
                    parent_id=pid,
                    order_index=table_counter,
                    start_locator=st_loc,
                    end_locator=en_loc,
                    start_page=blk.start_page,
                    end_page=blk.end_page,
                    start_line=blk.start_line,
                    end_line=blk.end_line,
                    printed_page=blk.printed_page,
                    summary=f"{t_title} {blk.table_units} Headers: {', '.join(blk.table_headers)}".strip(),
                    search_text=f"{t_path}\n{blk.table_units}\n{' | '.join(blk.table_headers)}",
                    entity_tags=_extract_entity_tags(
                        " ".join(blk.table_headers) + " " + blk.table_units, t_title, t_path
                    ),
                    token_count=tc.count(blk.text),
                    extraction_flags=list(blk.extraction_flags),
                )
            )

            # Row-level indexing for >= row_level_min_rows tables (pinpoint 40-token row spans),
            # else compact token-bounded row groups; always repeating caption, units, headers, footnotes.
            headers = blk.table_headers
            all_rows = blk.table_rows
            prefix_lines = []
            if blk.table_caption:
                prefix_lines.append(blk.table_caption)
            if blk.table_units and blk.table_units not in blk.table_caption:
                prefix_lines.append(f"Units: {blk.table_units}")
            prefix_str = "\n".join(prefix_lines)
            footnote_str = "\n".join(blk.table_footnotes)

            row_groups: list[list[list[str]]] = []
            is_row_level = (
                cfg.row_level_tables
                and cfg.row_level_min_rows <= len(all_rows) <= cfg.row_level_max_rows
            )
            if is_row_level:
                row_groups = [[row] for row in all_rows]
            else:
                max_grp_rows = max(1, cfg.large_table_row_group_size)
                curr_rows: list[list[str]] = []
                for row in all_rows:
                    candidate = _table_rows_to_markdown(headers, curr_rows + [row])
                    full_cand = "\n".join(p for p in [prefix_str, candidate, footnote_str] if p)
                    if curr_rows and (
                        len(curr_rows) >= max_grp_rows or tc.count(full_cand) > cfg.target_max_tokens
                    ):
                        row_groups.append(curr_rows)
                        curr_rows = [row]
                    else:
                        curr_rows.append(row)
                if curr_rows or not row_groups:
                    row_groups.append(curr_rows)

            prev_row_node_id: str | None = None
            for rg_idx, rgroup in enumerate(row_groups):
                leaf_order += 1
                md_body = _table_rows_to_markdown(headers, rgroup)
                verbatim = "\n".join(p for p in [prefix_str, md_body, footnote_str] if p)
                rg_node_id = _stable_id("n", doc_id, table_id, str(rg_idx))
                rg_span_id = _stable_id("s", doc_id, rg_node_id)
                tok_cnt = tc.count(verbatim)
                row_label_hint = f" > {rgroup[0][0]}" if (is_row_level and rgroup and rgroup[0]) else ""
                search_txt = _compose_leaf_search_text(
                    parsed, f"{t_path}{row_label_hint}", section_leads.get(pid, ""), verbatim
                )
                table_meta: dict[str, Any] = {
                    "caption": blk.table_caption,
                    "units": blk.table_units,
                    "headers": headers,
                    "rows": rgroup,
                    "footnotes": blk.table_footnotes,
                    "is_row_span": is_row_level,
                    "row_group_index": rg_idx,
                    "row_group_count": len(row_groups),
                }
                nodes.append(
                    TreeNode(
                        node_id=rg_node_id,
                        doc_id=doc_id,
                        revision=revision,
                        node_type="leaf",
                        title=f"{t_title}{row_label_hint}",
                        heading_path=t_path,
                        parent_id=table_node_id,
                        order_index=leaf_order,
                        start_locator=st_loc,
                        end_locator=en_loc,
                        start_page=blk.start_page,
                        end_page=blk.end_page,
                        start_line=blk.start_line,
                        end_line=blk.end_line,
                        printed_page=blk.printed_page,
                        summary=tc.truncate(verbatim, 70),
                        search_text=search_txt,
                        entity_tags=_extract_entity_tags(verbatim, f"{t_title}{row_label_hint}", t_path),
                        token_count=tok_cnt,
                        extraction_flags=list(blk.extraction_flags),
                    )
                )
                spans.append(
                    SpanRecord(
                        span_id=rg_span_id,
                        node_id=rg_node_id,
                        doc_id=doc_id,
                        revision=revision,
                        original_text=verbatim,
                        locator=span_loc,
                        start_page=blk.start_page,
                        end_page=blk.end_page,
                        start_line=blk.start_line,
                        end_line=blk.end_line,
                        bbox=blk.bbox,
                        token_count=tok_cnt,
                        is_table=True,
                        table_id=table_id,
                        table_meta=table_meta,
                    )
                )
                section_texts.setdefault(pid, []).append(verbatim)
                if prev_row_node_id is not None:
                    links.append(
                        LinkRecord(
                            link_id=_stable_id("lnk", prev_row_node_id, rg_node_id, "tcont"),
                            source_node_id=prev_row_node_id,
                            target_node_id=rg_node_id,
                            doc_id=doc_id,
                            revision=revision,
                            link_type="table_continuation",
                            raw_target=t_title,
                            context_clause="Table row-group continuation",
                            resolved=True,
                        )
                    )
                prev_row_node_id = rg_node_id
            continue

        prose_buffer.append(blk)

    pid, hpath = current_parent()
    flush_prose_buffer(prose_buffer, pid, hpath)

    # Populate extractive summaries for internal document/section/subsection nodes
    for node in nodes:
        if node.node_type in ("document", "section", "subsection"):
            child_texts = section_texts.get(node.node_id, [])
            summary = _extractive_summary(node.title, child_texts, tc, max_tokens=80)
            node.summary = summary
            node.search_text = f"{node.heading_path}\n{summary}"
            node.entity_tags = _extract_entity_tags(summary, node.title, node.heading_path)
            node.token_count = tc.count(node.search_text)

    return nodes, spans, links
