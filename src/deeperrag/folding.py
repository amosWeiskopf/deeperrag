"""Lossless reversible table-header folding for multi-row context packs and LLM prompts."""

from __future__ import annotations

from typing import Sequence

from deeperrag.models import EvidenceSpan
from deeperrag.tokens import TokenCounter


def _extract_table_data_lines(text: str) -> list[str]:
    """Extracts Markdown table data rows (excluding header row and separator row)."""
    lines = text.splitlines()
    data_lines: list[str] = []
    seen_sep = False
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            inner = stripped.strip("|").replace(" ", "").replace("-", "").replace(":", "").replace("|", "")
            if not inner and "-" in stripped:
                seen_sep = True
                continue
            if seen_sep:
                data_lines.append(ln)
    return data_lines


def fold_context_spans(
    spans: Sequence[EvidenceSpan],
    token_counter: TokenCounter,
    enabled: bool = True,
) -> tuple[list[tuple[EvidenceSpan, str]], int]:
    """Folds repeated identical caption/header/footnote boilerplate across sibling spans of the same table.

    Never alters EvidenceSpan.original_text so anti-laundering citation offset checks remain exact.
    Returns (list of (span, rendered_text_for_prompt), tokens_saved).
    """
    if not enabled or not spans:
        return [(sp, sp.original_text) for sp in spans], 0

    rendered: list[tuple[EvidenceSpan, str]] = []
    seen_table_sigs: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {}
    tokens_saved = 0

    for sp in spans:
        if not sp.is_table or not sp.table_id or not sp.table_meta:
            rendered.append((sp, sp.original_text))
            continue

        caption = str(sp.table_meta.get("caption", ""))
        headers = tuple(str(h) for h in sp.table_meta.get("headers", []))
        footnotes = tuple(str(f) for f in sp.table_meta.get("footnotes", []))
        sig = (caption, headers, footnotes)

        prev_sig = seen_table_sigs.get(sp.table_id)
        if prev_sig is None or prev_sig != sig:
            seen_table_sigs[sp.table_id] = sig
            rendered.append((sp, sp.original_text))
            continue

        # Fold repeated caption, units, header, separator, and identical footnotes into one compact row body
        data_lines = _extract_table_data_lines(sp.original_text)
        if not data_lines:
            rendered.append((sp, sp.original_text))
            continue

        compact = f"[Table {sp.table_id} row continuation; same headers/units/notes as above]\n" + "\n".join(
            data_lines
        )
        orig_tok = sp.token_count if sp.token_count > 0 else token_counter.count(sp.original_text)
        comp_tok = token_counter.count(compact)
        if comp_tok < orig_tok:
            tokens_saved += orig_tok - comp_tok
            rendered.append((sp, compact))
        else:
            rendered.append((sp, sp.original_text))

    return rendered, tokens_saved
