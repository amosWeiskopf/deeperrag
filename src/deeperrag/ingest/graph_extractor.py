"""Deterministic graph extractor for forward cross-references, backward overrides, and definitions."""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

from deeperrag.models import DefinitionRecord, LinkRecord, SpanRecord, TreeNode

_SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_LABEL_TARGET = (
    r"(?:Appendix\s+[A-Z0-9]+|"
    r"Section\s+\d+(?:\.\d+)*|"
    r"Clause\s+\d+(?:\.\d+)*|"
    r"Exhibit\s+[A-Z0-9]+|"
    r"Annex\s+[A-Z0-9]+|"
    r"Schedule\s+[A-Z0-9]+|"
    r"Table\s+\d+(?:\.\d+)*|"
    r"Article\s+[IVX0-9]+|"
    r"Rider\s+[A-Z0-9]+|"
    r"Amendment\s+[A-Z0-9]+|"
    r"Note\s+\d+)"
)

_FORWARD_REF_RE = re.compile(
    rf"\b(?:see|refer\s+to|defined\s+in|described\s+in|listed\s+in|specified\s+in|"
    rf"detailed\s+in|set\s+forth\s+in|outlined\s+in|subject\s+to|pursuant\s+to|per|under|in)\s+"
    rf"({_LABEL_TARGET})\b",
    re.IGNORECASE,
)

_OVERRIDE_PATTERNS = [
    re.compile(
        rf"\b(?:notwithstanding|amends|modifies|supersedes|replaces|overrides|updates|revises)\s+"
        rf"({_LABEL_TARGET})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b({_LABEL_TARGET})\s+is\s+(?:hereby\s+)?(?:amended|modified|superseded|replaced|overridden|updated)\b",
        re.IGNORECASE,
    ),
]

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")

_DEF_QUOTED_RE = re.compile(
    r'["\u201c]([A-Z][A-Za-z0-9 /\-]{2,55})["\u201d]\s+(?:means|shall\s+mean|refers\s+to|is\s+defined\s+as)\s+([^.\n]{8,260}\.?)',
)
_DEF_PLAIN_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+){1,4})\s+is\s+defined\s+as\s+([^.\n]{8,260}\.?)",
)
_DEF_BOLD_RE = re.compile(
    r"^\s*\*\*([A-Z][A-Za-z0-9 /\-]{2,55})\*\*\s*:\s*([^\n]{8,260})",
    re.MULTILINE,
)
_DEF_ACRONYM_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4})\s+\(([A-Z]{2,6})\)",
)


def _stable_id(prefix: str, *parts: str) -> str:
    raw = "|".join(parts).encode("utf-8")
    return f"{prefix}_{hashlib.blake2b(raw, digest_size=8).hexdigest()}"


def _normalize_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", label.strip().lower()).strip()
    return cleaned


def _build_node_label_lookup(nodes: Sequence[TreeNode]) -> dict[str, str]:
    """Maps normalized structural labels and titles to node_ids within a single doc+revision."""
    lookup: dict[str, str] = {}
    label_re = re.compile(rf"({_LABEL_TARGET})", re.IGNORECASE)
    # Prefer section/subsection/table over leaf when mapping structural labels
    priority = {"section": 0, "subsection": 1, "table": 2, "leaf": 3, "document": 4}
    sorted_nodes = sorted(nodes, key=lambda n: (priority.get(n.node_type, 9), n.order_index))

    for node in sorted_nodes:
        norm_title = _normalize_label(node.title)
        if norm_title and norm_title not in lookup:
            lookup[norm_title] = node.node_id
        # Slugified anchor for Markdown #heading-name links
        slug = re.sub(r"[^a-z0-9]+", "-", node.title.lower()).strip("-")
        if slug and f"#{slug}" not in lookup:
            lookup[f"#{slug}"] = node.node_id
        for match in label_re.findall(node.title):
            nm = _normalize_label(match)
            if nm and nm not in lookup:
                lookup[nm] = node.node_id
        # Also detect heading labels inside leaf opening lines if PDF lacked outline metadata
        if node.node_type == "leaf":
            first_line = node.search_text.splitlines()[-1][:120] if node.search_text else ""
            m = re.match(rf"^\s*({_LABEL_TARGET})\b", first_line, re.IGNORECASE)
            if m:
                nm = _normalize_label(m.group(1))
                if nm and nm not in lookup:
                    lookup[nm] = node.node_id
    return lookup


def extract_graph_and_definitions(
    doc_id: str,
    revision: int,
    nodes: Sequence[TreeNode],
    spans: Sequence[SpanRecord],
) -> tuple[list[LinkRecord], list[DefinitionRecord]]:
    """Extracts typed cross-references, backward overrides, and defined terms."""
    lookup = _build_node_label_lookup(nodes)
    node_by_id = {n.node_id: n for n in nodes}
    links: list[LinkRecord] = []
    definitions: list[DefinitionRecord] = []
    seen_link_keys: set[tuple[str, str, str]] = set()
    seen_def_keys: set[tuple[str, str]] = set()

    for span in spans:
        src_node = node_by_id.get(span.node_id)
        if src_node is None:
            continue
        src_parent = src_node.parent_id
        sentences = [s.strip() for s in _SENT_RE.split(span.original_text) if s.strip()]

        for sent in sentences:
            # 1. Backward overrides / amendments
            override_targets: set[str] = set()
            for pat in _OVERRIDE_PATTERNS:
                for raw_target in pat.findall(sent):
                    norm_t = _normalize_label(raw_target)
                    override_targets.add(norm_t)
                    target_id = lookup.get(norm_t)
                    # Avoid self-loop pointing to own section
                    if target_id in (span.node_id, src_parent):
                        continue
                    key = (span.node_id, norm_t, "overrides_or_amends")
                    if key in seen_link_keys:
                        continue
                    seen_link_keys.add(key)
                    links.append(
                        LinkRecord(
                            link_id=_stable_id("lnk", doc_id, span.node_id, norm_t, "override"),
                            source_node_id=span.node_id,
                            target_node_id=target_id,
                            doc_id=doc_id,
                            revision=revision,
                            link_type="overrides_or_amends",
                            raw_target=raw_target.strip(),
                            context_clause=sent[:300],
                            resolved=target_id is not None,
                        )
                    )

            # 2. Forward explicit cross-references
            for raw_target in _FORWARD_REF_RE.findall(sent):
                norm_t = _normalize_label(raw_target)
                if norm_t in override_targets:
                    continue
                target_id = lookup.get(norm_t)
                if target_id in (span.node_id, src_parent):
                    continue
                key = (span.node_id, norm_t, "cross_ref")
                if key in seen_link_keys:
                    continue
                seen_link_keys.add(key)
                links.append(
                    LinkRecord(
                        link_id=_stable_id("lnk", doc_id, span.node_id, norm_t, "xref"),
                        source_node_id=span.node_id,
                        target_node_id=target_id,
                        doc_id=doc_id,
                        revision=revision,
                        link_type="cross_ref",
                        raw_target=raw_target.strip(),
                        context_clause=sent[:300],
                        resolved=target_id is not None,
                    )
                )

            # 3. Markdown internal/relative links
            for label, href in _MD_LINK_RE.findall(sent):
                href = href.strip()
                if href.startswith(("http://", "https://", "mailto:")):
                    continue
                target_id = lookup.get(href.lower()) or lookup.get(_normalize_label(label))
                key = (span.node_id, href.lower(), "cross_ref")
                if key in seen_link_keys or target_id in (span.node_id, src_parent):
                    continue
                seen_link_keys.add(key)
                links.append(
                    LinkRecord(
                        link_id=_stable_id("lnk", doc_id, span.node_id, href, "mdlink"),
                        source_node_id=span.node_id,
                        target_node_id=target_id,
                        doc_id=doc_id,
                        revision=revision,
                        link_type="cross_ref",
                        raw_target=label.strip() or href,
                        context_clause=sent[:300],
                        resolved=target_id is not None,
                    )
                )

        # 4. Defined-terms extraction
        text = span.original_text
        for pat in (_DEF_QUOTED_RE, _DEF_PLAIN_RE, _DEF_BOLD_RE):
            for term, def_body in pat.findall(text):
                clean_term = " ".join(term.split()).strip()
                norm_term = clean_term.lower()
                if len(norm_term) < 3 or (doc_id, norm_term) in seen_def_keys:
                    continue
                seen_def_keys.add((doc_id, norm_term))
                definitions.append(
                    DefinitionRecord(
                        def_id=_stable_id("def", doc_id, span.span_id, norm_term),
                        doc_id=doc_id,
                        revision=revision,
                        term=clean_term,
                        normalized_term=norm_term,
                        node_id=span.node_id,
                        span_id=span.span_id,
                        definition_text=f"{clean_term}: {def_body.strip()}",
                    )
                )

        for full_name, acronym in _DEF_ACRONYM_RE.findall(text):
            norm_acr = acronym.strip().lower()
            if len(norm_acr) < 2 or (doc_id, norm_acr) in seen_def_keys:
                continue
            seen_def_keys.add((doc_id, norm_acr))
            definitions.append(
                DefinitionRecord(
                    def_id=_stable_id("def", doc_id, span.span_id, norm_acr),
                    doc_id=doc_id,
                    revision=revision,
                    term=acronym.strip(),
                    normalized_term=norm_acr,
                    node_id=span.node_id,
                    span_id=span.span_id,
                    definition_text=f"{acronym.strip()} stands for {full_name.strip()}.",
                )
            )

    return links, definitions
