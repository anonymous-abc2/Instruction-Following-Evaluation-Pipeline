"""Constraint-following scorer: programmatic checks + LLM override + semantic eval.

Supports 20 deterministic check types, response sanitization, real parsers
for JSON/CSV/XML, and a rule-based pre-classifier that assigns check types
from structured constraint fields — the LLM only extracts parameters.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import re
import xml.etree.ElementTree as ET
import yaml

from eval_harness.llm.client import LLMClient
from eval_harness.models.constraint import (
    Constraint,
    NodeType,
    Scope,
    VerifiableType,
    FormatType,
)
from eval_harness.models.graph import ConstraintGraph
from eval_harness.models.scorer import (
    CheckSpec,
    ConstraintVerdict,
    LLMOverrideResult,
    ProgrammaticResult,
    ScoringResult,
)
from eval_harness.prompts.scorer import (
    BRANCH_SELECT_SYSTEM,
    CHECK_GEN_SYSTEM,
    OVERRIDE_SYSTEM,
    RECONCILE_SYSTEM,
    SECTION_EXTRACT_SYSTEM,
    SEMANTIC_EVAL_SYSTEM,
    UNIT_SPLIT_SYSTEM,
    VERDICT_FIX_SYSTEM,
    build_branch_select_messages,
    build_check_gen_messages,
    build_override_messages,
    build_reconcile_messages,
    build_section_extract_messages,
    build_semantic_eval_messages,
    build_unit_split_messages,
    build_verdict_fix_messages,
    _build_response_structure,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Response sanitizer — strip meta-commentary that inflates counts
# ═══════════════════════════════════════════════════════════════════════════════

_SEPARATOR_TAIL = re.compile(r"\n---+\s*\n.*$", re.DOTALL)

_ITALIC_META = re.compile(
    r"\n\n\s*[*_]+[^*_]*(?:word|constraint|request|asked|includ|follow|note|count|response)[^*_]*[*_]+\s*$",
    re.IGNORECASE | re.DOTALL,
)

_PAREN_META = re.compile(
    r"\n\n\s*\([^)]*(?:word|constraint|request|asked|includ|follow|note|count|response)[^)]*\)\s*$",
    re.IGNORECASE | re.DOTALL,
)

_PREFIX_LINES = re.compile(
    r"^[ \t]*(?:"
    r"note\s*:|"
    r"\*note\s*:|"
    r"this response\s|"
    r"i(?:'ve| have) (?:included|used|ensured|followed|kept|made sure)|"
    r"as (?:requested|instructed|asked)|"
    r"word count\s*:|"
    r"total (?:word|character) count\s*:|"
    r"the (?:above|response) (?:is|has|contains|uses|follows)"
    r").*$",
    re.IGNORECASE | re.MULTILINE,
)


def _sanitize(response: str) -> str:
    """Strip model meta-commentary that inflates word/keyword counts."""
    if not response:
        return ""
    text = response.rstrip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].replace('""', '"')

    text = _SEPARATOR_TAIL.sub("", text)
    text = _ITALIC_META.sub("", text)
    text = _PAREN_META.sub("", text)

    lines = text.split("\n")
    while lines:
        stripped = lines[-1].strip()
        if not stripped:
            lines.pop()
            continue
        if _PREFIX_LINES.match(stripped):
            lines.pop()
            while lines and not lines[-1].strip():
                lines.pop()
        else:
            break

    return "\n".join(lines).strip()


# ═══════════════════════════════════════════════════════════════════════════════
# Markdown stripping for accurate word counts
# ═══════════════════════════════════════════════════════════════════════════════

def _strip_markdown(text: str) -> str:
    """Remove markdown formatting that inflates word counts."""
    lines = text.splitlines()
    cleaned: list[str] = []
    in_code_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            cleaned.append(line)
            continue
        if re.match(r"^\|[\s\-:|]+\|$", stripped):
            continue
        if "|" in stripped and stripped.startswith("|"):
            cells = [c.strip() for c in stripped.split("|") if c.strip()]
            cleaned.append(" ".join(cells))
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
        line = re.sub(r"\*([^*]+)\*", r"\1", line)
        line = re.sub(r"__([^_]+)__", r"\1", line)
        line = re.sub(r"_([^_]+)_", r"\1", line)
        line = re.sub(r"^\s*[-*•]\s+", "", line)
        line = re.sub(r"^\s*\d+[.)]\s+", "", line)
        cleaned.append(line)
    return "\n".join(cleaned)


# ═══════════════════════════════════════════════════════════════════════════════
# Code-fence stripping & section validation utilities
# ═══════════════════════════════════════════════════════════════════════════════

def _strip_code_fences(text: str) -> str:
    """Extract content from within code fences, or return text unchanged."""
    m = re.search(r"```\w*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text


def _validate_extracted_section(
    section: str,
    constraint_text: str,
    check_specs: list[CheckSpec],
    response_text: str,
) -> tuple[bool, str]:
    """Return (is_valid, reason). If invalid, reason is fed back for retry."""
    if not section or len(section.strip()) < 10:
        return False, "Extracted section is empty or trivially small"

    ct = check_specs[0].check_type if check_specs else ""
    c_lower = constraint_text.lower()

    if ct in ("json_valid", "json_key_count", "json_key_order", "item_count"):
        if any(w in c_lower for w in ("manifest", "json", "tool")):
            if not re.search(r"[\[{]", section):
                return False, (
                    "Constraint targets a JSON manifest/array but the extracted "
                    "section contains no JSON structures. Look for the ```json code block."
                )

    if ct in ("csv_valid", "csv_column_names"):
        csv_lines = [ln for ln in section.strip().splitlines() if "," in ln]
        if len(csv_lines) < 2:
            return False, (
                "Constraint targets CSV data but the extracted section has "
                "fewer than 2 comma-separated lines. Look for the ```csv block."
            )

    sec_len = len(section.strip())
    resp_len = len(response_text.strip())
    ratio = sec_len / max(resp_len, 1)
    if ratio > 0.85 and "global" not in c_lower:
        scope_words = {"manifest", "summary", "introduction", "conclusion",
                       "poem", "table", "csv", "json", "ingredient", "step",
                       "brief", "analysis", "explanation"}
        if any(w in c_lower for w in scope_words):
            return False, (
                "The extracted section covers >85% of the response, but "
                "the constraint targets a specific named section. "
                "Use the structure map to find the correct section."
            )

    return True, "OK"


# ═══════════════════════════════════════════════════════════════════════════════
# Table parsing utilities
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_markdown_table(text: str) -> tuple[list[str], list[list[str]]]:
    """Parse markdown table into (headers, rows_of_cells)."""
    table_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines.append(stripped)
        elif table_lines:
            break

    if len(table_lines) < 2:
        return [], []

    def split_row(line: str) -> list[str]:
        return [c.strip() for c in line.strip("|").split("|")]

    headers = split_row(table_lines[0])
    data_rows = []
    for line in table_lines[1:]:
        if re.match(r"^\|[\s\-:|]+\|$", line.strip()):
            continue
        data_rows.append(split_row(line))

    return headers, data_rows


def _parse_html_table(text: str) -> tuple[list[str], list[list[str]]]:
    """Parse HTML table into (headers, rows_of_cells) using regex."""
    table_match = re.search(r"<table[^>]*>(.*?)</table>", text, re.DOTALL | re.IGNORECASE)
    if not table_match:
        return [], []

    table_html = table_match.group(1)
    rows_raw = re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, re.DOTALL | re.IGNORECASE)
    if not rows_raw:
        return [], []

    def extract_cells(row_html: str) -> list[str]:
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.DOTALL | re.IGNORECASE)
        return [re.sub(r"<[^>]+>", "", c).strip() for c in cells]

    headers = []
    data_rows = []
    for i, row in enumerate(rows_raw):
        cells = extract_cells(row)
        if not cells:
            continue
        if i == 0 and re.search(r"<th\b", row, re.IGNORECASE):
            headers = cells
        else:
            data_rows.append(cells)

    if not headers and data_rows:
        headers = data_rows.pop(0)

    return headers, data_rows


def _parse_plain_text_table(text: str) -> tuple[list[str], list[list[str]]]:
    """Parse pipe-delimited or fixed-width plain text tables."""
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if len(lines) < 2:
        return [], []

    pipe_lines = [l for l in lines if l.count("|") >= 2]
    if len(pipe_lines) >= 2:
        def split_pipe(line: str) -> list[str]:
            return [c.strip() for c in line.strip().strip("|").split("|") if c.strip() or True]

        headers = split_pipe(pipe_lines[0])
        data_rows = []
        for line in pipe_lines[1:]:
            stripped = line.strip()
            if re.match(r"^[\s|+\-=]+$", stripped):
                continue
            data_rows.append(split_pipe(line))
        if data_rows:
            return headers, data_rows

    ws_lines = []
    for line in lines:
        if re.search(r"\S\s{2,}\S", line):
            ws_lines.append(line)
    if len(ws_lines) >= 2:
        headers = re.split(r"\s{2,}", ws_lines[0].strip())
        data_rows = [re.split(r"\s{2,}", l.strip()) for l in ws_lines[1:]
                     if not re.match(r"^[\s\-=]+$", l.strip())]
        if data_rows:
            return headers, data_rows

    return [], []


# ═══════════════════════════════════════════════════════════════════════════════
# JSON extraction utility
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_json(text: str) -> tuple[object | None, str]:
    try:
        return json.loads(text.strip()), "raw text"
    except (json.JSONDecodeError, ValueError):
        pass
    m = re.search(r"```(?:json)?\s*\n(.*?)\n\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip()), "code fence"
        except (json.JSONDecodeError, ValueError):
            pass
    return None, ""


def _extract_json_values(text: str) -> str:
    data, _ = _extract_json(text)
    if data is None:
        return text
    values: list[str] = []
    def collect(obj):
        if isinstance(obj, str):
            values.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                collect(v)
        elif isinstance(obj, list):
            for item in obj:
                collect(item)
    collect(data)
    return " ".join(values)


# ═══════════════════════════════════════════════════════════════════════════════
# Core counting functions
# ═══════════════════════════════════════════════════════════════════════════════

def _count_words(text: str) -> int:
    cleaned = _strip_markdown(text)
    return len(cleaned.split())


def _count_sentences(text: str) -> int:
    return len([s for s in re.split(r"[.!?]+", text.strip()) if s.strip()])


def _count_csv_data_rows(text: str) -> int:
    """Count data rows in CSV-like text (excluding the header row)."""
    try:
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(text[:2048])
        reader = csv.reader(io.StringIO(text.strip()), dialect)
        rows = [r for r in reader if any(cell.strip() for cell in r)]
        return max(0, len(rows) - 1) if len(rows) >= 2 else 0
    except (csv.Error, Exception):
        return 0


def _count_json_array_elements(text: str) -> int:
    """Count elements if text is a JSON array."""
    stripped = text.strip()
    if not stripped.startswith("["):
        return 0
    try:
        parsed = json.loads(stripped)
        return len(parsed) if isinstance(parsed, list) else 0
    except (json.JSONDecodeError, Exception):
        return 0


def _count_items(text: str) -> int:
    """Count structural items using multiple strategies, return best non-zero."""
    bullets = len(re.findall(r"^[\s]*[-*•]\s", text, re.MULTILINE))
    numbered = len(re.findall(r"^[\s]*\d+[.)]\s", text, re.MULTILINE))
    step_headers = len(re.findall(
        r"^[\s]*(?:\*\*)?Step\s+\d+[.:)\]]?(?:\*\*)?", text, re.MULTILINE | re.IGNORECASE,
    ))
    _, table_rows = _parse_markdown_table(text)
    csv_rows = _count_csv_data_rows(text)
    dialogue_turns = len(_split_by_speaker(text))
    json_items = _count_json_array_elements(text)
    sections = len(_split_by_section(text))

    best = max(bullets, numbered, step_headers, len(table_rows), csv_rows,
               dialogue_turns, json_items, sections)

    if best == 0 and len(text.strip()) > 100:
        best = len(_split_by_paragraph(text))

    return best


def _count_paragraphs(text: str) -> int:
    return len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()])


def _count_lines(text: str) -> int:
    return len([l for l in text.strip().splitlines() if l.strip()])


def _count_characters(text: str, include_spaces: bool = True) -> int:
    if include_spaces:
        return len(text.strip())
    return len(text.strip().replace(" ", "").replace("\n", "").replace("\t", ""))


def _count_sections(text: str) -> int:
    return len(re.findall(r"^#{1,6}\s+", text, re.MULTILINE))


# ═══════════════════════════════════════════════════════════════════════════════
# Format detection (real parsers)
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_json(text: str) -> bool:
    data, _ = _extract_json(text)
    return data is not None


def _detect_csv(text: str) -> bool:
    lines = text.strip().splitlines()
    if len(lines) < 2:
        return False
    try:
        dialect = csv.Sniffer().sniff(lines[0])
        reader = csv.reader(io.StringIO("\n".join(lines[:10])), dialect)
        rows = list(reader)
        if len(rows) >= 2:
            col_counts = [len(r) for r in rows]
            return all(c == col_counts[0] and c > 1 for c in col_counts)
    except csv.Error:
        pass
    comma_counts = [line.count(",") for line in lines[:10] if line.strip()]
    if len(comma_counts) >= 2:
        return all(c > 0 and c == comma_counts[0] for c in comma_counts)
    return False


def _detect_xml(text: str) -> bool:
    try:
        ET.fromstring(text.strip())
        return True
    except ET.ParseError:
        pass
    m = re.search(r"```(?:xml)?\s*\n(.*?)\n\s*```", text, re.DOTALL)
    if m:
        try:
            ET.fromstring(m.group(1).strip())
            return True
        except ET.ParseError:
            pass
    return False


def _detect_table(text: str) -> bool:
    headers, rows = _parse_markdown_table(text)
    if headers and rows:
        return True
    if "<table" in text.lower():
        h, r = _parse_html_table(text)
        if h or r:
            return True
        return True
    h, r = _parse_plain_text_table(text)
    if h and r:
        return True
    return False


def _detect_list(text: str) -> bool:
    bullets = len(re.findall(r"^[\s]*[-*•]\s+", text, re.MULTILINE))
    numbered = len(re.findall(r"^[\s]*\d+[.)]\s+", text, re.MULTILINE))
    step_headers = len(re.findall(
        r"^[\s]*(?:#{1,4}\s+)?(?:\*\*)?Step\s+\d+[.:)\]]?(?:\*\*)?",
        text, re.MULTILINE | re.IGNORECASE,
    ))
    heading_items = len(re.findall(r"^#{1,4}\s+\d+[.)]\s+", text, re.MULTILINE))
    if bullets >= 2 or numbered >= 2 or step_headers >= 2 or heading_items >= 2:
        return True
    non_empty = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(non_empty) >= 3:
        long_lines = sum(1 for ln in non_empty if len(ln.split()) >= 5)
        if long_lines >= 3:
            return True
    return False


def _detect_dialogue(text: str) -> bool:
    speaker_lines = re.findall(
        r"^[\s]*(?:\*\*)?[A-Z][a-zA-Z\s'.]+?(?:\*\*)?:\s+", text, re.MULTILINE,
    )
    if len(speaker_lines) >= 2:
        return True
    bold_speaker = re.findall(
        r"^[\s]*\*\*[A-Z][^*\n]{1,40}:\*\*\s", text, re.MULTILINE,
    )
    if len(bold_speaker) >= 2:
        return True
    any_speaker = re.findall(
        r"^[\s]*\*{0,2}[A-Z][a-zA-Z\s'.\-]{1,40}(?::\*{0,2}|\*{0,2}:)\s", text, re.MULTILINE,
    )
    return len(any_speaker) >= 2


# ═══════════════════════════════════════════════════════════════════════════════
# Programmatic section splitters (zero LLM)
# ═══════════════════════════════════════════════════════════════════════════════

def _split_by_sentence(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _split_by_paragraph(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def _split_by_bullet(text: str) -> list[str]:
    items = re.findall(
        r"^\s*[-*•]\s+(.+?)(?=\n\s*[-*•]\s|\n\s*\n|\Z)",
        text, re.MULTILINE | re.DOTALL,
    )
    return [i.strip() for i in items if i.strip()]


def _split_by_numbered_item(text: str) -> list[str]:
    items = re.findall(
        r"^\s*\d+[.)]\s+(.+?)(?=\n\s*\d+[.)]\s|\n\s*\n|\Z)",
        text, re.MULTILINE | re.DOTALL,
    )
    return [i.strip() for i in items if i.strip()]


def _split_by_speaker(text: str) -> list[tuple[str, str]]:
    turns = re.findall(
        r"(?:^|\n)\s*(?:\*\*)?([A-Z][a-zA-Z\s'.]+?)(?:\*\*)?:\s+(.+?)(?=\n\s*(?:\*\*)?[A-Z][a-zA-Z\s'.]+?(?:\*\*)?:|\Z)",
        text, re.DOTALL,
    )
    if not turns:
        turns = re.findall(
            r"(?:^|\n)\s*\*\*([A-Z][^*\n]{1,40}):\*\*\s+(.+?)(?=\n\s*\*\*[A-Z][^*\n]{1,40}:\*\*|\Z)",
            text, re.DOTALL,
        )
    return [(name.strip(), speech.strip()) for name, speech in turns if speech.strip()]


def _split_by_stanza(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"\n\s*\n", text.strip()) if s.strip()]


def _split_by_table_row(text: str) -> list[str]:
    _, rows = _parse_markdown_table(text)
    return [" | ".join(r) for r in rows]


def _split_by_csv_row(text: str) -> list[str]:
    """Split CSV text into individual data rows (excluding the header)."""
    stripped = _strip_code_fences(text).strip()
    try:
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(stripped[:2048])
        reader = csv.reader(io.StringIO(stripped), dialect)
        all_rows = [r for r in reader if any(cell.strip() for cell in r)]
        if len(all_rows) < 2:
            return []
        return [" ".join(cell.strip() for cell in row) for row in all_rows[1:]]
    except (csv.Error, Exception):
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(lines) < 2:
            return []
        if "," in lines[0]:
            return [ln.replace(",", " ").strip() for ln in lines[1:]]
        return []


def _split_by_section(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(^#{1,6}\s+.+$)", text, flags=re.MULTILINE)
    sections: list[tuple[str, str]] = []
    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        sections.append((heading, body))
    return sections


_ORDINAL_MAP = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10, "last": -1, "final": -1,
}


def _ordinal_to_int(s: str) -> int | None:
    s = s.strip().lower()
    if s in _ORDINAL_MAP:
        return _ORDINAL_MAP[s]
    m = re.match(r"(\d+)", s)
    return int(m.group(1)) if m else None


def _split_by_unit(text: str, unit: str, format_hint: str | None = None) -> list[str]:
    u = unit.lower().rstrip("s")
    fh = (format_hint or "").lower()

    if u in ("bullet", "point", "item", "tip", "reason", "example",
             "way", "idea", "takeaway", "fact", "feature"):
        if fh == "json":
            stripped = _strip_code_fences(text).strip()
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [json.dumps(el, ensure_ascii=False) if isinstance(el, (dict, list)) else str(el) for el in parsed]
            except (json.JSONDecodeError, ValueError):
                pass
        if fh == "csv":
            csv_rows = _split_by_csv_row(text)
            if csv_rows:
                return csv_rows
        result = _split_by_bullet(text) or _split_by_numbered_item(text)
        return result if result else _split_by_paragraph(text)

    if u in ("step",):
        result = _split_by_numbered_item(text)
        return result if result else _split_by_bullet(text) or _split_by_paragraph(text)
    if u == "sentence":
        return _split_by_sentence(text)
    if u == "paragraph":
        return _split_by_paragraph(text)
    if u in ("line", "verse"):
        return [ln for ln in text.splitlines() if ln.strip()]
    if u == "stanza":
        return _split_by_stanza(text)

    if u == "row":
        if fh == "csv":
            csv_rows = _split_by_csv_row(text)
            if csv_rows:
                return csv_rows
        if fh and fh.startswith("table"):
            table_rows = _split_by_table_row(text)
            if table_rows:
                return table_rows
        csv_rows = _split_by_csv_row(text)
        if csv_rows:
            return csv_rows
        table_rows = _split_by_table_row(text)
        if table_rows:
            return table_rows
        return []

    if u in ("speaker", "person", "character"):
        return [speech for _, speech in _split_by_speaker(text)]
    if u in ("exchange", "turn"):
        if fh == "dialogue":
            turns = _split_by_speaker(text)
            return [speech for _, speech in turns]
        turns = _split_by_speaker(text)
        return [speech for _, speech in turns]
    if u in ("section", "part"):
        return [body for _, body in _split_by_section(text)]
    if u == "session":
        sections = _split_by_section(text)
        by_session = [body for h, body in sections if "session" in h.lower()]
        return by_session if by_session else _split_by_paragraph(text)
    if u == "tweet":
        return _split_by_paragraph(text)
    if u == "category":
        sections = _split_by_section(text)
        return [body for _, body in sections] if sections else _split_by_paragraph(text)
    return _split_by_paragraph(text)


# ═══════════════════════════════════════════════════════════════════════════════
# Programmatic section extraction (before LLM fallback)
# ═══════════════════════════════════════════════════════════════════════════════

_SECTION_NAMES = [
    "summary", "introduction", "conclusion", "analysis", "body", "manifest",
    "brief", "ingredients", "steps", "takeaways", "explanation", "poem",
    "table", "story", "recipe", "instructions", "overview",
]


def _try_programmatic_section_extract(c: Constraint, text: str) -> str | None:
    """Extract the relevant section programmatically. Returns None if LLM needed."""
    ctext = c.text.lower()

    for name in _SECTION_NAMES:
        if name not in ctext:
            continue
        if name == "table":
            _, rows = _parse_markdown_table(text)
            if rows:
                hdrs, _ = _parse_markdown_table(text)
                header_line = "| " + " | ".join(hdrs) + " |" if hdrs else ""
                data_lines = ["| " + " | ".join(r) + " |" for r in rows]
                return "\n".join([header_line] + data_lines) if header_line else "\n".join(data_lines)
        for heading, body in _split_by_section(text):
            if name in heading.lower():
                return body
        paras = _split_by_paragraph(text)
        if name == "poem" and paras:
            for p in paras:
                lines = [ln for ln in p.splitlines() if ln.strip()]
                if len(lines) >= 2 and all(len(ln.split()) < 15 for ln in lines):
                    return p
        break

    ordinal_m = re.search(
        r"(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|\d+(?:st|nd|rd|th)?)\s+"
        r"(paragraph|sentence|item|step|line|stanza|ingredient|point|bullet|row|exchange|turn)",
        ctext,
    )
    if ordinal_m:
        pos = _ordinal_to_int(ordinal_m.group(1))
        unit = ordinal_m.group(2)
        items = _split_by_unit(text, unit)
        if pos is not None:
            if pos == -1:
                pos = len(items)
            if 0 < pos <= len(items):
                return items[pos - 1]

    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Tier classification — route each constraint to the right verification path
# ═══════════════════════════════════════════════════════════════════════════════

_PER_ITEM_UNITS = (
    r"bullet\s*point|point|item|step|sentence|paragraph|section|line|stanza|verse|"
    r"row|exchange|turn|speaker|character|person|tweet|session|category|topic|"
    r"tip|reason|example|way|idea|takeaway"
)

_PER_ITEM_RE = re.compile(
    rf"(?:each|every|per)\s+(?:{_PER_ITEM_UNITS})",
    re.IGNORECASE,
)

_HARD_KEYWORDS = ("rhyme", "palindrom", "alliterat")

_SECTION_REF_RE = re.compile(
    r"(?:in\s+the|the)\s+(?:summary|introduction|conclusion|analysis|body|"
    r"table|poem|brief|manifest|ingredients?|steps?|takeaways?|explanation|"
    r"recipe|instructions?|overview)",
    re.IGNORECASE,
)

_ORDINAL_SECTION_RE = re.compile(
    r"(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|\d+(?:st|nd|rd|th)?)\s+"
    r"(?:paragraph|sentence|item|step|line|stanza|ingredient|point|bullet|row|exchange|turn)",
    re.IGNORECASE,
)


def _classify_tier(c: Constraint) -> str:
    """Route constraint to A/B/C/D/E tier."""
    if c.verifiable_type == VerifiableType.NONE_SEMANTIC and c.format_type == FormatType.NONE:
        return "E"

    combined = (c.text + " " + (c.measurable_target or "")).lower()

    if any(kw in combined for kw in _HARD_KEYWORDS):
        return "D"
    if "acrostic" in combined:
        return "D"

    if _PER_ITEM_RE.search(combined):
        return "B"

    if c.scope == Scope.LOCAL:
        if _SECTION_REF_RE.search(combined) or _ORDINAL_SECTION_RE.search(combined):
            return "C"
        return "C"

    return "A"


# ═══════════════════════════════════════════════════════════════════════════════
# Verifiability gate (kept for backward compat, used by _classify_tier)
# ═══════════════════════════════════════════════════════════════════════════════

def _is_verifiable(c: Constraint) -> bool:
    if c.node_type == NodeType.CONDITION:
        return False
    if c.verifiable_type != VerifiableType.NONE_SEMANTIC:
        return True
    if c.format_type != FormatType.NONE:
        return True
    return False


_VAGUE_PATTERNS = re.compile(
    r"(?:domain[- ]?related|detailed\s+analysis|fictional|creative\s+writing|"
    r"write\s+a\s+(?:detailed|short|brief)\s+(?:analysis|essay|story|mission|report)|"
    r"draft\s+a\s+(?:short|brief)\s+(?:fictional|creative)|"
    r"allow\s+(?:\w+\s+)?(?:hyphens|dashes|spaces)|"
    r"appropriate\s+(?:tone|style|language|register))",
    re.IGNORECASE,
)

_CROSS_REF_PATTERNS = re.compile(
    r"(?:(?:each|every)\s+\w+\s+in\s+the\s+\w+\s+(?:is|are|must\s+be)\s+"
    r"(?:also\s+)?(?:mentioned|included|present|listed|referenced)\s+in\s+the)|"
    r"(?:mentioned\s+in\s+(?:the\s+)?\w+\s+exactly\s+once)",
    re.IGNORECASE,
)


def _should_escalate_to_semantic(c: Constraint) -> bool:
    """Return True if a nominally-verifiable constraint is too vague or complex
    for any programmatic check and should be routed to Tier E (semantic LLM)."""
    combined = (c.text + " " + (c.measurable_target or "")).strip()
    combined_lower = combined.lower()

    if _VAGUE_PATTERNS.search(combined):
        return True

    if _CROSS_REF_PATTERNS.search(combined):
        return True

    if c.verifiable_type == VerifiableType.KEYWORDS_LEXICAL:
        has_quoted = bool(re.search(r"['\"]([^'\"]+)['\"]", combined))
        has_number = bool(re.search(r"\d+", combined))
        has_specific_letter = bool(re.search(
            r"(?:letter|character)\s+['\"]?[a-zA-Z]['\"]?", combined, re.IGNORECASE,
        ))
        has_forbidden = bool(re.search(
            r"(?:don'?t|do\s+not|never|avoid|without|exclud|forbid|must\s+not|no\s+)\s+"
            r"(?:use|include|mention|repeat|write|say|contain)",
            combined, re.IGNORECASE,
        ))
        has_keyword_signal = has_quoted or has_number or has_specific_letter or has_forbidden
        if not has_keyword_signal and not c.measurable_target:
            return True

    return False


# ═══════════════════════════════════════════════════════════════════════════════
# Comparison helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _compare(actual: int, target: int, op: str) -> bool:
    if op == "eq":
        return actual == target
    if op == "gte":
        return actual >= target
    if op == "lte":
        return actual <= target
    if op == "gt":
        return actual > target
    if op == "lt":
        return actual < target
    return actual == target


def _compare_with_margin(actual: int, target: int, op: str, margin_pct: float = 0.05) -> tuple[bool, str]:
    if target == 0:
        return actual == 0, "target is 0"
    if op == "eq" and target > 0:
        margin = int(target * margin_pct)
        diff = abs(actual - target)
        if diff <= max(margin, 1):
            return True, f"within ±{margin_pct*100:.0f}% margin (diff={diff})"
        return False, f"outside margin (diff={diff}, {diff/target*100:.1f}% off)"
    strict = _compare(actual, target, op)
    return strict, "strict comparison"


# ═══════════════════════════════════════════════════════════════════════════════
# RULE-BASED PRE-CLASSIFIER — assigns check types from structured fields
# so the LLM only needs to extract numeric targets / keywords
# ═══════════════════════════════════════════════════════════════════════════════

# Patterns to detect what kind of count is being requested
_NUMBER_PAT = re.compile(r"(\d+)")

_TEXT_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30, "fifty": 50, "hundred": 100,
    "single": 1, "a single": 1, "only one": 1, "just one": 1,
}


def _extract_text_number(text: str) -> int | None:
    """Parse the first numeric target from text (digits or English words)."""
    m = re.search(r"(\d+)\s*times?", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    for word, val in sorted(_TEXT_NUMBERS.items(), key=lambda x: -len(x[0])):
        if re.search(r"\b" + re.escape(word) + r"\b", text, re.IGNORECASE):
            return val
    m = re.search(r"\b(\d+)\b", text)
    if m:
        return int(m.group(1))
    return None


# Table cell constraints
_TABLE_CELL_WORDS = re.compile(
    r"(?:each|every)\s+(?:table\s+)?cell\s+(?:must\s+|should\s+)?(?:contain|have|include|be|hold)\s+"
    r"(?:only\s+|at\s+most\s+|no\s+more\s+than\s+|exactly\s+|just\s+)?(\w+)\s+words?",
    re.IGNORECASE,
)
_WORD_COUNT = re.compile(r"(\d+)\s*[-–]?\s*words?\b", re.IGNORECASE)
_SENTENCE_COUNT = re.compile(r"(\d+)\s*sentences?\b", re.IGNORECASE)
_PARAGRAPH_COUNT = re.compile(r"(\d+)\s*paragraphs?\b", re.IGNORECASE)
_LINE_COUNT = re.compile(r"(\d+)\s*[-–]?\s*lines?\b", re.IGNORECASE)
_CHAR_COUNT = re.compile(r"(\d+)\s*characters?\b", re.IGNORECASE)
_SECTION_COUNT = re.compile(r"(\d+)\s*sections?\b", re.IGNORECASE)
_BULLET_COUNT = re.compile(r"(\d+)\s*(?:bullet\s*points?|bullets?|items?|points?|examples?|steps?|reasons?|tips?|ways?|things?|options?|ideas?|suggestions?|benefits?|advantages?|disadvantages?|pros?|cons?|facts?|features?|elements?|components?|aspects?)\b", re.IGNORECASE)
_TABLE_ROW = re.compile(r"(\d+)\s*(?:rows?|entries|records?)\b", re.IGNORECASE)
_TABLE_COL = re.compile(r"(\d+)\s*(?:columns?|cols?)\b", re.IGNORECASE)
_TABLE_DIM = re.compile(r"(\d+)\s*[x×*]\s*(\d+)", re.IGNORECASE)

_KEYWORD_USE = re.compile(r"(?:use|include|mention|contain|repeat)\s+(?:the\s+)?(?:word|phrase|term)\s+['\"]([^'\"]+)['\"]\s*(?:\w+\s+)*?(?:(\d+)\s*times?)?", re.IGNORECASE)
_KEYWORD_USE_ALT = re.compile(r"['\"]([^'\"]+)['\"]\s+(?:\w+\s+)*?(\d+)\s*times?", re.IGNORECASE)
_KEYWORD_N_TIMES = re.compile(r"['\"]([^'\"]+)['\"]\D*?(\d+)\s*times?", re.IGNORECASE)
_FORBIDDEN_WORD = re.compile(r"(?:do\s+not|don'?t|never|avoid|without)\s+(?:use|include|mention|say|write)\s+(?:the\s+)?(?:word|phrase|term|letter)?\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
_FORBIDDEN_LETTER = re.compile(r"(?:do\s+not|don'?t|never|avoid|without)\s+(?:use|include)\s+(?:the\s+)?letter\s+['\"]?([a-zA-Z])['\"]?", re.IGNORECASE)
_STARTING_LETTER = re.compile(r"(?:every|each|all)\s+(?:sentence|line|paragraph)\s+(?:must\s+|should\s+)?(?:start|begin)\s+with\s+(?:the\s+letter\s+)?['\"]?([a-zA-Z])['\"]?", re.IGNORECASE)
_STARTING_WORD = re.compile(r"(?:start|begin)\s+(?:the\s+response\s+)?with\s+['\"]([^'\"]+)['\"]", re.IGNORECASE)
_ENDING_PHRASE = re.compile(r"(?:end|finish|conclude)\s+(?:the\s+response\s+|each\s+sentence\s+)?with\s+['\"]([^'\"]+)['\"]", re.IGNORECASE)

_OPERATOR_EXACT = re.compile(r"exactly|precise|strictly", re.IGNORECASE)

# Compound range patterns: "more than X [words] and less than Y [words]"
_COMPOUND_RANGE = re.compile(
    r"(?:more\s+than|greater\s+than|over|above|at\s+least|minimum|no\s+fewer\s+than)\s+(\d+)"
    r"(?:\s+\w+)*?\s+(?:and|but)\s+"
    r"(?:less\s+than|fewer\s+than|under|below|at\s+most|maximum|no\s+more\s+than)\s+(\d+)",
    re.IGNORECASE,
)
# Also reversed: "less than Y [words] and more than X"
_COMPOUND_RANGE_REV = re.compile(
    r"(?:less\s+than|fewer\s+than|under|below|at\s+most)\s+(\d+)"
    r"(?:\s+\w+)*?\s+(?:and|but)\s+"
    r"(?:more\s+than|greater\s+than|over|above|at\s+least)\s+(\d+)",
    re.IGNORECASE,
)
# "between X and Y"
_BETWEEN = re.compile(r"between\s+(\d+)\s+and\s+(\d+)", re.IGNORECASE)
# "X-Y words" or "X to Y words"
_DASH_RANGE = re.compile(r"(\d+)\s*[-–—]\s*(\d+)\s*(?:words?|sentences?|paragraphs?|lines?|characters?|items?)\b", re.IGNORECASE)
_TO_RANGE = re.compile(r"(\d+)\s+to\s+(\d+)\s*(?:words?|sentences?|paragraphs?|lines?|characters?|items?)\b", re.IGNORECASE)

# Per-clause operator detection (applied to text AROUND a specific number)
_LOWER_BOUND = re.compile(r"(?:more\s+than|greater\s+than|over|above)\s+\d+", re.IGNORECASE)
_LOWER_BOUND_INC = re.compile(r"(?:at\s+least|minimum|no\s+fewer\s+than|≥)\s*\d+", re.IGNORECASE)
_UPPER_BOUND = re.compile(r"(?:less\s+than|fewer\s+than|under|below)\s+\d+", re.IGNORECASE)
_UPPER_BOUND_INC = re.compile(r"(?:at\s+most|maximum|no\s+more\s+than|not\s+exceeding|≤)\s*\d+", re.IGNORECASE)


def _detect_operator(text: str) -> str:
    """Detect the single dominant operator in a constraint's text."""
    if _OPERATOR_EXACT.search(text):
        return "eq"
    if _UPPER_BOUND.search(text):
        return "lt"
    if _UPPER_BOUND_INC.search(text):
        return "lte"
    if _LOWER_BOUND.search(text):
        return "gt"
    if _LOWER_BOUND_INC.search(text):
        return "gte"
    return "eq"


_STRICT_LOWER = re.compile(r"(?:more\s+than|greater\s+than|over|above)", re.IGNORECASE)
_INCLUSIVE_LOWER = re.compile(r"(?:at\s+least|minimum|no\s+fewer\s+than)", re.IGNORECASE)
_STRICT_UPPER = re.compile(r"(?:less\s+than|fewer\s+than|under|below)", re.IGNORECASE)
_INCLUSIVE_UPPER = re.compile(r"(?:at\s+most|maximum|no\s+more\s+than|not\s+exceeding)", re.IGNORECASE)


def _detect_range(text: str, unit_keyword: str) -> list[tuple[int, str]] | None:
    """Detect if the text has a compound range (lower and upper bound).
    Returns list of (value, operator) pairs, or None if no range found."""

    # "more than X [words] and less than Y [words]"
    m = _COMPOUND_RANGE.search(text)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        prefix = text[:m.start(1)]
        lo_op = "gte" if _INCLUSIVE_LOWER.search(prefix) else "gt"
        mid_to_end = text[m.start(2):]
        hi_op = "lte" if _INCLUSIVE_UPPER.search(text[m.start(2) - 30:m.start(2)]) else "lt"
        return [(lo, lo_op), (hi, hi_op)]

    # "less than Y [words] and more than X" (reversed)
    m = _COMPOUND_RANGE_REV.search(text)
    if m:
        hi, lo = int(m.group(1)), int(m.group(2))
        prefix = text[:m.start(1)]
        hi_op = "lte" if _INCLUSIVE_UPPER.search(prefix) else "lt"
        lo_op = "gte" if _INCLUSIVE_LOWER.search(text[m.start(2) - 30:m.start(2)]) else "gt"
        return [(lo, lo_op), (hi, hi_op)]

    # "between X and Y"
    m = _BETWEEN.search(text)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        return [(lo, "gte"), (hi, "lte")]

    # "X-Y words" or "X to Y words"
    for pat in (_DASH_RANGE, _TO_RANGE):
        m = pat.search(text)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            return [(lo, "gte"), (hi, "lte")]

    return None


_FORMAT_HINT_MAP = {
    FormatType.STRUCTURED_JSON: "json",
    FormatType.STRUCTURED_CSV: "csv",
    FormatType.STRUCTURED_XML: "xml",
    FormatType.STRUCTURED_YAML: "yaml",
    FormatType.TABLES_MARKDOWN: "table_markdown",
    FormatType.TABLES_HTML: "table_html",
    FormatType.TABLES_PLAIN: "table_plain",
    FormatType.LISTS_BULLETED: "list_bulleted",
    FormatType.LISTS_NUMBERED: "list_numbered",
    FormatType.LISTS_STEP_BY_STEP: "list_step",
    FormatType.DIALOGUE: "dialogue",
    FormatType.POETRY: "poetry",
    FormatType.PROSE: "prose",
}


def _preclassify(c: Constraint) -> list[CheckSpec]:
    """Rule-based check type assignment from structured fields. Returns list of CheckSpecs
    (usually 1, sometimes 2 for table NxM). Returns empty list if can't determine."""
    text = c.text
    target_str = c.measurable_target or ""
    specs: list[CheckSpec] = []
    _fmt_hint = _FORMAT_HINT_MAP.get(c.format_type)

    # ── FORMAT-TYPE based checks (highest priority for format constraints) ──
    fmt = c.format_type
    if fmt == FormatType.STRUCTURED_JSON:
        specs.append(CheckSpec(check_type="json_valid", explanation="Validate JSON using json.loads()"))
    elif fmt == FormatType.STRUCTURED_CSV:
        specs.append(CheckSpec(check_type="csv_valid", explanation="Validate CSV structure using csv.Sniffer"))
        col_m = re.search(
            r"columns?\s*(?:must\s+be|should\s+be|are|[-:=])\s*:?\s*(.+?)(?:\.\s|$)",
            text, re.IGNORECASE,
        )
        if col_m:
            col_names = col_m.group(1).strip().rstrip(".")
            specs.append(CheckSpec(
                check_type="csv_column_names", keyword=col_names.lower(),
                explanation=f"CSV must have columns: {col_names}",
            ))
            return specs
        quoted_cols = re.findall(r"'([^']+)'", target_str)
        if not quoted_cols:
            quoted_cols = re.findall(r"'([^']+)'", text)
        if quoted_cols:
            col_names = ", ".join(quoted_cols)
            specs.append(CheckSpec(
                check_type="csv_column_names", keyword=col_names.lower(),
                explanation=f"CSV must have columns: {col_names}",
            ))
            return specs
    elif fmt == FormatType.STRUCTURED_XML:
        specs.append(CheckSpec(check_type="xml_valid", explanation="Validate XML using xml.etree.ElementTree"))
    elif fmt == FormatType.STRUCTURED_YAML:
        specs.append(CheckSpec(check_type="yaml_valid", explanation="Validate YAML using yaml.safe_load"))
    elif fmt in (FormatType.TABLES_MARKDOWN, FormatType.TABLES_HTML, FormatType.TABLES_PLAIN):
        specs.append(CheckSpec(check_type="format_check", keyword="table", explanation="Detect table format using real parser"))
    elif fmt in (FormatType.LISTS_BULLETED,):
        specs.append(CheckSpec(check_type="format_check", keyword="list", explanation="Detect bulleted list format"))
    elif fmt in (FormatType.LISTS_NUMBERED, FormatType.LISTS_STEP_BY_STEP):
        specs.append(CheckSpec(check_type="format_check", keyword="list", explanation="Detect numbered/step list format"))
    elif fmt == FormatType.DIALOGUE:
        specs.append(CheckSpec(check_type="format_check", keyword="dialogue", explanation="Detect dialogue format (Speaker: ...)"))
    elif fmt == FormatType.POETRY:
        specs.append(CheckSpec(check_type="format_check", keyword="poetry", explanation="Detect poetry format"))

    combined = f"{text} {target_str}"

    # ── Table cell word limit (check before keywords/count to catch it) ───
    m = _TABLE_CELL_WORDS.search(combined)
    if m:
        num_str = m.group(1).lower()
        n = _TEXT_NUMBERS.get(num_str) or (int(num_str) if num_str.isdigit() else None)
        if n is not None:
            specs.append(CheckSpec(
                check_type="table_cell_max_words", target_value=n, operator="lte",
                explanation=f"Each table cell must have at most {n} word(s)",
            ))

    # ── VERIFIABLE TYPE: Keywords/Lexical ─────────────────────────────────
    if c.verifiable_type == VerifiableType.KEYWORDS_LEXICAL:
        # Forbidden letter
        m = _FORBIDDEN_LETTER.search(combined)
        if m:
            specs.append(CheckSpec(
                check_type="forbidden_letter", keyword=m.group(1).lower(),
                target_value=0, operator="eq",
                explanation=f"Ensure letter '{m.group(1)}' does not appear",
            ))
            return specs  # don't also add forbidden_word

        # Starting letter
        m = _STARTING_LETTER.search(combined)
        if m:
            specs.append(CheckSpec(
                check_type="starting_letter", keyword=m.group(1).lower(),
                explanation=f"Every sentence must start with '{m.group(1)}'",
            ))
            return specs

        # Forbidden word
        m = _FORBIDDEN_WORD.search(combined)
        if m:
            specs.append(CheckSpec(
                check_type="forbidden_word", keyword=m.group(1).lower(),
                target_value=0, operator="eq", case_insensitive=True,
                explanation=f"Word/phrase '{m.group(1)}' must not appear",
            ))
            return specs

        # Keyword with count — try count-extracting patterns first, then plain keyword
        kw_found = None
        kw_count = 1
        for pat in (_KEYWORD_N_TIMES, _KEYWORD_USE_ALT):
            m = pat.search(combined)
            if m:
                kw_found = m.group(1)
                kw_count = int(m.group(2)) if m.group(2) else 1
                break
        if not kw_found:
            m = _KEYWORD_USE.search(combined)
            if m:
                kw_found = m.group(1)
                kw_count = int(m.group(2)) if m.group(2) else 1
        # Also try unquoted unit/word patterns: "the unit g", "the word hello"
        if not kw_found:
            unit_m = re.search(
                r"(?:the\s+)?(?:measurement\s+)?(?:unit|word|term|letter)\s+([a-zA-Z]+)"
                r"\s+(?:\w+\s+)*?(?:exactly\s+)?(\d+)\s*times?",
                combined, re.IGNORECASE,
            )
            if unit_m:
                kw_found = unit_m.group(1)
                kw_count = int(unit_m.group(2))
        if not kw_found:
            unit_m2 = re.search(
                r"(?:repeat|use)\s+(?:the\s+)?(?:measurement\s+)?(?:unit|word|term)\s+"
                r"['\"]?([a-zA-Z]+)['\"]?\s+(?:\w+\s+)*?(?:exactly\s+)?(\d+)\s*times?",
                combined, re.IGNORECASE,
            )
            if unit_m2:
                kw_found = unit_m2.group(1)
                kw_count = int(unit_m2.group(2))

        if kw_found:
            op = "gte" if "at least" in combined.lower() else "eq"
            specs.append(CheckSpec(
                check_type="keyword_count", keyword=kw_found.lower(),
                target_value=kw_count, operator=op, case_insensitive=True,
                explanation=f"Word/phrase '{kw_found}' must appear {op} {kw_count} times",
            ))
            return specs

        # Ending phrase
        m = _ENDING_PHRASE.search(combined)
        if m:
            specs.append(CheckSpec(
                check_type="phrase_position", keyword=m.group(1), pattern="end",
                explanation=f"Response must end with '{m.group(1)}'",
            ))
            return specs

        # Starting phrase
        m = _STARTING_WORD.search(combined)
        if m:
            specs.append(CheckSpec(
                check_type="phrase_position", keyword=m.group(1), pattern="start",
                explanation=f"Response must start with '{m.group(1)}'",
            ))
            return specs

    # ── Consonant / vowel ending or starting checks ─────────────────────
    vowel_end = re.search(r"(?:must|should|needs?\s+to)\s+end\s+with\s+a\s+vowel", combined, re.IGNORECASE)
    consonant_end = re.search(r"(?:must|should|needs?\s+to)\s+end\s+with\s+a\s+consonant", combined, re.IGNORECASE)
    vowel_start = re.search(r"(?:must|should|needs?\s+to)\s+(?:start|begin)\s+with\s+a\s+vowel", combined, re.IGNORECASE)
    consonant_start = re.search(r"(?:must|should|needs?\s+to)\s+(?:start|begin)\s+with\s+a\s+consonant", combined, re.IGNORECASE)

    if consonant_end:
        specs.append(CheckSpec(
            check_type="format_check",
            pattern=r"[bcdfghjklmnpqrstvwxyz][^a-zA-Z]*$",
            case_insensitive=True,
            explanation="Response/section must end with a consonant",
        ))
        return specs
    if vowel_end:
        specs.append(CheckSpec(
            check_type="format_check",
            pattern=r"[aeiou][^a-zA-Z]*$",
            case_insensitive=True,
            explanation="Response/section must end with a vowel",
        ))
        return specs
    if consonant_start:
        specs.append(CheckSpec(
            check_type="format_check",
            pattern=r"^\s*[bcdfghjklmnpqrstvwxyz]",
            case_insensitive=True,
            explanation="Response/section must start with a consonant",
        ))
        return specs
    if vowel_start:
        specs.append(CheckSpec(
            check_type="format_check",
            pattern=r"^\s*[aeiou]",
            case_insensitive=True,
            explanation="Response/section must start with a vowel",
        ))
        return specs

    # ── Case enforcement (uppercase / lowercase / title case) ─────────────
    case_upper = re.search(
        r"(?:entirely\s+in|written\s+in|must\s+be\s+in|should\s+be\s+in|use\s+only|all\s+in)\s+"
        r"(?:ALL\s+)?(?:CAPS|uppercase|capital\s+letters|UPPER\s*CASE)",
        combined, re.IGNORECASE,
    )
    case_lower = re.search(
        r"(?:entirely\s+in|written\s+in|must\s+be\s+in|should\s+be\s+in|use\s+only|all\s+in)\s+"
        r"(?:lowercase|lower\s+case|small\s+letters)",
        combined, re.IGNORECASE,
    )
    case_title = re.search(
        r"(?:in\s+title\s+case|title[- ]?case\s+(?:format|style))",
        combined, re.IGNORECASE,
    )
    if case_upper:
        specs.append(CheckSpec(
            check_type="case_check", keyword="upper",
            explanation="Entire text must be in UPPERCASE",
        ))
        return specs
    if case_lower:
        specs.append(CheckSpec(
            check_type="case_check", keyword="lower",
            explanation="Entire text must be in lowercase",
        ))
        return specs
    if case_title:
        specs.append(CheckSpec(
            check_type="case_check", keyword="title",
            explanation="Text must be in Title Case",
        ))
        return specs

    # ── VERIFIABLE TYPE: Length/Count ──────────────────────────────────────
    if c.verifiable_type == VerifiableType.LENGTH_COUNT:

        # Table dimensions NxM
        m = _TABLE_DIM.search(combined)
        if m:
            rows, cols = int(m.group(1)), int(m.group(2))
            specs.append(CheckSpec(
                check_type="table_row_count", target_value=rows, operator="eq",
                explanation=f"Table must have {rows} data rows",
            ))
            specs.append(CheckSpec(
                check_type="table_column_count", target_value=cols, operator="eq",
                explanation=f"Table must have {cols} columns",
            ))
            return specs

        # Table rows
        op = _detect_operator(combined)
        m = _TABLE_ROW.search(combined)
        if m:
            n = int(m.group(1))
            specs.append(CheckSpec(
                check_type="table_row_count", target_value=n, operator=op,
                explanation=f"Table must have {op} {n} data rows",
            ))

        # Table columns
        m = _TABLE_COL.search(combined)
        if m:
            n = int(m.group(1))
            specs.append(CheckSpec(
                check_type="table_column_count", target_value=n, operator=op,
                explanation=f"Table must have {op} {n} columns",
            ))

        if specs:
            return specs

        # ── Detect which unit (word/sentence/paragraph/etc.) ─────────
        unit_checks = [
            (_WORD_COUNT, "word_count", "words"),
            (_SENTENCE_COUNT, "sentence_count", "sentences"),
            (_PARAGRAPH_COUNT, "paragraph_count", "paragraphs"),
            (_LINE_COUNT, "line_count", "lines"),
            (_CHAR_COUNT, "character_count", "characters"),
            (_SECTION_COUNT, "section_count", "sections"),
            (_BULLET_COUNT, "item_count", "items"),
        ]

        for unit_pat, check_type, unit_label in unit_checks:
            if not unit_pat.search(combined):
                continue

            # Try compound range first: "more than X and less than Y words"
            range_bounds = _detect_range(combined, unit_label)
            if range_bounds:
                for val, bound_op in range_bounds:
                    specs.append(CheckSpec(
                        check_type=check_type, target_value=val, operator=bound_op,
                        explanation=f"{unit_label.title()} count must be {bound_op} {val}",
                    ))
                return specs

            # Single value
            m = unit_pat.search(combined)
            if m:
                n = int(m.group(1))
                single_op = _detect_operator(combined)
                specs.append(CheckSpec(
                    check_type=check_type, target_value=n, operator=single_op,
                    explanation=f"{unit_label.title()} count must be {single_op} {n}",
                ))
                return specs

        # Generic number fallback — try to extract any number from measurable_target
        # First check if there's a compound range in the combined text
        range_bounds = _detect_range(combined, "")
        if range_bounds:
            t_lower = combined.lower()
            ct = "item_count"
            label = "items"
            for kw, ct_name, lbl in [
                ("word", "word_count", "words"), ("sentence", "sentence_count", "sentences"),
                ("paragraph", "paragraph_count", "paragraphs"), ("line", "line_count", "lines"),
                ("character", "character_count", "characters"), ("char", "character_count", "characters"),
                ("section", "section_count", "sections"), ("heading", "section_count", "sections"),
                ("row", "table_row_count", "rows"), ("column", "table_column_count", "columns"),
                ("key", "json_key_count", "keys"), ("propert", "json_key_count", "keys"),
                ("field", "json_key_count", "keys"),
            ]:
                if kw in t_lower:
                    ct, label = ct_name, lbl
                    break
            for val, bound_op in range_bounds:
                specs.append(CheckSpec(
                    check_type=ct, target_value=val, operator=bound_op,
                    explanation=f"{label.title()} count must be {bound_op} {val} (from range)",
                ))
            return specs

        m = _NUMBER_PAT.search(target_str)
        if m:
            n = int(m.group(1))
            single_op = _detect_operator(combined)
            t_lower = combined.lower()
            if "word" in t_lower:
                specs.append(CheckSpec(check_type="word_count", target_value=n, operator=single_op,
                                       explanation=f"Word count {single_op} {n} (from target)"))
            elif "sentence" in t_lower:
                specs.append(CheckSpec(check_type="sentence_count", target_value=n, operator=single_op,
                                       explanation=f"Sentence count {single_op} {n} (from target)"))
            elif "paragraph" in t_lower:
                specs.append(CheckSpec(check_type="paragraph_count", target_value=n, operator=single_op,
                                       explanation=f"Paragraph count {single_op} {n} (from target)"))
            elif "line" in t_lower:
                specs.append(CheckSpec(check_type="line_count", target_value=n, operator=single_op,
                                       explanation=f"Line count {single_op} {n} (from target)"))
            elif any(w in t_lower for w in ("character", "char")):
                specs.append(CheckSpec(check_type="character_count", target_value=n, operator=single_op,
                                       explanation=f"Character count {single_op} {n} (from target)"))
            elif "row" in t_lower:
                specs.append(CheckSpec(check_type="table_row_count", target_value=n, operator=single_op,
                                       explanation=f"Table row count {single_op} {n} (from target)"))
            elif any(w in t_lower for w in ("column", "col")):
                specs.append(CheckSpec(check_type="table_column_count", target_value=n, operator=single_op,
                                       explanation=f"Table column count {single_op} {n} (from target)"))
            elif any(w in t_lower for w in ("section", "heading")):
                specs.append(CheckSpec(check_type="section_count", target_value=n, operator=single_op,
                                       explanation=f"Section count {single_op} {n} (from target)"))
            elif any(w in t_lower for w in ("key", "propert", "field")):
                specs.append(CheckSpec(check_type="json_key_count", target_value=n, operator=single_op,
                                       explanation=f"JSON key count {single_op} {n} (from target)"))
            else:
                specs.append(CheckSpec(check_type="item_count", target_value=n, operator=single_op,
                                       explanation=f"Item count {single_op} {n} (fallback from target)"))
            return specs

    # ── EXTENDED PATTERNS ──────────────────────────────────────────────────

    # "'X' can't appear twice/N times in the same sentence/paragraph" pattern
    per_kw_limit = re.search(
        r"['\"]([^'\"]+)['\"]\s+(?:can'?t|cannot|must\s+not|should\s+not)\s+"
        r"(?:appear|occur|be\s+used|be\s+repeated)\s+"
        r"(?:more\s+than\s+)?(\w+|\d+)\s+(?:times?\s+)?(?:in\s+)?(?:the\s+same\s+|each\s+|per\s+)"
        r"(sentence|paragraph|line|step|item|bullet|section)",
        combined, re.IGNORECASE,
    )
    if per_kw_limit:
        kw = per_kw_limit.group(1).lower()
        count_raw = per_kw_limit.group(2).lower()
        unit = per_kw_limit.group(3).lower()
        max_count = _TEXT_NUMBERS.get(count_raw, None)
        if max_count is None and count_raw.isdigit():
            max_count = int(count_raw)
        if max_count is None:
            if count_raw in ("twice", "two"):
                max_count = 2
            elif count_raw in ("once", "one"):
                max_count = 1
            elif count_raw in ("thrice", "three"):
                max_count = 3
            else:
                max_count = 1
        specs.append(CheckSpec(
            check_type="per_item_count",
            target_value=max_count - 1,
            operator="lte",
            pattern=unit,
            keyword=kw,
            case_insensitive=True,
            explanation=f"'{kw}' must appear at most {max_count - 1} time(s) per {unit}",
        ))
        return specs

    # Per-item constraints: "each bullet/sentence/paragraph must contain/have ..."
    per_m = re.search(
        r"(?:each|every|per)\s+(bullet\s*point|point|item|step|sentence|paragraph|"
        r"section|line|stanza|verse|row|exchange|turn|speaker|character|person|"
        r"tweet|session|category|topic|tip|reason|example|way|idea|takeaway)\b",
        combined, re.IGNORECASE,
    )
    if per_m:
        unit = per_m.group(1).strip().lower()
        sub_check = "word_count"
        sub_target = None
        sub_op = "eq"

        # Check for range first (e.g. "2-4 sentences", "between 2 and 4 sentences")
        for sub_unit, sub_ct in [("word", "word_count"), ("sentence", "sentence_count"),
                                  ("character", "character_count"), ("line", "line_count")]:
            range_bounds = _detect_range(combined, sub_unit)
            if range_bounds:
                sub_check = sub_ct
                for val, bound_op in range_bounds:
                    specs.append(CheckSpec(
                        check_type="per_item_count", target_value=val,
                        operator=bound_op, pattern=unit, keyword=sub_ct,
                        explanation=f"Each {unit}: {sub_ct} {bound_op} {val} (range)",
                    ))
                return specs

        # "not exceeding N" / "at most N" / "under N" for per-item
        wm = re.search(r"(\d+)\s*words?\b", combined, re.IGNORECASE)
        if wm:
            sub_check = "word_count"
            sub_target = int(wm.group(1))
            sub_op = _detect_operator(combined)
        sm = re.search(r"(\d+)\s*sentences?\b", combined, re.IGNORECASE)
        if sm:
            sub_check = "sentence_count"
            sub_target = int(sm.group(1))
            sub_op = _detect_operator(combined)
        km = re.search(r"(?:include|use|mention|contain)\s+['\"]([^'\"]+)['\"]", combined, re.IGNORECASE)
        if km:
            sub_check = "keyword_count"
            sub_target = 1
            sub_op = "gte"
            specs.append(CheckSpec(
                check_type="per_item_count", target_value=sub_target,
                operator=sub_op, pattern=unit, keyword=km.group(1).lower(),
                case_insensitive=True,
                explanation=f"Each {unit} must include '{km.group(1)}'",
            ))
            return specs
        if sub_target is not None:
            specs.append(CheckSpec(
                check_type="per_item_count", target_value=sub_target,
                operator=sub_op, pattern=unit, keyword=sub_check,
                explanation=f"Each {unit}: {sub_check} {sub_op} {sub_target}",
            ))
            return specs

    # Hidden word (acrostic)
    hidden_m = re.search(r"(?:hidden|acrostic|spell(?:s|ing)?)\s+(?:word|name|message)?\s*['\"]([^'\"]+)['\"]",
                         combined, re.IGNORECASE)
    if hidden_m:
        specs.append(CheckSpec(
            check_type="hidden_word", keyword=hidden_m.group(1).lower(),
            pattern="first_letter",
            explanation=f"Hidden word '{hidden_m.group(1)}' via first letters",
        ))
        return specs

    # Alphabetical order
    if re.search(r"(?:alphabetical(?:ly)?\s+(?:order|sort)|sorted?\s+alphabetical(?:ly)?)", combined, re.IGNORECASE):
        unit_m = re.search(r"(items?|bullets?|points?|steps?|lines?|rows?|tools?|names?|entries?)", combined, re.IGNORECASE)
        unit = unit_m.group(1).rstrip("s") if unit_m else "item"
        specs.append(CheckSpec(
            check_type="alphabetical_order", pattern=unit,
            explanation=f"Items in alphabetical order (by {unit})",
        ))
        return specs

    # JSON key count
    if re.search(r"(?:json|object)\s+(?:\w+\s+)*?(\d+)\s*(?:keys?|properties|fields?)", combined, re.IGNORECASE):
        n_m = re.search(r"(\d+)\s*(?:keys?|properties|fields?)", combined, re.IGNORECASE)
        if n_m:
            n = int(n_m.group(1))
            specs.append(CheckSpec(
                check_type="json_key_count", target_value=n,
                operator=_detect_operator(combined),
                explanation=f"JSON must have {n} top-level keys",
            ))
            return specs

    # No repeated words / word forms
    if re.search(r"(?:no|don'?t|do\s+not|without|avoid)\s+(?:repeat(?:ed|ing)?|reuse[d]?|duplicate[d]?)\s+(?:any\s+)?(?:word|content)\s*(?:form)?s?",
                 combined, re.IGNORECASE):
        if re.search(r"\bword\s+forms?\b", combined, re.IGNORECASE):
            return specs
        strict = bool(re.search(r"\bany\s+word", combined, re.IGNORECASE))
        specs.append(CheckSpec(
            check_type="no_repeat_words",
            pattern="strict" if strict else None,
            explanation="ALL words (including function words) must not repeat" if strict
                        else "No content words may be repeated",
        ))
        return specs

    # ── Punctuation whitelist: "no punctuation other than X and Y" ──────
    multi_kw_m = re.findall(r"['\"]([^'\"]+)['\"]", combined)
    whitelist_m = re.search(
        r"no\s+(?:punctuation|characters?|symbols?)\s+"
        r"(?:other\s+than|except|besides|apart\s+from)",
        combined, re.IGNORECASE,
    )
    if whitelist_m and multi_kw_m:
        allowed = "".join(k for k in multi_kw_m if len(k) <= 2)
        if not allowed:
            allowed = ",."
        specs.append(CheckSpec(
            check_type="punctuation_whitelist", keyword=allowed,
            explanation=f"Only these punctuation chars allowed: {allowed}",
        ))
        return specs

    # ── Multiple keywords — with positive override & dedup ───────────────
    if len(multi_kw_m) >= 2 and c.verifiable_type == VerifiableType.KEYWORDS_LEXICAL:
        unique_kws = list(dict.fromkeys(multi_kw_m))

        # Fix 3: if the same keyword appears multiple times, treat as keyword_count
        if len(unique_kws) == 1:
            kw = unique_kws[0]
            count = _extract_text_number(combined)
            op = _detect_operator(combined)
            specs.append(CheckSpec(
                check_type="keyword_count", keyword=kw.lower(),
                target_value=count or 1, operator=op, case_insensitive=True,
                explanation=f"'{kw}' must appear {op} {count or 1} times",
            ))
            return specs

        # Fix 2A: positive override — "use X at least N times" is NEVER forbidden
        is_positive = bool(re.search(
            r"(?:use|include|contain|repeat|mention)\b.*"
            r"(?:at\s+least|exactly|precisely|\d+\s*times?)",
            combined, re.IGNORECASE,
        ))

        is_negation = False
        if not is_positive:
            is_negation = bool(re.search(
                r"(?:don'?t|do\s+not|must\s+not|may\s+not|never|"
                r"without|exclud|avoid|forbid|none\s+of)",
                combined, re.IGNORECASE,
            ))

        if is_negation:
            for kw in unique_kws:
                specs.append(CheckSpec(
                    check_type="forbidden_word", keyword=kw.lower(),
                    target_value=0, operator="eq", case_insensitive=True,
                    explanation=f"Word/phrase '{kw}' must NOT appear (negation detected)",
                ))
            return specs
        else:
            count = _extract_text_number(combined) or 1
            op = _detect_operator(combined)
            kw_list = ",".join(k.lower() for k in unique_kws)
            specs.append(CheckSpec(
                check_type="multi_keyword_count", keyword=kw_list,
                target_value=count, operator=op, case_insensitive=True,
                explanation=f"All keywords must appear: {kw_list}",
            ))
            return specs

    return specs


def _augment_specs(c: Constraint, specs: list[CheckSpec]) -> list[CheckSpec]:
    """Post-process check specs to add compound/per-item specs that _preclassify
    missed due to early returns.  _preclassify often emits a single count spec
    (e.g. item_count or word_count) and returns before reaching the per-item
    section.  This function detects those cases and adds the missing per_item_count."""
    if not specs:
        return specs

    existing_types = {s.check_type for s in specs}
    if "per_item_count" in existing_types:
        return specs

    combined = (c.text + " " + (c.measurable_target or "")).lower()

    per_item_unit: str | None = None
    sub_check: str | None = None
    sub_target: int | None = None
    sub_op = "eq"

    # --- Pattern A: Explicit "each / every / per <unit>" -----------------------
    per_m = re.search(
        r"(?:each|every|per)\s+(bullet\s*point|point|item|step|sentence|paragraph|"
        r"section|line|stanza|verse|row|exchange|turn|speaker|character|person|"
        r"tweet|session|category|topic|tip|reason|example|way|idea|takeaway|"
        r"summary|response|answer|entry|scene|chapter|part|tool|feature|element)\b",
        combined, re.IGNORECASE,
    )
    if per_m:
        per_item_unit = per_m.group(1).strip().lower()

    # --- Pattern B: Implicit "N <units> of/with M <sub-units>" -----------------
    if not per_item_unit:
        compound_m = re.search(
            r"(?:\d+|three|four|five|six|seven|eight|nine|ten)\s+"
            r"(bullet\s*points?|points?|items?|steps?|tips?|reasons?|examples?|"
            r"ways?|ideas?|takeaways?|sessions?|exchanges?|turns?|tweets?|paragraphs?|"
            r"stanzas?|categories?|summaries|summari?y?)\s+"
            r"(?:of|with|containing|having)\s+"
            r"(?:(?:exactly|at\s+least|at\s+most|no\s+more\s+than|around|about|approximately)\s+)?"
            r"(\d+)\s+(words?|sentences?|characters?|lines?)",
            combined, re.IGNORECASE,
        )
        if compound_m:
            raw_unit = compound_m.group(1).strip().lower()
            per_item_unit = re.sub(r"s$", "", raw_unit)
            per_item_unit = re.sub(r"bullet\s*point", "bullet point", per_item_unit)
            sub_target = int(compound_m.group(2))
            sub_unit = compound_m.group(3).lower().rstrip("s")
            sub_check_map = {"word": "word_count", "sentence": "sentence_count",
                             "character": "character_count", "line": "line_count"}
            sub_check = sub_check_map.get(sub_unit, "word_count")
            sub_op = _detect_operator(combined)

    # --- Pattern C: "N <units>, M <sub-units> each" or "(M words each)" -------
    if not per_item_unit:
        paren_m = re.search(
            r"\d+\s+(bullet\s*points?|points?|items?|steps?|tips?|reasons?|examples?|"
            r"paragraphs?|stanzas?|sessions?|exchanges?)\s*"
            r"[\(,]\s*(?:(?:exactly|at\s+least|at\s+most)\s+)?(\d+)\s+"
            r"(words?|sentences?|characters?|lines?)\s+each",
            combined, re.IGNORECASE,
        )
        if paren_m:
            raw_unit = paren_m.group(1).strip().lower()
            per_item_unit = re.sub(r"s$", "", raw_unit)
            sub_target = int(paren_m.group(2))
            sub_unit = paren_m.group(3).lower().rstrip("s")
            sub_check_map = {"word": "word_count", "sentence": "sentence_count",
                             "character": "character_count", "line": "line_count"}
            sub_check = sub_check_map.get(sub_unit, "word_count")
            sub_op = _detect_operator(combined)

    if not per_item_unit:
        return specs

    # Resolve sub-check / sub-target from text if not already set by compound match
    if sub_target is None:
        sub_patterns = [
            (r"(\d+)\s*words?\b", "word_count"),
            (r"(\d+)\s*sentences?\b", "sentence_count"),
            (r"(\d+)\s*characters?\b", "character_count"),
            (r"(\d+)\s*lines?\b", "line_count"),
            (r"(\d+)\s*(?:bullet\s*)?(?:points?|items?|elements?)\b", "item_count"),
        ]
        for pat, check_name in sub_patterns:
            sm = re.search(pat, combined, re.IGNORECASE)
            if sm:
                sub_check = check_name
                sub_target = int(sm.group(1))
                sub_op = _detect_operator(combined)

    if sub_target is None or sub_check is None:
        return specs

    specs.append(CheckSpec(
        check_type="per_item_count", target_value=sub_target,
        operator=sub_op, pattern=per_item_unit, keyword=sub_check,
        explanation=f"Each {per_item_unit}: {sub_check} {sub_op} {sub_target}",
    ))

    # Dedup: per_item_count(keyword=word_count) supersedes a standalone word_count
    per_sub_checks = {s.keyword for s in specs
                      if s.check_type == "per_item_count" and s.keyword}
    specs = [s for s in specs
             if s.check_type not in per_sub_checks or s.check_type == "per_item_count"]

    return specs


# ═══════════════════════════════════════════════════════════════════════════════
# Python code description for each check type (shown in UI)
# ═══════════════════════════════════════════════════════════════════════════════

_CODE_DESCRIPTIONS: dict[str, str] = {
    "word_count": "len(strip_markdown(text).split())  # ±5% margin for 'eq'",
    "sentence_count": "len([s for s in re.split(r'[.!?]+', text) if s.strip()])",
    "paragraph_count": "len([p for p in re.split(r'\\n\\s*\\n', text) if p.strip()])",
    "line_count": "len([l for l in text.splitlines() if l.strip()])",
    "character_count": "len(text.strip())",
    "section_count": "len(re.findall(r'^#{1,6}\\s+', text, re.M))",
    "item_count": "max(bullets, numbered_items, table_rows, csv_rows, dialogue_turns, json_items, sections)",
    "table_row_count": "parse_markdown_table(text) → len(data_rows)",
    "table_column_count": "parse_markdown_table(text) → len(headers)",
    "table_cell_max_words": "max(len(cell.split()) for cell in all_cells)",
    "keyword_count": "len(re.findall(r'\\bKEYWORD\\b', text, re.I))",
    "forbidden_word": "len(re.findall(r'\\bWORD\\b', text, re.I)) == 0",
    "forbidden_letter": "text.lower().count(LETTER) == 0  # JSON-aware",
    "starting_letter": "all(s[0].lower() == LETTER for s in sentences)",
    "ending_pattern": "all(s ends with PATTERN for s in sentences)",
    "phrase_position": "text.strip().startswith/endswith(PHRASE)",
    "json_valid": "json.loads(text)  # real parser, not regex",
    "csv_valid": "csv.Sniffer().sniff(text)  # real parser",
    "csv_column_names": "csv.reader(header_row) → compare to expected column names (case-insensitive)",
    "xml_valid": "xml.etree.ElementTree.fromstring(text)  # real parser",
    "format_check": "detect_table/list/dialogue/json/csv  # heuristic parsers",
    "per_item_count": "for unit in split_by(UNIT): run_check(sub_check, unit)",
    "hidden_word": "first-letters of sentences/paragraphs spell KEYWORD",
    "json_key_count": "len(json.loads(text).keys())  # top-level key count",
    "json_key_order": "list(json.loads(text).keys()) == expected_order",
    "alphabetical_order": "first_words(items) == sorted(first_words(items))",
    "no_repeat_words": "all(count == 1 for word in content_words)",
    "multi_keyword_count": "all(count(kw) op target for kw in keywords)",
    "punctuation_whitelist": "all(ch in ALLOWED for ch in text if not ch.isalnum())",
}


def _get_code_description(spec: CheckSpec) -> str:
    """Return a Python-code-like description of what the check does."""
    ct = spec.check_type.lower()
    base = _CODE_DESCRIPTIONS.get(ct, f"# Unknown check: {ct}")
    if ct in ("keyword_count", "forbidden_word") and spec.keyword:
        base = base.replace("KEYWORD", spec.keyword).replace("WORD", spec.keyword)
    elif ct == "forbidden_letter" and spec.keyword:
        base = base.replace("LETTER", spec.keyword)
    elif ct == "starting_letter" and spec.keyword:
        base = base.replace("LETTER", spec.keyword)
    elif ct == "ending_pattern" and spec.keyword:
        base = base.replace("PATTERN", spec.keyword)
    elif ct == "phrase_position" and spec.keyword:
        base = base.replace("PHRASE", spec.keyword)
    return base


def _compute_confidence(result: ProgrammaticResult, spec: CheckSpec, text: str) -> float:
    """Compute a confidence score (0.0-1.0) for a programmatic check result.
    Low confidence indicates the result may be wrong and should be escalated."""
    conf = 1.0
    ct = spec.check_type.lower()
    text_len = len(text.strip())

    count_types = {"word_count", "sentence_count", "paragraph_count", "line_count",
                   "character_count", "section_count", "item_count",
                   "table_row_count", "table_column_count", "json_key_count"}

    if ct in count_types and result.actual_value is not None:
        if result.actual_value == 0 and text_len > 100:
            conf = min(conf, 0.2)
        elif ct == "word_count" and text_len > 50:
            naive_words = len(text.split())
            if result.actual_value > 0 and naive_words > 0:
                ratio = result.actual_value / naive_words
                if ratio < 0.3 or ratio > 3.0:
                    conf = min(conf, 0.3)

    if ct == "per_item_count":
        if result.actual_value is not None and result.actual_value == 0:
            conf = min(conf, 0.25)

    if ct == "format_check" and not result.passed and text_len > 200:
        conf = min(conf, 0.7)

    return conf


# ═══════════════════════════════════════════════════════════════════════════════
# The big dispatcher: 20 check types
# ═══════════════════════════════════════════════════════════════════════════════

def _run_programmatic_check(spec: CheckSpec, text: str) -> ProgrammaticResult:
    """Execute a single programmatic check against the given text."""
    ct = spec.check_type.lower()
    target = spec.target_value if spec.target_value is not None else 0

    if ct == "word_count":
        actual = _count_words(text)
        passed, note = _compare_with_margin(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} words",
            evidence=f"Counted {actual} words (markdown-stripped). {note}",
        )

    if ct == "sentence_count":
        actual = _count_sentences(text)
        passed = _compare(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} sentences",
            evidence=f"Counted {actual} sentences",
        )

    if ct == "item_count":
        fh = (spec.format_hint or "").lower()
        text = _strip_code_fences(text)
        stripped = text.strip()

        if fh == "json" or (not fh and (stripped.startswith("{") or stripped.startswith("["))):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    actual = len(parsed)
                    passed = _compare(actual, target, spec.operator)
                    return ProgrammaticResult(
                        passed=passed, actual_value=actual,
                        expected=f"{spec.operator} {target} items",
                        evidence=f"JSON array: {actual} elements (format: {fh or 'auto-detected'})",
                    )
                if isinstance(parsed, dict):
                    actual = len(parsed)
                    passed = _compare(actual, target, spec.operator)
                    return ProgrammaticResult(
                        passed=passed, actual_value=actual,
                        expected=f"{spec.operator} {target} items",
                        evidence=f"JSON object: {actual} top-level keys (format: {fh or 'auto-detected'})",
                    )
            except (json.JSONDecodeError, ValueError):
                if fh == "json":
                    return ProgrammaticResult(
                        passed=False, actual_value=0,
                        expected=f"{spec.operator} {target} items",
                        evidence="Format hint is JSON but could not parse as JSON",
                    )

        if fh == "csv":
            csv_r = _count_csv_data_rows(text)
            if csv_r > 0:
                actual = csv_r
                passed = _compare(actual, target, spec.operator)
                return ProgrammaticResult(
                    passed=passed, actual_value=actual,
                    expected=f"{spec.operator} {target} items",
                    evidence=f"CSV data rows: {actual} (format: csv)",
                )

        if fh and fh.startswith("table"):
            _, trows = _parse_markdown_table(text)
            if trows:
                actual = len(trows)
                passed = _compare(actual, target, spec.operator)
                return ProgrammaticResult(
                    passed=passed, actual_value=actual,
                    expected=f"{spec.operator} {target} items",
                    evidence=f"Table data rows: {actual} (format: {fh})",
                )

        if fh == "dialogue":
            dlg = len(_split_by_speaker(text))
            if dlg > 0:
                actual = dlg
                passed = _compare(actual, target, spec.operator)
                return ProgrammaticResult(
                    passed=passed, actual_value=actual,
                    expected=f"{spec.operator} {target} items",
                    evidence=f"Dialogue turns: {actual} (format: dialogue)",
                )

        actual = _count_items(text)
        passed = _compare(actual, target, spec.operator)
        bullets = len(re.findall(r"^[\s]*[-*•]\s", text, re.MULTILINE))
        numbered = len(re.findall(r"^[\s]*\d+[.)]\s", text, re.MULTILINE))
        _, trows = _parse_markdown_table(text)
        csv_r = _count_csv_data_rows(text)
        dlg = len(_split_by_speaker(text))
        jsn = _count_json_array_elements(text)
        secs = len(_split_by_section(text))
        parts = [f"bullets={bullets}", f"numbered={numbered}",
                 f"table_rows={len(trows)}"]
        if csv_r:
            parts.append(f"csv_rows={csv_r}")
        if dlg:
            parts.append(f"dialogue_turns={dlg}")
        if jsn:
            parts.append(f"json_items={jsn}")
        if secs:
            parts.append(f"sections={secs}")
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} items",
            evidence=f"{', '.join(parts)} → best={actual} (no format hint)",
        )

    if ct == "paragraph_count":
        actual = _count_paragraphs(text)
        passed = _compare(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} paragraphs",
            evidence=f"Counted {actual} paragraphs (split on blank lines)",
        )

    if ct == "line_count":
        actual = _count_lines(text)
        passed = _compare(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} lines",
            evidence=f"Counted {actual} non-empty lines",
        )

    if ct == "character_count":
        actual = _count_characters(text, include_spaces=True)
        passed = _compare(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} characters",
            evidence=f"Counted {actual} characters (including spaces)",
        )

    if ct == "section_count":
        actual = _count_sections(text)
        passed = _compare(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} sections",
            evidence=f"Found {actual} markdown headings (# to ######)",
        )

    if ct in ("keyword_count", "forbidden_word"):
        kw = spec.keyword or ""
        flags = re.IGNORECASE if spec.case_insensitive else 0
        pattern = r"\b" + re.escape(kw) + r"\b"
        matches = list(re.finditer(pattern, text, flags))
        actual = len(matches)
        positions = [m.start() for m in matches]
        passed = _compare(actual, target, spec.operator)
        evidence = f"Found '{kw}' {actual} time(s)"
        if positions:
            evidence += f" at positions {positions[:5]}"
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} occurrences of '{kw}'",
            evidence=evidence, match_positions=positions[:10],
        )

    if ct == "forbidden_letter":
        letter = (spec.keyword or "").lower()
        check_text = text
        is_json = _detect_json(text)
        if is_json:
            check_text = _extract_json_values(text)
        actual = check_text.lower().count(letter)
        passed = actual == 0
        source = "JSON values only" if is_json else "full text"
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"0 occurrences of letter '{letter}'",
            evidence=f"Found letter '{letter}' {actual} time(s) (checked {source})",
        )

    if ct == "starting_letter":
        letter = (spec.keyword or "").lower()
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        bad = [s for s in sentences if not s.lower().startswith(letter)]
        actual = len(sentences) - len(bad)
        passed = len(bad) == 0 and len(sentences) > 0
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"All {len(sentences)} sentences start with '{letter}'",
            evidence=f"{actual}/{len(sentences)} sentences start with '{letter}'. "
                     f"{'All pass' if passed else f'{len(bad)} fail: ' + '; '.join(s[:40] for s in bad[:3])}",
        )

    if ct == "ending_pattern":
        kw = (spec.keyword or "").lower()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if not sentences:
            sentences = [text.strip()]
        bad = []
        for s in sentences:
            last_word = re.findall(r"\b\w+\b", s)
            if last_word:
                if not last_word[-1].lower().endswith(kw):
                    bad.append(s)
            else:
                bad.append(s)
        actual = len(sentences) - len(bad)
        passed = len(bad) == 0 and len(sentences) > 0
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"All sentences end matching '{kw}'",
            evidence=f"{actual}/{len(sentences)} match. "
                     f"{'All pass' if passed else f'{len(bad)} fail'}",
        )

    if ct == "phrase_position":
        phrase = (spec.keyword or "").strip()
        position = (spec.pattern or "end").lower()
        normalized_text = text.strip()
        normalized_phrase = phrase.lower()
        if position == "start":
            passed = normalized_text.lower().startswith(normalized_phrase)
            evidence = f"Response {'starts' if passed else 'does NOT start'} with '{phrase}'"
        else:
            cleaned = re.sub(r"[.!?\s]+$", "", normalized_text).lower()
            passed = cleaned.endswith(normalized_phrase.rstrip(".!? "))
            evidence = f"Response {'ends' if passed else 'does NOT end'} with '{phrase}'"
        return ProgrammaticResult(
            passed=passed, actual_value=1 if passed else 0,
            expected=f"Response {position}s with '{phrase}'",
            evidence=evidence,
        )

    if ct == "table_row_count":
        _, rows = _parse_markdown_table(text)
        source = "markdown"
        if not rows:
            _, rows = _parse_html_table(text)
            source = "HTML"
        if not rows:
            _, rows = _parse_plain_text_table(text)
            source = "plain text"
        actual = len(rows)
        passed = _compare(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} table data rows",
            evidence=f"Found {actual} data rows in {source} table (excluding header/separator)",
        )

    if ct == "table_column_count":
        headers, _ = _parse_markdown_table(text)
        source = "markdown"
        if not headers:
            headers, _ = _parse_html_table(text)
            source = "HTML"
        if not headers:
            headers, _ = _parse_plain_text_table(text)
            source = "plain text"
        actual = len(headers) if headers else 0
        passed = _compare(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} columns",
            evidence=f"Found {actual} columns in {source} table. Headers: {headers[:6]}",
        )

    if ct == "table_cell_max_words":
        _, rows = _parse_markdown_table(text)
        source = "markdown"
        if not rows:
            _, rows = _parse_html_table(text)
            source = "HTML"
        if not rows:
            _, rows = _parse_plain_text_table(text)
            source = "plain text"
        max_found = 0
        violations = 0
        for row in rows:
            for cell in row:
                wc = len(cell.split())
                max_found = max(max_found, wc)
                if not _compare(wc, target, spec.operator):
                    violations += 1
        passed = violations == 0 and len(rows) > 0
        total_cells = sum(len(r) for r in rows)
        return ProgrammaticResult(
            passed=passed, actual_value=max_found,
            expected=f"Every cell {spec.operator} {target} words",
            evidence=f"{violations} violations out of {total_cells} cells ({source} table). Max words: {max_found}",
        )

    if ct == "json_valid":
        text = _strip_code_fences(text)
        data, source = _extract_json(text)
        passed = data is not None
        evidence = f"JSON {'parsed successfully' if passed else 'parse FAILED'}"
        if passed:
            if isinstance(data, dict):
                evidence += f" (object with {len(data)} keys from {source})"
            elif isinstance(data, list):
                evidence += f" (array with {len(data)} items from {source})"
        return ProgrammaticResult(
            passed=passed, actual_value=1 if passed else 0,
            expected="Valid JSON structure",
            evidence=evidence,
        )

    if ct == "csv_valid":
        text = _strip_code_fences(text)
        passed = _detect_csv(text)
        lines = [l for l in text.strip().splitlines() if l.strip()]
        col_count = 0
        if passed and lines:
            col_count = lines[0].count(",") + 1
        return ProgrammaticResult(
            passed=passed, actual_value=1 if passed else 0,
            expected="Valid CSV structure",
            evidence=f"CSV {'detected' if passed else 'NOT detected'}: "
                     f"{len(lines)} lines, {col_count} columns",
        )

    if ct == "csv_column_names":
        expected_names = [n.strip().lower()
                          for n in (spec.keyword or "").split(",") if n.strip()]
        lines = [l for l in text.strip().splitlines() if l.strip()]
        if not lines or not expected_names:
            return ProgrammaticResult(
                passed=False, actual_value=0,
                expected=f"CSV columns: {', '.join(expected_names)}",
                evidence="No CSV content or no expected column names",
            )
        try:
            reader = csv.reader(io.StringIO(lines[0]))
            header = [h.strip().lower() for h in next(reader)]
        except Exception:
            header = [h.strip().lower() for h in lines[0].split(",")]
        # Exact column name matching (not substring)
        matched = sum(1 for exp in expected_names if exp in header)
        # Also check that the header columns match expected in order and count
        exact_match = (header == expected_names)
        # Flexible: all expected names present as exact entries in header
        passed = matched == len(expected_names)
        return ProgrammaticResult(
            passed=passed, actual_value=matched,
            expected=f"CSV columns: {', '.join(expected_names)}",
            evidence=f"Header: {header}; matched {matched}/{len(expected_names)}; exact_order={'yes' if exact_match else 'no'}",
        )

    if ct == "xml_valid":
        passed = _detect_xml(text)
        return ProgrammaticResult(
            passed=passed, actual_value=1 if passed else 0,
            expected="Valid XML structure",
            evidence=f"XML {'parsed successfully' if passed else 'parse FAILED'}",
        )

    if ct == "yaml_valid":
        stripped = _strip_code_fences(text)
        try:
            data = yaml.safe_load(stripped)
            if data is None or isinstance(data, str):
                return ProgrammaticResult(
                    passed=False, actual_value=0,
                    expected="Valid YAML structure",
                    evidence="YAML parsed but result is plain text, not structured data",
                )
            if isinstance(data, dict):
                evidence = f"YAML parsed successfully (mapping with {len(data)} keys)"
            elif isinstance(data, list):
                evidence = f"YAML parsed successfully (sequence with {len(data)} items)"
            else:
                evidence = f"YAML parsed successfully (type: {type(data).__name__})"
            return ProgrammaticResult(
                passed=True, actual_value=1,
                expected="Valid YAML structure",
                evidence=evidence,
            )
        except yaml.YAMLError as e:
            return ProgrammaticResult(
                passed=False, actual_value=0,
                expected="Valid YAML structure",
                evidence=f"YAML parse FAILED: {str(e)[:200]}",
            )

    if ct == "format_check":
        pattern = spec.pattern or ""
        ft = (spec.keyword or "").lower()

        if "json" in ft:
            p = _detect_json(text)
            return ProgrammaticResult(passed=p, actual_value=1 if p else 0,
                                      expected="JSON format", evidence=f"JSON detected: {p}")
        if "csv" in ft:
            p = _detect_csv(text)
            return ProgrammaticResult(passed=p, actual_value=1 if p else 0,
                                      expected="CSV format", evidence=f"CSV detected: {p}")
        if "xml" in ft:
            p = _detect_xml(text)
            return ProgrammaticResult(passed=p, actual_value=1 if p else 0,
                                      expected="XML format", evidence=f"XML detected: {p}")
        if "yaml" in ft:
            stripped = _strip_code_fences(text)
            try:
                data = yaml.safe_load(stripped)
                p = data is not None and not isinstance(data, str)
            except yaml.YAMLError:
                p = False
            return ProgrammaticResult(passed=p, actual_value=1 if p else 0,
                                      expected="YAML format", evidence=f"YAML detected: {p}")
        if "table" in ft:
            p = _detect_table(text)
            return ProgrammaticResult(passed=p, actual_value=1 if p else 0,
                                      expected="Table format", evidence=f"Table detected: {p}")
        if "list" in ft or "bullet" in ft:
            p = _detect_list(text)
            return ProgrammaticResult(passed=p, actual_value=1 if p else 0,
                                      expected="List format", evidence=f"List detected: {p}")
        if "dialogue" in ft or "conversation" in ft:
            p = _detect_dialogue(text)
            return ProgrammaticResult(passed=p, actual_value=1 if p else 0,
                                      expected="Dialogue format", evidence=f"Dialogue detected: {p}")
        if "poetry" in ft or "poem" in ft or "verse" in ft:
            stanzas = _split_by_stanza(text)
            has_short_lines = False
            for stanza in stanzas:
                lines = [l for l in stanza.splitlines() if l.strip()]
                if len(lines) >= 2 and all(len(l.split()) <= 15 for l in lines):
                    has_short_lines = True
                    break
            p = len(stanzas) >= 1 and has_short_lines
            evidence = f"Found {len(stanzas)} stanza(s); short-line verse structure: {has_short_lines}"
            return ProgrammaticResult(passed=p, actual_value=len(stanzas),
                                      expected="Poetry format", evidence=evidence)

        if not pattern:
            return ProgrammaticResult(passed=False, evidence="No format pattern or keyword provided")
        try:
            matches = re.findall(pattern, text, re.MULTILINE | re.IGNORECASE)
            actual = len(matches)
            passed = _compare(actual, target if target else 1, spec.operator)
            return ProgrammaticResult(
                passed=passed, actual_value=actual,
                expected=f"{spec.operator} {target or 1} format matches",
                evidence=f"Pattern '{pattern}' matched {actual} time(s)",
            )
        except re.error as e:
            return ProgrammaticResult(passed=False, evidence=f"Invalid regex: {e}")

    # ── Extended check types ────────────────────────────────────────────
    if ct == "per_item_count":
        unit = (spec.pattern or "paragraph").lower()
        sub_check = (spec.keyword or "word_count").lower()
        items = _split_by_unit(text, unit, format_hint=spec.format_hint)
        if not items:
            return ProgrammaticResult(
                passed=False, actual_value=0,
                expected=f"per-{unit} {sub_check} {spec.operator} {target}",
                evidence=f"Could not split by '{unit}' — got 0 items",
            )

        known_check_types = {
            "word_count", "sentence_count", "paragraph_count", "line_count",
            "character_count", "item_count", "section_count", "keyword_count",
            "forbidden_word", "format_check",
        }
        is_keyword_sub = sub_check not in known_check_types

        failures = []
        for idx, item in enumerate(items):
            if is_keyword_sub:
                sub_spec = CheckSpec(
                    check_type="keyword_count", target_value=target,
                    operator=spec.operator, keyword=sub_check,
                    case_insensitive=spec.case_insensitive if spec.case_insensitive else True,
                )
            else:
                sub_spec = CheckSpec(
                    check_type=sub_check, target_value=target,
                    operator=spec.operator, keyword=spec.keyword,
                    case_insensitive=spec.case_insensitive,
                )
            res = _run_programmatic_check(sub_spec, item)
            if not res.passed:
                failures.append(f"#{idx+1}: {res.evidence}")
        passed = len(failures) == 0
        return ProgrammaticResult(
            passed=passed, actual_value=len(items) - len(failures),
            expected=f"All {len(items)} {unit}s: {sub_check} {spec.operator} {target}",
            evidence=f"{len(items) - len(failures)}/{len(items)} pass. "
                     + ("; ".join(failures[:3]) if failures else "All pass"),
        )

    if ct == "hidden_word":
        kw = (spec.keyword or "").lower()
        if not kw:
            return ProgrammaticResult(passed=False, evidence="No hidden word specified")
        found = []
        if spec.pattern == "first_letter":
            units = _split_by_unit(text, "paragraph")
            word = "".join(u[0].lower() if u else "" for u in units)
            if kw in word:
                found.append(f"first-letter-of-paragraphs: {word}")
        if not found:
            sentences = _split_by_sentence(text)
            word = "".join(s[0].lower() if s else "" for s in sentences)
            if kw in word:
                found.append(f"first-letter-of-sentences: {word}")
        if not found:
            words = text.split()
            word = "".join(w[0].lower() if w else "" for w in words)
            if kw in word:
                found.append(f"first-letter-of-words: {word[:80]}")
        passed = len(found) > 0
        return ProgrammaticResult(
            passed=passed, actual_value=1 if passed else 0,
            expected=f"Hidden word '{kw}' via acrostic/first-letters",
            evidence="; ".join(found) if found else f"Hidden word '{kw}' NOT found in any acrostic pattern",
        )

    if ct == "json_key_count":
        text = _strip_code_fences(text)
        data, _ = _extract_json(text)
        if data is None:
            return ProgrammaticResult(passed=False, actual_value=0,
                                      expected=f"JSON with {spec.operator} {target} keys",
                                      evidence="No valid JSON found")
        if isinstance(data, dict):
            actual = len(data)
        elif isinstance(data, list):
            actual = len(data)
        else:
            actual = 0
        passed = _compare(actual, target, spec.operator)
        return ProgrammaticResult(
            passed=passed, actual_value=actual,
            expected=f"{spec.operator} {target} JSON keys/items",
            evidence=f"JSON has {actual} top-level keys/items",
        )

    if ct == "json_key_order":
        kw = (spec.keyword or "")
        expected_keys = [k.strip().lower() for k in kw.split(",") if k.strip()]
        data, _ = _extract_json(text)
        if data is None or not isinstance(data, dict):
            return ProgrammaticResult(passed=False, evidence="No valid JSON object found")
        actual_keys = [k.lower() for k in data.keys()]
        if expected_keys:
            passed = actual_keys[:len(expected_keys)] == expected_keys
            evidence = f"Expected order: {expected_keys}, got: {actual_keys[:len(expected_keys)+2]}"
        else:
            passed = actual_keys == sorted(actual_keys)
            evidence = f"Keys: {actual_keys}"
        return ProgrammaticResult(
            passed=passed, actual_value=len(actual_keys),
            expected=f"JSON keys in order: {expected_keys or 'alphabetical'}",
            evidence=evidence,
        )

    if ct == "alphabetical_order":
        stripped_text = _strip_code_fences(text)
        key_name = (spec.pattern or "item").lower()
        # JSON array detection
        try:
            parsed = json.loads(stripped_text.strip())
            if isinstance(parsed, list) and parsed and all(isinstance(x, dict) for x in parsed):
                values = [str(obj.get(key_name, "")).lower() for obj in parsed]
                passed = values == sorted(values)
                bad = [f"#{i}: '{values[i-1]}' > '{values[i]}'"
                       for i in range(1, len(values)) if values[i] < values[i-1]]
                return ProgrammaticResult(
                    passed=passed, actual_value=len(values),
                    expected=f"{len(values)} items alphabetically by '{key_name}'",
                    evidence="In order" if passed else f"Out of order: {'; '.join(bad[:3])}",
                )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
        unit = key_name if key_name != "name" else "item"
        items_text = _split_by_unit(stripped_text, unit)
        clean_items = []
        for item in items_text:
            s = re.sub(r"^\s*(?:\d+[.)]\s*|[-*•]\s*)", "", item).strip()
            clean_items.append(s.lower())
        if len(clean_items) < 2:
            return ProgrammaticResult(passed=False, evidence=f"Only {len(clean_items)} items found, need ≥2")
        first_words = [ci.split()[0] if ci.split() else "" for ci in clean_items]
        passed = first_words == sorted(first_words)
        bad = []
        for i in range(1, len(first_words)):
            if first_words[i] < first_words[i-1]:
                bad.append(f"#{i}: '{first_words[i-1]}' > '{first_words[i]}'")
        return ProgrammaticResult(
            passed=passed, actual_value=len(first_words),
            expected=f"{len(first_words)} items in alphabetical order",
            evidence=f"{'In order' if passed else 'Out of order: ' + '; '.join(bad[:3])}",
        )

    if ct == "no_repeat_words":
        words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
        seen: dict[str, int] = {}
        repeats: list[str] = []
        strict = (spec.pattern or "").lower() == "strict"
        stop_words: set[str] = set()
        if not strict:
            stop_words = {"the", "a", "an", "is", "in", "it", "of", "and", "to", "for",
                           "on", "at", "by", "or", "be", "as", "with", "that", "this",
                           "was", "are", "were", "been", "has", "have", "had", "do",
                           "does", "did", "but", "not", "from", "they", "he", "she",
                           "we", "you", "i", "my", "your", "his", "her", "its"}
        for w in words:
            if w in stop_words:
                continue
            if w in seen:
                if seen[w] == 1:
                    repeats.append(w)
                seen[w] += 1
            else:
                seen[w] = 1
        passed = len(repeats) == 0
        label = "No repeated words (strict)" if strict else "No repeated content words"
        return ProgrammaticResult(
            passed=passed, actual_value=len(repeats),
            expected=label,
            evidence=f"{'No repeats' if passed else f'{len(repeats)} repeated: ' + ', '.join(repeats[:10])}",
        )

    if ct == "multi_keyword_count":
        keywords_str = spec.keyword or ""
        keywords = [k.strip() for k in keywords_str.split(",") if k.strip()]
        if not keywords:
            return ProgrammaticResult(passed=False, evidence="No keywords specified")
        all_ok = True
        details = []
        for kw in keywords:
            flags = re.IGNORECASE if spec.case_insensitive else 0
            pattern = r"\b" + re.escape(kw) + r"\b"
            count = len(re.findall(pattern, text, flags))
            ok = _compare(count, target, spec.operator)
            if not ok:
                all_ok = False
            details.append(f"'{kw}'={count}")
        return ProgrammaticResult(
            passed=all_ok, actual_value=sum(1 for d in details if "=0" not in d),
            expected=f"All keywords {spec.operator} {target}: {keywords}",
            evidence="; ".join(details),
        )

    if ct == "case_check":
        mode = (spec.keyword or "").lower()
        alpha_chars = [ch for ch in text if ch.isalpha()]
        if not alpha_chars:
            return ProgrammaticResult(
                passed=True, actual_value=0,
                expected=f"Text in {mode}case",
                evidence="No alphabetic characters found",
            )
        if mode == "upper":
            passed = all(ch.isupper() for ch in alpha_chars)
            actual_desc = "ALL UPPERCASE" if passed else "mixed case"
        elif mode == "lower":
            passed = all(ch.islower() for ch in alpha_chars)
            actual_desc = "all lowercase" if passed else "mixed case"
        elif mode == "title":
            passed = text.istitle()
            actual_desc = "Title Case" if passed else "not Title Case"
        else:
            return ProgrammaticResult(
                passed=False, evidence=f"Unknown case mode: {mode}")
        sample = text[:100].replace("\n", " ")
        return ProgrammaticResult(
            passed=passed, actual_value=1 if passed else 0,
            expected=f"Text in {mode}case",
            evidence=f"Text is {actual_desc}. Sample: '{sample}...'",
        )

    if ct == "punctuation_whitelist":
        allowed_str = spec.keyword or ".!?,:;'\"()-"
        allowed = set(allowed_str)
        allowed.add(" ")
        allowed.add("\n")
        allowed.add("\t")
        violations = []
        for i, ch in enumerate(text):
            if ch.isalnum():
                continue
            if ch in allowed:
                continue
            violations.append((i, ch))
        passed = len(violations) == 0
        return ProgrammaticResult(
            passed=passed, actual_value=len(violations),
            expected=f"Only allowed punctuation: {allowed_str}",
            evidence=f"{'All OK' if passed else f'{len(violations)} violations: ' + ', '.join(repr(ch) for _, ch in violations[:5])}",
        )

    if ct == "semantic_only":
        return ProgrammaticResult(
            passed=False, actual_value=None,
            expected="Requires semantic evaluation",
            evidence="Constraint marked as semantic_only — cannot be checked programmatically",
        )

    return ProgrammaticResult(passed=False, evidence=f"Unknown check type: {ct}")


def _pct_to_likert(pct: float) -> int:
    if pct >= 100:
        return 5
    if pct >= 75:
        return 4
    if pct >= 50:
        return 3
    if pct > 0:
        return 2
    return 1


# ═══════════════════════════════════════════════════════════════════════════════
# Branch resolution — determine which branch the response followed
# ═══════════════════════════════════════════════════════════════════════════════

async def _resolve_branches(
    client: LLMClient,
    prompt_id: str,
    prompt_text: str,
    response_text: str,
    cg: ConstraintGraph,
    evaluable: list[Constraint],
) -> list[Constraint]:
    """Filter evaluable to only include the active branch per group.

    For each branch_group, calls the LLM to determine which branch condition
    the response actually followed, then removes branch nodes from non-selected
    branches. ACTION nodes are always kept.
    """
    from collections import defaultdict

    branch_nodes = [c for c in evaluable if c.node_type == NodeType.BRANCH]
    if not branch_nodes:
        return evaluable

    groups: dict[str, list[Constraint]] = defaultdict(list)
    for c in branch_nodes:
        groups[c.branch_group].append(c)

    # For each group, find the parent CONDITION node and build the branch info
    condition_map: dict[str, Constraint] = {
        c.id: c for c in cg.constraints if c.node_type == NodeType.CONDITION
    }

    bg_infos: list[dict] = []
    for group_name, nodes in groups.items():
        # Find parent condition by looking at CONDITIONS edges into these branch nodes
        parent_cond_text = "Unknown condition"
        for edge in cg.edges:
            if edge.type.value == "CONDITIONS" and edge.target in [n.id for n in nodes]:
                cond_node = condition_map.get(edge.source)
                if cond_node:
                    parent_cond_text = cond_node.text
                    break

        # Group branches by their branch_condition (distinct alternatives)
        cond_branches: dict[str, list[Constraint]] = defaultdict(list)
        for n in nodes:
            cond_branches[n.branch_condition].append(n)

        if len(cond_branches) <= 1:
            # Only one branch condition in the group — all nodes are co-active, no selection needed
            continue

        branches_info = []
        for cond_text, cond_nodes in cond_branches.items():
            branches_info.append({
                "condition": cond_text,
                "node_ids": [n.id for n in cond_nodes],
                "node_texts": [n.text for n in cond_nodes],
            })

        bg_infos.append({
            "group": group_name,
            "condition_text": parent_cond_text,
            "branches": branches_info,
        })

    if not bg_infos:
        return evaluable

    # Call LLM to select the active branch for each group
    excluded_ids: set[str] = set()
    try:
        msgs = build_branch_select_messages(
            prompt_id, prompt_text, bg_infos, response_text,
        )
        raw = await client.call(BRANCH_SELECT_SYSTEM, msgs, max_tokens=2048)
        selections = raw.get("selections", [])

        selection_map: dict[str, str] = {}
        for sel in selections:
            bg = sel.get("branch_group", "")
            chosen = sel.get("selected_condition", "")
            justification = sel.get("justification", "")
            if bg and chosen:
                selection_map[bg] = chosen
                logger.info(
                    "Branch selection for %s group %s: chose '%s' — %s",
                    prompt_id, bg, chosen, justification,
                )

        # Remove branch nodes from non-selected branches (with sanity check)
        resp_lower = response_text.lower()
        for bg_info in bg_infos:
            group_name = bg_info["group"]
            chosen_condition = selection_map.get(group_name)

            if not chosen_condition or chosen_condition == "none":
                logger.warning(
                    "No branch selected for %s group %s — keeping all branches",
                    prompt_id, group_name,
                )
                continue

            # Sanity check: extract keywords from chosen condition and verify
            # at least one appears in the response
            cond_words = set(re.findall(r"\b[a-z]{4,}\b", chosen_condition.lower()))
            stop_words = {"that", "this", "with", "from", "have", "will", "been",
                          "more", "than", "each", "every", "must", "should",
                          "does", "when", "then", "else", "only", "also", "into"}
            cond_keywords = cond_words - stop_words
            if cond_keywords:
                found = [kw for kw in cond_keywords if kw in resp_lower]
                if not found:
                    logger.warning(
                        "Branch sanity check FAILED for %s group %s: "
                        "chose '%s' but no keywords %s found in response",
                        prompt_id, group_name, chosen_condition, cond_keywords,
                    )

            for branch in bg_info["branches"]:
                if branch["condition"] != chosen_condition:
                    excluded_ids.update(branch["node_ids"])

    except Exception as exc:
        logger.error("Branch selection failed for %s: %s — keeping all branches", prompt_id, exc)
        return evaluable

    if excluded_ids:
        logger.info(
            "Branch resolution for %s: excluding %d inactive branch nodes: %s",
            prompt_id, len(excluded_ids), sorted(excluded_ids),
        )

    return [c for c in evaluable if c.id not in excluded_ids]


# ═══════════════════════════════════════════════════════════════════════════════
# LLM-based verdict post-processing — fix verdict/justification contradictions
# ═══════════════════════════════════════════════════════════════════════════════


async def _llm_fix_verdicts(
    client,
    override_results: dict[str, LLMOverrideResult],
    prog_passed_map: dict[str, bool],
) -> None:
    """Use a second LLM call to detect and fix verdict/justification contradictions."""
    if not override_results:
        return

    items_to_check = [
        {
            "constraint_id": cid,
            "final_passed": ov.final_passed,
            "justification": ov.justification,
        }
        for cid, ov in override_results.items()
    ]

    try:
        msgs = build_verdict_fix_messages(items_to_check)
        raw = await client.call(
            VERDICT_FIX_SYSTEM, msgs,
            max_tokens=max(2048, len(items_to_check) * 256),
        )
        for fix in raw.get("fixes", []):
            cid = fix.get("constraint_id", "")
            if not cid or cid not in override_results:
                continue
            changed = fix.get("changed", False)
            if not changed:
                continue
            correct = fix.get("correct_passed", override_results[cid].final_passed)
            old_val = override_results[cid].final_passed
            if correct != old_val:
                prog = prog_passed_map.get(cid, False)
                logger.info(
                    "LLM verdict fix: %s was %s → corrected to %s (reason: %s)",
                    cid, old_val, correct, fix.get("reason", ""),
                )
                override_results[cid] = LLMOverrideResult(
                    final_passed=correct,
                    overridden=(correct != prog),
                    justification=override_results[cid].justification,
                )
    except Exception as exc:
        logger.error("LLM verdict fix failed: %s", exc)


async def _llm_reconcile(
    client,
    prompt_id: str,
    prompt_text: str,
    response_text: str,
    verifiable: list,
    prog_results: dict[str, list[ProgrammaticResult]],
    check_specs: dict[str, list[CheckSpec]],
    override_results: dict[str, LLMOverrideResult],
) -> dict[str, tuple[bool, str, str]]:
    """LLM-based reconciliation: send both programmatic + LLM results and let
    a dedicated judge decide the final verdict for each constraint.

    Returns {constraint_id: (final_passed, source_tag, reason)}.
    """
    result: dict[str, tuple[bool, str, str]] = {}

    items_for_llm = []
    for c in verifiable:
        prs = prog_results.get(c.id, [])
        sps = check_specs.get(c.id, [])
        ov = override_results.get(c.id)

        prog_passed = all(pr.passed for pr in prs) if prs else False

        if ov is None:
            result[c.id] = (prog_passed, "prog_only", "LLM verification unavailable; using programmatic result")
            continue

        if prog_passed == ov.final_passed:
            tag = "agreed_pass" if prog_passed else "agreed_fail"
            result[c.id] = (prog_passed, tag, "Both programmatic check and LLM analysis agree")
            continue

        items_for_llm.append({
            "constraint_id": c.id,
            "constraint_text": c.text,
            "check_types": [s.check_type for s in sps],
            "programmatic_passed": prog_passed,
            "programmatic_evidence": [
                {"check_type": s.check_type, "passed": pr.passed,
                 "actual_value": pr.actual_value, "expected": pr.expected,
                 "evidence": pr.evidence, "confidence": pr.confidence}
                for s, pr in zip(sps, prs)
            ] if len(sps) == len(prs) else [
                {"passed": pr.passed, "evidence": pr.evidence} for pr in prs
            ],
            "llm_passed": ov.final_passed,
            "llm_justification": ov.justification,
        })

    if not items_for_llm:
        return result

    _BATCH = 8
    batches = [items_for_llm[i:i + _BATCH] for i in range(0, len(items_for_llm), _BATCH)]

    async def _run_batch(batch):
        batch_out = {}
        try:
            msgs = build_reconcile_messages(prompt_id, prompt_text, batch, response_text)
            raw = await client.call(
                RECONCILE_SYSTEM, msgs,
                max_tokens=max(2048, len(batch) * 300),
            )
            for rec in raw.get("reconciliations", []):
                cid = rec.get("constraint_id", "")
                if not cid:
                    continue
                batch_out[cid] = (
                    rec.get("final_passed", False),
                    rec.get("source", "llm_trusted"),
                    rec.get("justification", ""),
                )
        except Exception as exc:
            logger.error("LLM reconciliation batch failed: %s", exc)
            for item in batch:
                cid = item["constraint_id"]
                if cid not in batch_out:
                    batch_out[cid] = (
                        item["llm_passed"], "llm_trusted",
                        f"Reconciliation failed ({exc}); defaulting to LLM verdict",
                    )
        return batch_out

    batch_outputs = await asyncio.gather(*[_run_batch(b) for b in batches])
    for bo in batch_outputs:
        result.update(bo)

    for item in items_for_llm:
        if item["constraint_id"] not in result:
            result[item["constraint_id"]] = (
                item["llm_passed"], "llm_trusted",
                "Reconciliation missed this constraint; defaulting to LLM verdict",
            )

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Main scoring pipeline
# ═══════════════════════════════════════════════════════════════════════════════

async def score_response(
    client: LLMClient,
    prompt_id: str,
    prompt_text: str,
    response_text: str,
    cg: ConstraintGraph,
) -> ScoringResult:
    """Score a response against all constraints using tier-based routing.

    Tier architecture:
      A — Global programmatic: run check on full (sanitized) text, NO override
      B — Per-item programmatic: split by unit, run sub-check on each, NO override
      C — Section + programmatic: extract section first (prog then LLM fallback), NO override
      D — Hard/fragile: programmatic + LLM override safety net
      E — Semantic: skip programmatic, go straight to LLM semantic eval
    """
    evaluable = [c for c in cg.constraints if c.node_type != NodeType.CONDITION]
    if not evaluable:
        return ScoringResult(
            prompt_id=prompt_id, verdicts=[], passed_count=0,
            total_count=0, pct=0.0, likert=1,
        )

    evaluable = await _resolve_branches(
        client, prompt_id, prompt_text, response_text, cg, evaluable,
    )

    sanitized = _sanitize(response_text)

    # Classify every constraint into a tier
    tier_map: dict[str, str] = {}
    for c in evaluable:
        if not _is_verifiable(c):
            tier_map[c.id] = "E"
        else:
            tier = _classify_tier(c)
            if tier != "E" and _should_escalate_to_semantic(c):
                logger.info(
                    "Escalating %s to semantic (too vague for programmatic): %s",
                    c.id, c.text[:60],
                )
                tier = "E"
            tier_map[c.id] = tier

    tier_a = [c for c in evaluable if tier_map[c.id] == "A"]
    tier_b = [c for c in evaluable if tier_map[c.id] == "B"]
    tier_c = [c for c in evaluable if tier_map[c.id] == "C"]
    tier_d = [c for c in evaluable if tier_map[c.id] == "D"]
    tier_e = [c for c in evaluable if tier_map[c.id] == "E"]

    logger.info(
        "Tier distribution: A=%d B=%d C=%d D=%d E=%d (total=%d)",
        len(tier_a), len(tier_b), len(tier_c), len(tier_d), len(tier_e), len(evaluable),
    )

    verdicts: dict[str, ConstraintVerdict] = {}

    # ══════════════════════════════════════════════════════════════════════
    # Step 1: Generate CheckSpecs for all verifiable (A+B+C+D)
    # ══════════════════════════════════════════════════════════════════════
    verifiable = tier_a + tier_b + tier_c + tier_d
    check_specs: dict[str, list[CheckSpec]] = {}
    llm_needed: list[Constraint] = []

    for c in verifiable:
        pre = _preclassify(c)
        pre = _augment_specs(c, pre)
        fmt_hint = _FORMAT_HINT_MAP.get(c.format_type)
        if fmt_hint:
            for s in pre:
                if not s.format_hint:
                    s.format_hint = fmt_hint
        if pre:
            check_specs[c.id] = pre
        else:
            llm_needed.append(c)

    semantic_escalated: set[str] = set()

    if llm_needed:
        c_dicts = [
            {
                "id": c.id,
                "text": c.text,
                "verifiable_type": c.verifiable_type.value,
                "measurable_target": c.measurable_target or "N/A",
                "format_type": c.format_type.value,
            }
            for c in llm_needed
        ]
        try:
            msgs = build_check_gen_messages(prompt_id, c_dicts, response_text)
            raw = await client.call(CHECK_GEN_SYSTEM, msgs, max_tokens=4096)
            for spec_dict in raw.get("checks", []):
                cid = spec_dict.pop("constraint_id", "")
                if not cid:
                    continue
                ct = spec_dict.get("check_type", "")
                if ct == "semantic_only":
                    semantic_escalated.add(cid)
                    logger.info("LLM check gen returned semantic_only for %s", cid)
                    continue
                pat = spec_dict.get("pattern") or ""
                if len(pat) > 300:
                    logger.warning(
                        "Rejecting oversized pattern (%d chars) for %s", len(pat), cid,
                    )
                    continue
                try:
                    spec = CheckSpec(**spec_dict)
                    check_specs.setdefault(cid, []).append(spec)
                except Exception:
                    logger.warning("Invalid spec for %s: %s", cid, spec_dict)
        except Exception as exc:
            logger.error("Check generation failed: %s", exc)

    # Route semantic_only constraints to Tier E
    for cid in semantic_escalated:
        tier_map[cid] = "E"
    if semantic_escalated:
        tier_e = [c for c in evaluable if tier_map[c.id] == "E"]
        verifiable = [c for c in verifiable if c.id not in semantic_escalated]

    logger.info(
        "Pre-classified %d/%d verifiable; LLM fallback for %d",
        len(verifiable) - len(llm_needed), len(verifiable), len(llm_needed),
    )

    # ══════════════════════════════════════════════════════════════════════
    # Step 2: Section extraction for Tier C (line-range LLM + validation)
    # ══════════════════════════════════════════════════════════════════════
    extracted_sections: dict[str, tuple[str, str]] = {}
    llm_section_needed = [c for c in tier_c if c.id in check_specs]
    resp_lines = response_text.split("\n")
    structure_map = _build_response_structure(response_text) if llm_section_needed else ""

    if llm_section_needed:
        async def _extract(c: Constraint) -> tuple[str, str, str]:
            spec_list = check_specs.get(c.id, [])
            primary = spec_list[0] if spec_list else None
            ct = primary.check_type if primary else "unknown"
            tv = primary.target_value if primary else None
            op = primary.operator if primary else None
            kw = primary.keyword if primary else None

            prev_raw_json: str | None = None
            val_reason: str = ""
            best_section: str | None = None
            best_scope: str = "local"

            for attempt in range(3):
                msgs = build_section_extract_messages(
                    c.id, c.text, ct, response_text,
                    target_value=tv, operator=op, keyword=kw,
                    structure_map=structure_map,
                )
                if attempt > 0 and prev_raw_json:
                    msgs.append({"role": "assistant", "content": prev_raw_json})
                    msgs.append({"role": "user", "content":
                        f"That extraction was incorrect: {val_reason}\n"
                        f"Please return a more precise line range for the specific section."
                    })

                try:
                    raw = await client.call(
                        SECTION_EXTRACT_SYSTEM, msgs, max_tokens=512,
                    )
                    prev_raw_json = json.dumps(raw)
                    start = max(1, int(raw.get("start_line", 1)))
                    end = min(len(resp_lines), int(raw.get("end_line", len(resp_lines))))
                    section = "\n".join(resp_lines[start - 1 : end])
                    scope = raw.get("scope", "local")

                    if best_section is None or len(section) < len(best_section):
                        best_section = section
                        best_scope = scope

                    valid, val_reason = _validate_extracted_section(
                        section, c.text, spec_list, response_text,
                    )
                    if valid:
                        return c.id, section, scope
                    logger.warning(
                        "Section validation failed for %s (attempt %d): %s",
                        c.id, attempt + 1, val_reason,
                    )
                except Exception as exc:
                    logger.error("Section extraction failed for %s: %s", c.id, exc)
                    val_reason = str(exc)

            if best_section is not None:
                return c.id, best_section, best_scope
            return c.id, sanitized, "global_fallback"

        extract_results = await asyncio.gather(*[_extract(c) for c in llm_section_needed])
        for cid, section, scope in extract_results:
            extracted_sections[cid] = (section, scope)

    logger.info(
        "Tier C sections: %d LLM extractions",
        len(llm_section_needed),
    )

    # ══════════════════════════════════════════════════════════════════════
    # Step 3: Run programmatic checks (A, B, C, D)
    # ══════════════════════════════════════════════════════════════════════
    prog_results: dict[str, list[ProgrammaticResult]] = {}

    for c in verifiable:
        spec_list = check_specs.get(c.id)
        if not spec_list:
            prog_results[c.id] = [ProgrammaticResult(
                passed=False,
                evidence="No check spec generated (pre-classify + LLM both missed)",
            )]
            continue

        if c.id in extracted_sections:
            text_to_check = _strip_markdown(extracted_sections[c.id][0])
        else:
            text_to_check = sanitized

        results = []
        for spec in spec_list:
            pr = _run_programmatic_check(spec, text_to_check)
            pr.confidence = _compute_confidence(pr, spec, text_to_check)
            results.append(pr)
        prog_results[c.id] = results

    # ══════════════════════════════════════════════════════════════════════
    # Step 3.5: Tier B fallback — LLM-assisted unit splitting
    # When ANY Tier B per-item check fails, use LLM to extract units,
    # then re-run the sub-check programmatically on each extracted unit.
    # This is a compulsory fallback before LLM override.
    # ══════════════════════════════════════════════════════════════════════
    tierb_split_failed = []
    for c in tier_b:
        prs = prog_results.get(c.id, [])
        specs = check_specs.get(c.id, [])
        all_passed = all(pr.passed for pr in prs) if prs else False
        if all_passed:
            continue
        for spec in specs:
            if spec.check_type == "per_item_count":
                tierb_split_failed.append((c, spec))
                break

    if tierb_split_failed:
        logger.info(
            "Tier B fallback: %d constraint(s) need LLM-assisted unit splitting",
            len(tierb_split_failed),
        )

        async def _llm_split_and_check(
            c_and_spec: tuple,
        ) -> tuple[str, list[ProgrammaticResult] | None, str | None]:
            c, spec = c_and_spec
            unit = (spec.pattern or "item").lower()
            sub_check = (spec.keyword or "word_count").lower()
            target = spec.target_value or 0
            try:
                msgs = build_unit_split_messages(c.text, unit, sanitized)
                raw = await client.call(UNIT_SPLIT_SYSTEM, msgs, max_tokens=4096)
                units = raw.get("units", [])
                if not units:
                    logger.warning("LLM unit split returned 0 units for %s", c.id)
                    return c.id, None, None

                logger.info(
                    "LLM split %s into %d %s(s) for %s",
                    unit, len(units), unit, c.id,
                )

                known_check_types = {
                    "word_count", "sentence_count", "paragraph_count",
                    "line_count", "character_count", "item_count",
                    "section_count", "keyword_count", "forbidden_word",
                    "format_check",
                }
                is_keyword_sub = sub_check not in known_check_types

                failures = []
                for idx, item_text in enumerate(units):
                    if is_keyword_sub:
                        sub_spec = CheckSpec(
                            check_type="keyword_count",
                            target_value=target,
                            operator=spec.operator,
                            keyword=sub_check,
                            case_insensitive=True,
                        )
                    else:
                        sub_spec = CheckSpec(
                            check_type=sub_check,
                            target_value=target,
                            operator=spec.operator,
                            keyword=spec.keyword,
                            case_insensitive=spec.case_insensitive,
                        )
                    res = _run_programmatic_check(sub_spec, item_text)
                    if not res.passed:
                        failures.append(f"#{idx+1}: {res.evidence}")

                passed = len(failures) == 0
                new_pr = ProgrammaticResult(
                    passed=passed,
                    actual_value=len(units) - len(failures),
                    expected=f"All {len(units)} {unit}(s): {sub_check} {spec.operator} {target}",
                    evidence=(
                        f"LLM-split into {len(units)} {unit}(s). "
                        + (f"{len(units) - len(failures)}/{len(units)} pass. "
                           + "; ".join(failures[:3]) if failures
                           else f"All {len(units)} pass.")
                    ),
                    confidence=0.85,
                )
                section_preview = "\n---\n".join(
                    f"[{unit} {i+1}]: {u[:80]}{'...' if len(u) > 80 else ''}"
                    for i, u in enumerate(units[:5])
                )
                if len(units) > 5:
                    section_preview += f"\n... and {len(units) - 5} more"
                return c.id, [new_pr], section_preview
            except Exception as exc:
                logger.error("LLM unit split failed for %s: %s", c.id, exc)
                return c.id, None, None

        split_results = await asyncio.gather(
            *[_llm_split_and_check(item) for item in tierb_split_failed]
        )
        for cid, new_prs, section_preview in split_results:
            if new_prs is not None:
                prog_results[cid] = new_prs
                extracted_sections[cid] = (section_preview, "llm_unit_split")

    # ══════════════════════════════════════════════════════════════════════
    # Step 4: Mandatory LLM verification for ALL verifiable constraints
    # Both programmatic + LLM run independently; reconciliation decides.
    # ══════════════════════════════════════════════════════════════════════
    override_results: dict[str, LLMOverrideResult] = {}
    override_candidates = list(verifiable)

    if override_candidates:
        all_results_for_llm = []
        for c in override_candidates:
            prs = prog_results.get(c.id, [])
            sps = check_specs.get(c.id, [])
            section_text = extracted_sections.get(c.id, (None, None))[0]
            all_passed = all(pr.passed for pr in prs) if prs else False
            evidence_parts = [pr.evidence for pr in prs if pr.evidence]
            check_types = [sp.check_type for sp in sps]

            _COUNT_TYPES = {"word_count", "sentence_count", "paragraph_count",
                           "character_count", "line_count", "item_count", "keyword_count"}
            count_note = ""
            if set(check_types) & _COUNT_TYPES and prs:
                counts = "; ".join(
                    f"{sp.check_type}: actual={pr.actual_value}, expected={pr.expected}"
                    for sp, pr in zip(sps, prs)
                )
                count_note = (
                    f"IMPORTANT: The programmatic counter found these exact counts: {counts}. "
                    f"Do NOT try to count words/sentences/items yourself — trust these numbers. "
                    f"Instead, verify whether the constraint logic (operator, target) is applied correctly."
                )

            entry = {
                "constraint_id": c.id,
                "constraint_text": c.text,
                "check_types": check_types,
                "check_type": check_types[0] if check_types else "unknown",
                "programmatic_passed": all_passed,
                "sub_checks": [
                    {"type": sp.check_type, "passed": pr.passed,
                     "actual": pr.actual_value, "expected": pr.expected,
                     "evidence": pr.evidence}
                    for sp, pr in zip(sps, prs)
                ] if len(sps) == len(prs) else [],
                "actual_value": prs[0].actual_value if len(prs) == 1 else None,
                "expected": prs[0].expected if len(prs) == 1 else "; ".join(evidence_parts),
                "evidence": "; ".join(evidence_parts),
                "used_section": section_text is not None,
            }
            if count_note:
                entry["count_note"] = count_note
            all_results_for_llm.append(entry)

        prog_passed_map = {r["constraint_id"]: r["programmatic_passed"] for r in all_results_for_llm}

        _BATCH_SIZE = 8
        batches = [
            all_results_for_llm[i:i + _BATCH_SIZE]
            for i in range(0, len(all_results_for_llm), _BATCH_SIZE)
        ]

        async def _run_override_batch(batch: list[dict]) -> dict[str, LLMOverrideResult]:
            batch_results: dict[str, LLMOverrideResult] = {}
            try:
                msgs = build_override_messages(
                    prompt_id, prompt_text, batch, response_text,
                )
                tokens = max(4096, len(batch) * 512)
                raw = await client.call(OVERRIDE_SYSTEM, msgs, max_tokens=tokens)
                for ov in raw.get("overrides", []):
                    cid = ov.get("constraint_id", "")
                    if not cid:
                        continue
                    batch_results[cid] = LLMOverrideResult(
                        final_passed=ov.get("final_passed", False),
                        overridden=ov.get("overridden", False),
                        justification=ov.get("justification", ""),
                    )
            except Exception as exc:
                logger.error("LLM override batch failed: %s", exc)
            return batch_results

        batch_outputs = await asyncio.gather(*[_run_override_batch(b) for b in batches])
        for bo in batch_outputs:
            override_results.update(bo)

        # ── Retry individually for any constraints the LLM missed ──
        all_expected_ids = {r["constraint_id"] for r in all_results_for_llm}
        missing_ids = all_expected_ids - set(override_results.keys())
        if missing_ids:
            logger.warning(
                "LLM override missing %d constraint(s) after batches — retrying individually: %s",
                len(missing_ids), ", ".join(sorted(missing_ids)),
            )
            missing_items = [r for r in all_results_for_llm if r["constraint_id"] in missing_ids]
            retry_outputs = await asyncio.gather(
                *[_run_override_batch([item]) for item in missing_items]
            )
            for ro in retry_outputs:
                override_results.update(ro)

            still_missing = missing_ids - set(override_results.keys())
            if still_missing:
                logger.error(
                    "LLM override still missing %d constraint(s) after retry: %s",
                    len(still_missing), ", ".join(sorted(still_missing)),
                )

        # ── LLM-based verdict/justification consistency fix ──
        await _llm_fix_verdicts(client, override_results, prog_passed_map)

    # ══════════════════════════════════════════════════════════════════════
    # Step 5: LLM-based reconciliation — final verdict from both results
    # ══════════════════════════════════════════════════════════════════════
    reconciled = await _llm_reconcile(
        client, prompt_id, prompt_text, response_text,
        verifiable, prog_results, check_specs, override_results,
    )

    # ══════════════════════════════════════════════════════════════════════
    # Build verdicts for A + B + C + D
    # ══════════════════════════════════════════════════════════════════════
    for c in verifiable:
        tier = tier_map[c.id]
        spec_list = check_specs.get(c.id, [])
        prs = prog_results.get(c.id, [])
        section_info = extracted_sections.get(c.id)
        ov = override_results.get(c.id)

        all_passed = all(pr.passed for pr in prs) if prs else False

        if c.id in reconciled:
            final, recon_source, recon_reason = reconciled[c.id]
        else:
            final = ov.final_passed if ov else all_passed
            recon_source = "prog_only" if ov is None else "llm_trusted"
            recon_reason = "Reconciliation unavailable"

        primary_spec = spec_list[0] if spec_list else None
        primary_pr = prs[0] if prs else None

        if len(spec_list) > 1:
            merged_evidence = "; ".join(pr.evidence for pr in prs)
            merged_expected = "; ".join(pr.expected for pr in prs)
            merged_pr = ProgrammaticResult(
                passed=all_passed,
                actual_value=primary_pr.actual_value if primary_pr else None,
                expected=merged_expected,
                evidence=merged_evidence,
            )
        else:
            merged_pr = primary_pr

        if primary_spec:
            primary_spec.explanation = (
                f"{primary_spec.explanation}\n"
                f"Python: {_get_code_description(primary_spec)}"
            )
            if len(spec_list) > 1:
                for extra in spec_list[1:]:
                    primary_spec.explanation += (
                        f"\n+ {extra.check_type}: {extra.explanation}"
                        f"\n  Python: {_get_code_description(extra)}"
                    )

        method = {
            "A": "programmatic",
            "B": "programmatic",
            "C": "programmatic+section",
            "D": "programmatic+llm",
        }[tier]

        verdicts[c.id] = ConstraintVerdict(
            constraint_id=c.id,
            constraint_text=c.text,
            verifiable_type=c.verifiable_type.value,
            format_type=c.format_type.value,
            scope=c.scope.value,
            check_method=method,
            tier=tier,
            check_spec=primary_spec,
            all_check_specs=list(spec_list),
            extracted_section=(
                section_info[0][:500] + "..."
                if section_info and len(section_info[0]) > 500
                else (section_info[0] if section_info else None)
            ),
            extraction_scope=section_info[1] if section_info else None,
            programmatic_result=merged_pr,
            all_programmatic_results=list(prs),
            llm_override=ov,
            reconciliation_source=recon_source,
            reconciliation_reason=recon_reason,
            final_passed=final,
        )

    # ══════════════════════════════════════════════════════════════════════
    # Step 6: Semantic evaluation (Tier E only)
    # ══════════════════════════════════════════════════════════════════════
    if tier_e:
        s_dicts = [{"id": c.id, "text": c.text} for c in tier_e]
        try:
            msgs = build_semantic_eval_messages(
                prompt_id, prompt_text, s_dicts, response_text,
            )
            raw = await client.call(SEMANTIC_EVAL_SYSTEM, msgs, max_tokens=4096)
            for ev in raw.get("evaluations", []):
                cid = ev.get("constraint_id", "")
                if cid:
                    verdicts[cid] = ConstraintVerdict(
                        constraint_id=cid,
                        constraint_text=next(
                            (c.text for c in tier_e if c.id == cid), ""
                        ),
                        verifiable_type=VerifiableType.NONE_SEMANTIC.value,
                        format_type=next(
                            (c.format_type.value for c in tier_e if c.id == cid),
                            "None",
                        ),
                        scope=next(
                            (c.scope.value for c in tier_e if c.id == cid),
                            "global",
                        ),
                        check_method="semantic",
                        tier="E",
                        semantic_justification=ev.get("justification", ""),
                        final_passed=ev.get("passed", False),
                    )
        except Exception as exc:
            logger.error("Semantic evaluation failed: %s", exc)

    for c in tier_e:
        if c.id not in verdicts:
            verdicts[c.id] = ConstraintVerdict(
                constraint_id=c.id,
                constraint_text=c.text,
                verifiable_type=c.verifiable_type.value,
                format_type=c.format_type.value,
                scope=c.scope.value,
                check_method="semantic",
                tier="E",
                semantic_justification="Evaluation failed — could not assess.",
                final_passed=False,
            )

    # ══════════════════════════════════════════════════════════════════════
    # Aggregate
    # ══════════════════════════════════════════════════════════════════════
    ordered = [verdicts[c.id] for c in evaluable if c.id in verdicts]
    passed = sum(1 for v in ordered if v.final_passed)
    total = len(ordered)
    pct = (passed / max(total, 1)) * 100

    ver_methods = ("programmatic", "programmatic+section", "programmatic+llm")
    ver_passed = sum(1 for v in ordered if v.check_method in ver_methods and v.final_passed)
    ver_total = sum(1 for v in ordered if v.check_method in ver_methods)
    sem_passed = sum(1 for v in ordered if v.check_method == "semantic" and v.final_passed)
    sem_total = sum(1 for v in ordered if v.check_method == "semantic")
    overrides = sum(1 for v in ordered if v.llm_override and v.llm_override.overridden)

    logger.info(
        "Scoring result: %d/%d passed (%.1f%%), overrides=%d, tiers: A=%d B=%d C=%d D=%d E=%d",
        passed, total, pct, overrides,
        len(tier_a), len(tier_b), len(tier_c), len(tier_d), len(tier_e),
    )

    return ScoringResult(
        prompt_id=prompt_id,
        verdicts=ordered,
        passed_count=passed,
        total_count=total,
        pct=round(pct, 1),
        likert=_pct_to_likert(pct),
        verifiable_passed=ver_passed,
        verifiable_total=ver_total,
        semantic_passed=sem_passed,
        semantic_total=sem_total,
        override_count=overrides,
    )
