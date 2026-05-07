"""
Validators for structured output formats.
Used by the difficulty calibrator to auto-check model responses.
"""

import json
import re
import csv
import io
from dataclasses import dataclass


@dataclass
class FormatCheckResult:
    valid: bool
    errors: list[str]


def check_json(text: str) -> FormatCheckResult:
    errors = []
    text = _extract_code_block(text, "json")
    try:
        json.loads(text)
    except json.JSONDecodeError as e:
        errors.append(f"Invalid JSON: {e}")
    return FormatCheckResult(valid=len(errors) == 0, errors=errors)


def check_xml(text: str) -> FormatCheckResult:
    errors = []
    text = _extract_code_block(text, "xml")
    if not re.search(r"<\w+", text):
        errors.append("No XML tags found")
    open_tags = re.findall(r"<(\w+)[^/]*>", text)
    close_tags = re.findall(r"</(\w+)>", text)
    if len(open_tags) == 0:
        errors.append("No opening tags found")
    for tag in set(open_tags):
        if tag not in close_tags and not re.search(rf"<{tag}[^>]*/\s*>", text):
            errors.append(f"Unclosed tag: <{tag}>")
    return FormatCheckResult(valid=len(errors) == 0, errors=errors)


def check_yaml(text: str) -> FormatCheckResult:
    errors = []
    text = _extract_code_block(text, "yaml")
    lines = [l for l in text.strip().split("\n") if l.strip() and not l.strip().startswith("#")]
    has_kv = any(re.match(r"\s*[\w-]+\s*:", l) for l in lines)
    has_list = any(re.match(r"\s*-\s+", l) for l in lines)
    if not has_kv and not has_list:
        errors.append("No YAML key-value pairs or list items found")
    return FormatCheckResult(valid=len(errors) == 0, errors=errors)


def check_csv(text: str) -> FormatCheckResult:
    errors = []
    text = _extract_code_block(text, "csv")
    try:
        reader = csv.reader(io.StringIO(text.strip()))
        rows = list(reader)
        if len(rows) < 2:
            errors.append("CSV has fewer than 2 rows (need header + data)")
        col_counts = [len(r) for r in rows if r]
        if col_counts and len(set(col_counts)) > 1:
            errors.append(f"Inconsistent column counts: {set(col_counts)}")
    except csv.Error as e:
        errors.append(f"CSV parse error: {e}")
    return FormatCheckResult(valid=len(errors) == 0, errors=errors)


def check_html_table(text: str) -> FormatCheckResult:
    errors = []
    if "<table" not in text.lower():
        errors.append("No <table> tag found")
    rows = re.findall(r"<tr[^>]*>.*?</tr>", text, re.DOTALL | re.IGNORECASE)
    if len(rows) == 0:
        errors.append("No <tr> rows found")
    return FormatCheckResult(valid=len(errors) == 0, errors=errors)


def check_markdown_table(text: str) -> FormatCheckResult:
    errors = []
    lines = text.strip().split("\n")
    table_lines = [l for l in lines if "|" in l]
    if len(table_lines) < 3:
        errors.append("Markdown table needs at least 3 lines (header, separator, data)")
    separator = [l for l in table_lines if re.match(r"\s*\|?\s*[-:]+", l)]
    if not separator:
        errors.append("No separator row (|---|---| pattern) found")
    return FormatCheckResult(valid=len(errors) == 0, errors=errors)


def count_words(text: str) -> int:
    return len(text.split())


def count_sentences(text: str) -> int:
    return len(re.findall(r"[.!?]+(?:\s|$)", text))


def count_rows_in_table(text: str, fmt: str) -> int:
    if fmt == "csv":
        text = _extract_code_block(text, "csv")
        rows = [r for r in text.strip().split("\n") if r.strip()]
        return max(0, len(rows) - 1)
    elif fmt == "markdown_table":
        lines = [l for l in text.strip().split("\n") if "|" in l]
        return max(0, len(lines) - 2)
    elif fmt == "html_table":
        return len(re.findall(r"<tr[^>]*>", text, re.IGNORECASE)) - 1
    return 0


def check_forbidden_letter(text: str, letter: str) -> bool:
    return letter.lower() not in text.lower()


def check_forbidden_word(text: str, word: str) -> bool:
    return word.lower() not in text.lower()


def check_keyword_present(text: str, keyword: str) -> bool:
    return keyword.lower() in text.lower()


def count_keyword_occurrences(text: str, keyword: str) -> int:
    return text.lower().count(keyword.lower())


def check_case(text: str, case: str) -> bool:
    cleaned = re.sub(r"[^a-zA-Z]", "", text)
    if not cleaned:
        return True
    if case == "uppercase":
        return cleaned == cleaned.upper()
    elif case == "lowercase":
        return cleaned == cleaned.lower()
    return True


def _extract_code_block(text: str, lang: str) -> str:
    """Strip markdown code fences if present."""
    pattern = rf"```{lang}?\s*\n(.*?)```"
    m = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    pattern_generic = r"```\s*\n(.*?)```"
    m = re.search(pattern_generic, text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()
