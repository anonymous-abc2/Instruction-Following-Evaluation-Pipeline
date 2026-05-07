"""
Heuristic parser that extracts verifiable constraints from a prompt string.
Used by the structural validator to check generated prompts have real constraints.
"""

import re
from dataclasses import dataclass, field


@dataclass
class ParsedConstraints:
    word_counts: list[dict] = field(default_factory=list)
    sentence_counts: list[dict] = field(default_factory=list)
    paragraph_counts: list[dict] = field(default_factory=list)
    item_counts: list[dict] = field(default_factory=list)
    row_counts: list[dict] = field(default_factory=list)
    column_counts: list[dict] = field(default_factory=list)
    required_keywords: list[str] = field(default_factory=list)
    forbidden_keywords: list[str] = field(default_factory=list)
    forbidden_letters: list[str] = field(default_factory=list)
    forbidden_punctuation: list[str] = field(default_factory=list)
    required_symbols: list[str] = field(default_factory=list)
    case_constraints: list[str] = field(default_factory=list)
    format_keywords: list[str] = field(default_factory=list)
    keyword_frequencies: list[dict] = field(default_factory=list)

    @property
    def total_verifiable(self) -> int:
        return (
            len(self.word_counts)
            + len(self.sentence_counts)
            + len(self.paragraph_counts)
            + len(self.item_counts)
            + len(self.row_counts)
            + len(self.column_counts)
            + len(self.required_keywords)
            + len(self.forbidden_keywords)
            + len(self.forbidden_letters)
            + len(self.forbidden_punctuation)
            + len(self.required_symbols)
            + len(self.case_constraints)
            + len(self.format_keywords)
            + len(self.keyword_frequencies)
        )


def parse_constraints(prompt: str) -> ParsedConstraints:
    pc = ParsedConstraints()
    lower = prompt.lower()

    _extract_word_counts(lower, pc)
    _extract_sentence_counts(lower, pc)
    _extract_paragraph_counts(lower, pc)
    _extract_item_counts(lower, pc)
    _extract_row_col_counts(lower, pc)
    _extract_required_keywords(prompt, pc)
    _extract_forbidden_keywords(prompt, pc)
    _extract_forbidden_letters(lower, pc)
    _extract_forbidden_punctuation(lower, pc)
    _extract_required_symbols(prompt, pc)
    _extract_case_constraints(lower, pc)
    _extract_format_keywords(lower, pc)
    _extract_keyword_frequencies(prompt, pc)

    return pc


def _extract_word_counts(text: str, pc: ParsedConstraints):
    patterns = [
        r"exactly (\d+)\s*(?:to\s*(\d+))?\s*words",
        r"(\d+)\s*(?:to\s*(\d+))?\s*words",
        r"under (\d+) words",
        r"at least (\d+) words",
        r"no more than (\d+) words",
        r"(\d+)-(\d+) words",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text):
            groups = m.groups()
            pc.word_counts.append({"match": m.group(), "values": [g for g in groups if g]})


def _extract_sentence_counts(text: str, pc: ParsedConstraints):
    for m in re.finditer(r"(?:exactly\s+)?(\d+)\s*sentences?", text):
        pc.sentence_counts.append({"count": int(m.group(1)), "match": m.group()})


def _extract_paragraph_counts(text: str, pc: ParsedConstraints):
    for m in re.finditer(r"(?:exactly\s+)?(\d+)\s*paragraphs?", text):
        pc.paragraph_counts.append({"count": int(m.group(1)), "match": m.group()})


def _extract_item_counts(text: str, pc: ParsedConstraints):
    patterns = [
        r"(?:exactly\s+)?(\d+)\s*(?:bullet\s*)?(?:points?|items?|steps?|clauses?|facts?|examples?)",
        r"list\s+(?:exactly\s+)?(\d+)",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text):
            pc.item_counts.append({"count": int(m.group(1)), "match": m.group()})


def _extract_row_col_counts(text: str, pc: ParsedConstraints):
    for m in re.finditer(r"(?:exactly\s+)?(\d+)\s*(?:data\s+)?rows?", text):
        pc.row_counts.append({"count": int(m.group(1)), "match": m.group()})
    for m in re.finditer(r"(?:exactly\s+)?(\d+)\s*columns?", text):
        pc.column_counts.append({"count": int(m.group(1)), "match": m.group()})


def _extract_required_keywords(text: str, pc: ParsedConstraints):
    patterns = [
        r"(?:must\s+)?include\s+(?:the\s+(?:word|phrase)\s+)?['\"]([^'\"]+)['\"]",
        r"(?:must\s+)?(?:contain|mention)\s+(?:the\s+(?:word|phrase)\s+)?['\"]([^'\"]+)['\"]",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            kw = m.group(1)
            if kw not in pc.required_keywords:
                pc.required_keywords.append(kw)


def _extract_forbidden_keywords(text: str, pc: ParsedConstraints):
    patterns = [
        r"(?:do\s+not|don't|never|without)\s+(?:use|mention|include|say)\s+(?:the\s+)?(?:words?\s+)?['\"]([^'\"]+)['\"]",
        r"(?:do\s+not|don't|never)\s+(?:use|mention)\s+(?:the\s+)?(?:words?\s+)?['\"]([^'\"]+)['\"](?:\s*,\s*['\"]([^'\"]+)['\"])*",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            for g in m.groups():
                if g and g not in pc.forbidden_keywords:
                    pc.forbidden_keywords.append(g)


def _extract_forbidden_letters(text: str, pc: ParsedConstraints):
    for m in re.finditer(r"without\s+(?:using\s+)?the\s+letter\s+['\"]?([a-z])['\"]?", text):
        pc.forbidden_letters.append(m.group(1))
    for m in re.finditer(r"(?:do\s+not|don't|never)\s+use\s+the\s+letter\s+['\"]?([a-z])['\"]?", text):
        if m.group(1) not in pc.forbidden_letters:
            pc.forbidden_letters.append(m.group(1))


def _extract_forbidden_punctuation(text: str, pc: ParsedConstraints):
    patterns = [
        r"without\s+(?:using\s+)?(?:any\s+)?commas?",
        r"(?:do\s+not|don't|never)\s+use\s+(?:any\s+)?commas?",
        r"no\s+commas?",
    ]
    for pat in patterns:
        if re.search(pat, text):
            if "comma" not in pc.forbidden_punctuation:
                pc.forbidden_punctuation.append("comma")
    punct_map = {
        "semicolon": ";", "period": ".", "exclamation": "!",
        "question mark": "?", "colon": ":", "apostrophe": "'",
    }
    for name in punct_map:
        if re.search(rf"(?:without|no|don't use|never use)\s+(?:any\s+)?{name}s?", text):
            if name not in pc.forbidden_punctuation:
                pc.forbidden_punctuation.append(name)


def _extract_required_symbols(text: str, pc: ParsedConstraints):
    symbols = ["→", "★", "•", "▶", "■", "◆", "↔", "⇒", "∴", "※"]
    for sym in symbols:
        if sym in text:
            pc.required_symbols.append(sym)


def _extract_case_constraints(text: str, pc: ParsedConstraints):
    if re.search(r"(?:entirely\s+in\s+|all\s+)?uppercase", text):
        pc.case_constraints.append("uppercase")
    if re.search(r"(?:entirely\s+in\s+|all\s+)?lowercase", text):
        pc.case_constraints.append("lowercase")
    if re.search(r"all\s+caps", text):
        if "uppercase" not in pc.case_constraints:
            pc.case_constraints.append("uppercase")


def _extract_format_keywords(text: str, pc: ParsedConstraints):
    formats = {
        "json": r"\bjson\b",
        "xml": r"\bxml\b",
        "yaml": r"\byaml\b",
        "csv": r"\bcsv\b",
        "html": r"\bhtml\b",
        "markdown": r"\bmarkdown\b",
    }
    for fmt, pat in formats.items():
        if re.search(pat, text):
            pc.format_keywords.append(fmt)


def _extract_keyword_frequencies(text: str, pc: ParsedConstraints):
    patterns = [
        r"['\"]([^'\"]+)['\"]\s*(?:exactly\s+)?(\d+)\s*times?",
        r"(?:include|use|mention)\s+(?:the\s+word\s+)?['\"]([^'\"]+)['\"]\s+exactly\s+(\d+)\s*times?",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            groups = m.groups()
            pc.keyword_frequencies.append({"keyword": groups[0], "count": int(groups[1])})
