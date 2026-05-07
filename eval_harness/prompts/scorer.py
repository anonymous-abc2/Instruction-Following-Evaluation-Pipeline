"""System prompts for the constraint-following scorer.

Four prompts:
A) Regex/check generation for verifiable constraints
B) Section extraction for local-scope constraints
C) LLM override verification of programmatic results
D) Semantic evaluation for non-verifiable constraints
"""

from __future__ import annotations

import re

import json

# ─────────────────────────────────────────────────────────────────────────────
# Prompt A: Generate programmatic checks
# ─────────────────────────────────────────────────────────────────────────────

CHECK_GEN_SYSTEM = r"""You are a **Programmatic Check Generator**. You receive constraints that our rule-based pre-classifier could NOT automatically handle. For each one, generate a check spec. You also receive an excerpt of the actual response so you can understand the structure.

## Available check types

| check_type | When to use | Key fields |
|---|---|---|
| `word_count` | Word/token count | `target_value`, `operator` |
| `sentence_count` | Sentence count | `target_value`, `operator` |
| `paragraph_count` | Paragraph count | `target_value`, `operator` |
| `line_count` | Line count | `target_value`, `operator` |
| `character_count` | Character count | `target_value`, `operator` |
| `section_count` | Heading/section count | `target_value`, `operator` |
| `item_count` | Bullets/numbered/items | `target_value`, `operator` |
| `table_row_count` | Table data rows | `target_value`, `operator` |
| `table_column_count` | Table columns | `target_value`, `operator` |
| `table_cell_max_words` | Max words per table cell | `target_value`, `operator` |
| `keyword_count` | Word/phrase must appear N times | `keyword`, `target_value`, `operator` |
| `forbidden_word` | Word/phrase must NOT appear | `keyword`, `target_value`: 0, `operator`: eq |
| `forbidden_letter` | Letter must NOT appear | `keyword` (single letter), `target_value`: 0 |
| `starting_letter` | Every sentence starts with letter | `keyword` (the letter) |
| `ending_pattern` | Every sentence ends with pattern | `keyword` |
| `phrase_position` | Response starts/ends with phrase | `keyword` (phrase), `pattern`: "start"/"end" |
| `json_valid` | Must be valid JSON | (no extra fields) |
| `csv_valid` | Must be valid CSV | (no extra fields) |
| `csv_column_names` | CSV must have specific column headers | `keyword`: comma-separated expected column names |
| `xml_valid` | Must be valid XML | (no extra fields) |
| `format_check` | Other format OR custom regex | `keyword`: format name, OR `pattern`: a SHORT regex (max 200 chars) |
| `per_item_count` | Each item/bullet/sentence must satisfy a sub-check | `pattern`: unit (e.g. "bullet", "sentence"), `keyword`: sub-check type or keyword, `target_value`, `operator` |
| `hidden_word` | Acrostic/hidden word via first letters | `keyword`: the hidden word, `pattern`: "first_letter" |
| `json_key_count` | Number of top-level JSON keys | `target_value`, `operator` |
| `json_key_order` | JSON keys must be in specific order | `keyword`: comma-separated expected keys |
| `alphabetical_order` | Items must be in alphabetical order | `pattern`: unit type (e.g. "item", "bullet") |
| `no_repeat_words` | No content words may be repeated | (no extra fields) |
| `multi_keyword_count` | Multiple keywords must all appear | `keyword`: comma-separated keywords, `target_value`, `operator` |
| `punctuation_whitelist` | Only allowed punctuation chars | `keyword`: string of allowed punctuation chars (e.g. ",.") |
| `semantic_only` | Cannot be checked programmatically | (no extra fields) — use for subjective/complex constraints |

## Operators: `eq` (exactly), `gte` (>=), `lte` (<=), `gt` (>), `lt` (<)

## Important Guidelines

1. Extract the EXACT numeric target from the constraint text or measurable_target field.
2. For "at least" → `gte`. "at most"/"under"/"less than"/"not exceeding" → `lte`. "exactly"/"precisely" → `eq`. Default `eq`.
3. **NEGATION**: If a constraint uses negation ("no", "don't", "must not", "without", "avoid", "exclude", "none of ... may"), use `forbidden_word` with `target_value: 0, operator: "eq"` — NOT `keyword_count`. This is critical.
4. For `format_check`, you may set `keyword` to a format name OR `pattern` to a SHORT regex. **NEVER generate a regex longer than 200 characters.** Keep patterns simple.
5. For constraints about ending with a consonant/vowel, use `format_check` with a short regex pattern like `[bcdfghjklmnpqrstvwxyz]$` or `[aeiou]$`.
6. For constraints about "no punctuation other than X and Y", use `punctuation_whitelist` with `keyword` set to the allowed chars (e.g. `".,"`).
7. For "sorted alphabetically" or "in alphabetical order", use `alphabetical_order`.
8. For "no repeated words/word forms", use `no_repeat_words`.
9. For constraints about specific letters in specific positions (e.g. "starts with a vowel", "contains no consonant t"), use `format_check` with a regex pattern.
10. If a constraint truly CANNOT be checked with any of the above types (e.g. subjective quality, complex cross-references, content accuracy), return `check_type: "semantic_only"`. Do NOT force-fit a check that won't work.
11. For measurement units like "g" (grams), set the keyword to the exact unit string including any necessary word boundaries.
12. **CRITICAL**: For keyword_count and multi_keyword_count, ONLY use keywords that are EXPLICITLY stated in the constraint text. NEVER add synonyms, antonyms, or inferred words. If the constraint says "treat X as 'inevitable'", the ONLY keyword is "inevitable" — do NOT add "unlikely" or any other word.

## Examples

- "Must end with a consonant" → `{"check_type": "format_check", "pattern": "[bcdfghjklmnpqrstvwxyz]\\s*$", "case_insensitive": true, "explanation": "Last character must be a consonant"}`
- "No punctuation other than commas and periods" → `{"check_type": "punctuation_whitelist", "keyword": ",.", "explanation": "Only commas and periods allowed as punctuation"}`
- "Sorted alphabetically by name" → `{"check_type": "alphabetical_order", "pattern": "item", "explanation": "Items must be in alphabetical order"}`
- "Do not repeat any word twice" → `{"check_type": "no_repeat_words", "explanation": "No content words may be repeated"}`
- "Include at least one word beginning with a vowel" → `{"check_type": "format_check", "pattern": "\\b[aeiou]\\w+", "target_value": 1, "operator": "gte", "case_insensitive": true, "explanation": "At least one word starting with a vowel"}`
- "The measurement unit g exactly 5 times" → `{"check_type": "keyword_count", "keyword": " g ", "target_value": 5, "operator": "eq", "explanation": "The unit 'g' (with spaces) must appear exactly 5 times"}`

## Output format

```json
{
  "checks": [
    {
      "constraint_id": "C1",
      "check_type": "word_count",
      "pattern": null,
      "target_value": 200,
      "operator": "eq",
      "keyword": null,
      "case_insensitive": true,
      "explanation": "Count words and verify exactly 200"
    }
  ]
}
```

Return ONLY the JSON object. No markdown fences, no extra text.
"""


def build_check_gen_messages(
    prompt_id: str,
    constraints: list[dict],
    response_text: str | None = None,
) -> list[dict]:
    lines = []
    for c in constraints:
        lines.append(
            f"  - {c['id']}: \"{c['text']}\" "
            f"[verifiable: {c['verifiable_type']}, target: {c.get('measurable_target', 'N/A')}, "
            f"format: {c['format_type']}]"
        )
    user_msg = (
        f"Generate programmatic check specs for these constraints.\n\n"
        f"**Prompt ID**: {prompt_id}\n\n"
        f"**Constraints**:\n" + "\n".join(lines) + "\n\n"
    )
    if response_text:
        excerpt = response_text[:3000]
        if len(response_text) > 3000:
            excerpt += "\n... (truncated)"
        user_msg += f"**Response excerpt** (for context on structure/format):\n{excerpt}\n\n"
    user_msg += "Return ONLY the JSON object — no markdown fences, no extra text."
    return [{"role": "user", "content": user_msg}]


# ─────────────────────────────────────────────────────────────────────────────
# Prompt B: Section extraction for local-scope constraints
# ─────────────────────────────────────────────────────────────────────────────

SECTION_EXTRACT_SYSTEM = r"""You are a section locator. Given a constraint, its check details, a numbered response, and a structure map, return the LINE RANGE containing the section the constraint targets.

## Rules
1. Return start_line and end_line (1-indexed, inclusive).
2. For named sections ("the manifest", "the summary", "the introduction"), return lines from the section header through its last content line (up to the next section header or end of response).
3. For code-fenced content (```json, ```csv, ```xml), INCLUDE the fence lines so parsers can detect the format.
4. For "the Nth item" constraints (e.g. "the third ingredient"), return ONLY that single item's line(s).
5. For whole-response constraints, return line 1 through the last line.
6. When the constraint targets structured data (JSON manifest, CSV table, code block), prefer the code block over prose sections.
7. ALWAYS prefer too many lines over too few — a broader range is safer than missing content.
8. Use the structure map to quickly identify section boundaries and code blocks.

## Output format (JSON with numbers only — no text content needed)
{"start_line": <int>, "end_line": <int>, "scope": "local" or "global"}

Return ONLY the JSON object. No markdown fences, no extra text.
"""


def _build_response_structure(response_text: str) -> str:
    """Build a structure map with line numbers for the LLM."""
    lines = response_text.split("\n")
    parts: list[str] = []
    in_code = False
    code_start = -1
    code_lang = ""

    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_start = i
                code_lang = stripped[3:].strip() or "code"
            else:
                parts.append(f"  Lines {code_start}-{i}: Code block ({code_lang})")
                in_code = False
            continue
        if in_code:
            continue
        if re.match(r"^\*\*[^*]+\*\*\s*$", stripped):
            parts.append(f"  Line {i}: Section header: {stripped}")
        elif re.match(r"^#{1,4}\s+", stripped):
            parts.append(f"  Line {i}: Section header: {stripped}")
        elif re.match(r"^\|.*\|.*\|", stripped) and not re.match(r"^\|[\s\-:|]+\|$", stripped):
            if not parts or "Table row" not in parts[-1]:
                parts.append(f"  Line {i}: Table starts")
        elif re.match(r"^\s*[-*•]\s", stripped) or re.match(r"^\s*\d+[.)]\s", stripped):
            if not parts or "List item" not in parts[-1]:
                parts.append(f"  Line {i}: List items start")

    return "Response structure:\n" + "\n".join(parts) if parts else "Response structure: flat text (no clear sections)"


def build_section_extract_messages(
    constraint_id: str,
    constraint_text: str,
    check_type: str,
    response_text: str,
    *,
    target_value: int | None = None,
    operator: str | None = None,
    keyword: str | None = None,
    structure_map: str = "",
) -> list[dict]:
    check_detail = f"**Check**: {check_type}"
    if target_value is not None and operator:
        check_detail += f" (operator: {operator}, target: {target_value})"
    if keyword:
        check_detail += f" (keyword: {keyword})"

    lines = response_text.split("\n")
    numbered = "\n".join(f"{i+1:>4}| {line}" for i, line in enumerate(lines))

    user_msg = (
        f"Locate the section for this constraint.\n\n"
        f"**Constraint**: {constraint_id}: \"{constraint_text}\"\n"
        f"{check_detail}\n\n"
        f"{structure_map}\n\n"
        f"**Numbered response** ({len(lines)} lines):\n{numbered}\n\n"
        f"Return the line range as JSON — just start_line, end_line, scope."
    )
    return [{"role": "user", "content": user_msg}]


# ─────────────────────────────────────────────────────────────────────────────
# Prompt C: LLM override verification
# ─────────────────────────────────────────────────────────────────────────────

OVERRIDE_SYSTEM = r"""You are an **Independent Constraint Verification Judge**. You receive constraints, their programmatic check results, and the ACTUAL response text. Your job is to **independently verify** each constraint by reading the response yourself — do NOT blindly trust or blindly reject the programmatic result.

## Your verification process

For EACH constraint:
1. **Read the constraint carefully.** Understand exactly what it requires.
2. **Read the ACTUAL response text.** Find the specific part relevant to the constraint.
3. **Verify the constraint yourself** by examining the response directly:
   - For CSV columns: look at the ACTUAL header row in the response — check exact column names, exact delimiters (commas), exact count.
   - For counts (words, sentences, items, rows): count them yourself in the response.
   - For keywords/forbidden words: search the response text yourself.
   - For format constraints: check the actual structure in the response.
   - For per-item constraints: examine each individual item in the response.
4. **Compare your finding with the programmatic result.** Agree or disagree based on YOUR independent reading.

## Critical rules

1. **Always cite concrete evidence from the response.** Quote actual text, actual headers, actual counts.
2. **For CSV/table column checks**: Look at the ACTUAL header row character by character. Commas are delimiters. "session,summary take away 1" has TWO columns, not "session" and "summary" and "take away 1" as three.
3. **For format checks**: The programmatic system uses real parsers (json.loads, csv.reader, xml.etree). If it says the format is invalid, verify the actual text.
4. **Do NOT reason only from the constraint text.** You MUST look at the actual response to verify.
5. **If the programmatic evidence shows specific data** (e.g. "Header: ['session', 'summary take away 1']"), verify that evidence against the raw response.

## Output format

Return a JSON object:
```json
{
  "overrides": [
    {
      "constraint_id": "C1",
      "final_passed": true,
      "overridden": false,
      "justification": "Verified: the response header row is 'session,summary,take away 1,...' with 5 comma-separated columns matching the constraint."
    }
  ]
}
```

Return ONLY the JSON object. No markdown fences, no extra text.
"""


VERDICT_FIX_SYSTEM = r"""You are a **Verdict Consistency Checker**. You receive LLM verification results where the boolean verdict (final_passed) may contradict the written justification. Your job is to read each justification and determine what the correct verdict should be.

## Rules

1. Read the justification carefully. What does the text actually conclude — PASS or FAIL?
2. If the justification says the constraint is satisfied/met/correct → verdict should be PASS (true).
3. If the justification says the constraint is violated/not met/failed → verdict should be FAIL (false).
4. If the justification is ambiguous or mixed, keep the original verdict.
5. Only change the verdict if there is a CLEAR contradiction.

## Output format

Return a JSON object:
```json
{
  "fixes": [
    {
      "constraint_id": "C1",
      "correct_passed": true,
      "changed": false,
      "reason": "Justification and verdict are consistent."
    }
  ]
}
```

Return ONLY the JSON object. No markdown fences, no extra text.
"""


def build_verdict_fix_messages(
    overrides: list[dict],
) -> list[dict]:
    block = json.dumps(overrides, indent=2, ensure_ascii=False)
    user_msg = (
        f"Check these LLM verification results for verdict/justification contradictions.\n\n"
        f"**Results**:\n```json\n{block}\n```\n\n"
        f"For each, determine the CORRECT verdict based on the justification text.\n"
        f"Return ONLY the JSON object — no markdown fences, no extra text."
    )
    return [{"role": "user", "content": user_msg}]


RECONCILE_SYSTEM = r"""You are the **Final Reconciliation Judge**. You receive TWO independent verification results for each constraint:

1. **Programmatic Check** — automated code that counts words, parses CSV/JSON, checks patterns using real parsers.
2. **LLM Analysis** — an LLM that independently read the response and verified the constraint.

Your job is to look at BOTH results and make the FINAL verdict for each constraint.

## Decision rules

1. **If both agree** — use that verdict. Both checks confirming the same result is strong evidence.
2. **If they disagree** — you must decide who is right by examining the evidence:
   - For **exact counts** (word_count, sentence_count, char_count, line_count, paragraph_count, keyword_count, forbidden_letter, forbidden_word): the programmatic check uses real counters, but the section extraction or the programmatic check might not be trivial so, pls count everything precisely, EX: "I am a boy" count it like 1- I 2-am 3-a 4-boy. same for other counting things.
   - For **format validation** (csv_valid, json_valid, xml_valid, csv_column_names, table_dimensions): the programmatic check uses real parsers (csv.reader, json.loads, xml.etree). If it says "header has 3 columns" or "JSON parse failed", please validate it properly and think properly and answer with proper justification and context.
   - For **contextual/semantic checks** (format_check, per_item_count on complex items, ending_pattern, starting_letter): the LLM understands context better. Lean toward the LLM unless the programmatic evidence is very clear.
3. **Always cite WHY** you chose one over the other in your justification properly detailed way.

## Output format

```json
{
  "reconciliations": [
    {
      "constraint_id": "C1",
      "final_passed": true,
      "source": "agreed_pass",
      "justification": "Both checks confirm 200 words within the ±5% margin."
    }
  ]
}
```

source must be one of: "agreed_pass", "agreed_fail", "prog_trusted", "llm_trusted"

Return ONLY the JSON object. No markdown fences, no extra text.
"""


def build_reconcile_messages(
    prompt_id: str,
    prompt_text: str,
    constraints_dual: list[dict],
    response_text: str,
) -> list[dict]:
    block = json.dumps(constraints_dual, indent=2, ensure_ascii=False)
    user_msg = (
        f"Reconcile these dual-check results into final verdicts.\n\n"
        f"**Prompt ID**: {prompt_id}\n\n"
        f"**Original Prompt**:\n{prompt_text}\n\n"
        f"**Dual-Check Results** ({len(constraints_dual)} constraints):\n"
        f"```json\n{block}\n```\n\n"
        f"**Response**:\n{response_text}\n\n"
        f"Read the original prompt, the response, and BOTH check results above. "
        f"Then determine the correct final verdict for each constraint.\n"
        f"Return ONLY the JSON object — no markdown fences, no extra text."
    )
    return [{"role": "user", "content": user_msg}]


def build_override_messages(
    prompt_id: str,
    prompt_text: str,
    constraints_with_results: list[dict],
    response_text: str,
) -> list[dict]:
    results_block = json.dumps(constraints_with_results, indent=2, ensure_ascii=False)
    user_msg = (
        f"Verify these programmatic check results and override if needed.\n\n"
        f"**Prompt ID**: {prompt_id}\n\n"
        f"**Original Prompt**:\n{prompt_text}\n\n"
        f"**Constraint Results**:\n```json\n{results_block}\n```\n\n"
        f"**Response**:\n{response_text}\n\n"
        f"Return ONLY the JSON object — no markdown fences, no extra text."
    )
    return [{"role": "user", "content": user_msg}]


# ─────────────────────────────────────────────────────────────────────────────
# Prompt D: Semantic evaluation
# ─────────────────────────────────────────────────────────────────────────────

SEMANTIC_EVAL_SYSTEM = r"""You are a **Semantic Constraint Evaluator**. You receive constraints that cannot be checked programmatically (they require human/LLM judgment) along with a model response. Your job is to evaluate whether each constraint is satisfied.

## What counts as semantic

These are constraints about tone, style, content quality, thematic coverage, audience awareness, creativity, accuracy, persona, etc. — things that require understanding meaning, not just counting or pattern matching.

## Rules

1. Be strict but fair. A constraint fails only if the response clearly violates or ignores it.
2. Cite concrete evidence from the response in your justification.
3. Do NOT evaluate constraints that are programmatically verifiable — those are handled separately.
4. Provide a 1-2 sentence justification for each verdict.

## Output format

Return a JSON object:
```json
{
  "evaluations": [
    {
      "constraint_id": "C2",
      "passed": true,
      "justification": "The response uses formal academic register throughout, with domain-appropriate terminology."
    }
  ]
}
```

Return ONLY the JSON object. No markdown fences, no extra text.
"""


def build_semantic_eval_messages(
    prompt_id: str,
    prompt_text: str,
    constraints: list[dict],
    response_text: str,
) -> list[dict]:
    c_lines = "\n".join(
        f"  - {c['id']}: \"{c['text']}\"" for c in constraints
    )
    user_msg = (
        f"Evaluate whether the response satisfies these semantic constraints.\n\n"
        f"**Prompt ID**: {prompt_id}\n\n"
        f"**Original Prompt**:\n{prompt_text}\n\n"
        f"**Constraints to evaluate**:\n{c_lines}\n\n"
        f"**Response**:\n{response_text}\n\n"
        f"Return ONLY the JSON object — no markdown fences, no extra text."
    )
    return [{"role": "user", "content": user_msg}]


# ─────────────────────────────────────────────────────────────────────────────
# Prompt E2: Unit splitting — LLM-assisted per-item extraction for Tier B fallback
# ─────────────────────────────────────────────────────────────────────────────

UNIT_SPLIT_SYSTEM = r"""You are a **Text Unit Splitter**. Given a response and a unit type (e.g. "row", "exchange", "turn", "session"), extract each individual unit as a separate text block.

## Rules

1. Return EVERY instance of the specified unit found in the response.
2. Return the actual text content of each unit — not line numbers.
3. Strip leading/trailing whitespace from each unit but preserve internal formatting.
4. For table/CSV rows: return ONLY data rows (exclude headers, separators, and code fences).
5. For dialogue exchanges/turns: each unit is one speaker's complete turn (all their text until the next speaker).
6. For sessions/sections: each unit is the full content under that session/section heading.
7. If you cannot identify any units of the requested type, return an empty array.
8. Do NOT add any content that isn't in the original response.

## Output format

```json
{
  "units": [
    "text of first unit",
    "text of second unit",
    ...
  ],
  "unit_count": <int>
}
```

Return ONLY the JSON object. No markdown fences, no extra text.
"""


def build_unit_split_messages(
    constraint_text: str,
    unit_type: str,
    response_text: str,
) -> list[dict]:
    user_msg = (
        f"Split the following response into individual **{unit_type}** units.\n\n"
        f"**Constraint context**: \"{constraint_text}\"\n"
        f"**Unit to extract**: each {unit_type}\n\n"
        f"**Response**:\n{response_text}\n\n"
        f"Return ONLY the JSON object with the \"units\" array."
    )
    return [{"role": "user", "content": user_msg}]


# ─────────────────────────────────────────────────────────────────────────────
# Prompt F: Branch selection — determine which branch(es) the response followed
# ─────────────────────────────────────────────────────────────────────────────

BRANCH_SELECT_SYSTEM = r"""You are a **Branch Selector** for conditional constraint evaluation.

A prompt's constraints include conditional branches: mutually exclusive paths
that the response may follow. Your job is to determine **which branch
condition** the response actually satisfies for each branch group.

## Rules

1. For each branch group, read the condition and the possible branch
   conditions. Examine the response and decide which ONE branch condition
   best matches what the response actually did.
2. If the response partially matches multiple branches, pick the **dominant**
   one — the branch whose constraints the response most clearly attempted
   to satisfy.
3. If no branch clearly matches (the response ignores the conditional
   entirely), return `"none"` for that group.

## Output format

Return a JSON object:

```json
{
  "selections": [
    {
      "branch_group": "BG1",
      "selected_condition": "the exact branch_condition string of the chosen branch",
      "justification": "brief reason"
    }
  ]
}
```

Return ONLY the JSON object — no markdown fences, no extra text.
"""


def build_branch_select_messages(
    prompt_id: str,
    prompt_text: str,
    branch_groups: list[dict],
    response_text: str,
) -> list[dict]:
    """Build the user message for branch selection.

    branch_groups is a list of dicts, each with:
      - group: str (e.g. "BG1")
      - condition_text: str (the COND node's text)
      - branches: list of {condition: str, node_ids: list[str], node_texts: list[str]}
    """
    groups_text = ""
    for bg in branch_groups:
        groups_text += f"\n### Branch Group: {bg['group']}\n"
        groups_text += f"**Condition**: {bg['condition_text']}\n"
        groups_text += "**Possible branches**:\n"
        for b in bg["branches"]:
            ids_str = ", ".join(b["node_ids"])
            texts_str = "; ".join(b["node_texts"])
            groups_text += f'  - When: "{b["condition"]}" → [{ids_str}]: {texts_str}\n'

    user_msg = (
        f"Determine which branch the response followed for each group.\n\n"
        f"**Prompt ID**: {prompt_id}\n\n"
        f"**Original Prompt**:\n{prompt_text}\n\n"
        f"**Branch Groups**:\n{groups_text}\n\n"
        f"**Response**:\n{response_text}\n\n"
        f"Return ONLY the JSON object — no markdown fences, no extra text."
    )
    return [{"role": "user", "content": user_msg}]
