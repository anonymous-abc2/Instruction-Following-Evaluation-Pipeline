"""Mention position extraction: assign ordinal position to each constraint in the prompt."""

from __future__ import annotations

SYSTEM_PROMPT = r"""You are a **Constraint Position Analyst**.

Your job is to determine the ordinal mention position of each constraint
within the original prompt text.  Position 1 = first constraint mentioned,
position 2 = second, etc.

## What you receive

1. **Original Prompt** — the user's instruction.
2. **Constraints** — a list of constraints extracted from the prompt.
   Note: constraint text may be paraphrased or summarised — it may not
   appear verbatim in the prompt.

## Your task

For each constraint, determine where in the prompt it is first mentioned
or implied.  Match by semantic meaning, not exact text.

- If a constraint clearly appears early in the prompt, assign a lower
  position number.
- If multiple constraints are mentioned in the same sentence, assign
  them consecutive positions in left-to-right order.
- Conditional/branch constraints (COND*, B*) should be positioned where
  the condition or branch is first introduced.
- If you cannot determine a constraint's position (e.g. it is implicit
  and not mentioned anywhere), assign it the last position.

## Output format

Return a JSON object:

{
  "positions": [
    {"constraint_id": "C1", "position": 1},
    {"constraint_id": "C2", "position": 2},
    {"constraint_id": "C3", "position": 3}
  ]
}

## Rules

1. Every constraint in the input list MUST appear in the output.
2. Positions must be integers starting from 1.
3. No two constraints should share the same position — break ties by
   left-to-right order in the prompt.
4. Return ONLY the JSON object.  No markdown fences, no commentary.
"""


def build_position_messages(
    prompt_id: str,
    prompt_text: str,
    constraint_breakdown: str,
) -> list[dict]:
    """Build user message for mention-position extraction."""
    user_msg = (
        f"## Prompt ID: {prompt_id}\n\n"
        f"### Original Prompt\n{prompt_text}\n\n"
        f"### Constraints\n```\n{constraint_breakdown}\n```\n"
    )
    return [{"role": "user", "content": user_msg}]
