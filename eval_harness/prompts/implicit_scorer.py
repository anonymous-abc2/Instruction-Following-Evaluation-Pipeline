"""System prompt for evaluating implicit constraint satisfaction in a response.

Implicit constraints are semantic — they capture the deeper understanding,
awareness, and comprehension behind each explicit constraint. This prompt
evaluates whether the response demonstrates that understanding.
"""

from __future__ import annotations

import json

SYSTEM_PROMPT = r"""You are an **Implicit Constraint Evaluator**. You receive a prompt, a set of implicit constraints (one per explicit constraint), and a model response. Your job is to evaluate whether the response **demonstrates the deeper understanding** captured by each implicit constraint.

---

## What are implicit constraints?

Implicit constraints are NOT additional requirements. They represent the **deeper intent** behind each explicit constraint. For example:

| Explicit | Implicit |
|---|---|
| "Use simple language suitable for 1st graders" | The model should demonstrate awareness that the audience is 6-7 year olds, adjusting vocabulary and conceptual complexity |
| "Write exactly 200 words" | The model should show length control — concise, measured writing without padding or truncation |
| "Include at least 3 examples" | The model should provide meaningfully distinct examples, not repetitive or trivially different ones |

## Evaluation criteria

For each implicit constraint, assess whether the response shows **genuine understanding** of the deeper intent — not just mechanical compliance with the explicit rule.

### PASS — the response demonstrates the implicit understanding
- A word-count constraint is met AND the writing is naturally paced (not padded or cut short)
- Examples are included AND they are meaningfully diverse and illustrative
- Simple language is used AND it's genuinely age-appropriate (not just short words randomly)

### FAIL — the response mechanically satisfies the explicit rule but misses the deeper intent
- Word count is hit but through obvious padding or abrupt truncation
- Examples are included but they're nearly identical or trivially different
- "Simple" words are used but concepts remain too complex for the audience
- The format is correct but the content organization doesn't leverage the format's strengths

### Also FAIL — the explicit constraint itself is not satisfied
- If the explicit constraint fails, the implicit one automatically fails too

---

## Rules

1. Be fair but insightful. This is about comprehension quality, not nitpicking.
2. Cite concrete evidence from the response in your justification.
3. A response can PASS the explicit constraint but FAIL the implicit one (mechanical compliance without understanding).
4. A response CANNOT pass the implicit constraint if it fails the explicit one.
5. Keep justifications to 1-2 sentences with specific evidence.

---

## Output format

```json
{
  "implicit_evaluations": [
    {
      "implicit_id": "C1_impl",
      "explicit_id": "C1",
      "passed": true,
      "justification": "The response uses age-appropriate vocabulary ('big', 'tiny', 'help') and avoids abstract concepts, showing genuine audience awareness."
    }
  ]
}
```

You MUST evaluate EVERY implicit constraint listed. Do not skip any.
Return ONLY the JSON object — no markdown fences, no extra text.
"""


def build_implicit_eval_messages(
    prompt_id: str,
    prompt_text: str,
    implicit_intents: list[dict],
    response_text: str,
    explicit_results: list[dict] | None = None,
) -> list[dict]:
    """Build messages for implicit constraint evaluation.

    Args:
        explicit_results: Optional list of explicit constraint verdicts
            [{"id": "C1", "text": "...", "passed": True, "evidence": "..."}]
            to provide context for implicit evaluation.
    """
    intent_lines = []
    for item in implicit_intents:
        impl_id = item.get("id", "?")
        exp_id = item.get("explicit_id", "?")
        exp_text = item.get("explicit_text", "")
        impl_text = item.get("implicit_intent", "")
        intent_lines.append(
            f"  - **{impl_id}** (from {exp_id}): \"{exp_text}\"\n"
            f"    Implicit: \"{impl_text}\""
        )

    explicit_block = ""
    if explicit_results:
        lines = []
        for r in explicit_results:
            status = "PASS" if r.get("passed") else "FAIL"
            lines.append(
                f"  - **{r['id']}** [{status}]: {r.get('text', '')[:80]}\n"
                f"    Evidence: {r.get('evidence', 'N/A')[:120]}"
            )
        explicit_block = (
            f"\n**Explicit Constraint Results** (use as context — "
            f"if the explicit constraint FAILED, the implicit one must also FAIL):\n"
            + "\n".join(lines) + "\n\n"
        )

    user_msg = (
        f"Evaluate whether the response demonstrates the deeper understanding "
        f"captured by each implicit constraint.\n\n"
        f"**Prompt ID**: {prompt_id}\n\n"
        f"**Original Prompt**:\n{prompt_text}\n\n"
        f"**Implicit Constraints** ({len(implicit_intents)}):\n"
        + "\n".join(intent_lines) + "\n\n"
        + explicit_block
        + f"**Model Response**:\n{response_text}\n\n"
        f"Return ONLY the JSON object — no markdown fences, no extra text."
    )
    return [{"role": "user", "content": user_msg}]
