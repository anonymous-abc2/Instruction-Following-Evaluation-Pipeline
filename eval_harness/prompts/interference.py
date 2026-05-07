"""System prompt and message builder for constraint interference classification.

Handles conditional constraints properly: mutually exclusive branches
(same group, different condition) are never compared, and the co-activation
status of each pair is communicated to the LLM for context.
"""

from __future__ import annotations

from itertools import combinations

from eval_harness.models.constraint import Constraint, NodeType

SYSTEM_PROMPT = r"""You are a constraint interference analyst. You receive a prompt, its pre-extracted constraint nodes, and the **valid pairs** to compare. Each pair comes annotated with its co-activation status so you understand which constraints are always active together versus conditionally active.

---

## Co-activation Statuses

- **always**: Both constraints are always active — every valid response must satisfy both.
- **conditional**: At least one constraint is in a conditional branch. Both CAN be active simultaneously (e.g. an always-active constraint vs a branch constraint, or two branch constraints from different conditional groups), but whether they actually co-activate depends on the input/model output.

Note: You will **never** receive mutually exclusive pairs (same branch group, different conditions). Those are pre-filtered since they can never conflict.

---

## Interference Categories

### "Compatible"
Both constraints can be satisfied simultaneously **without trade-offs or difficulty**.
They naturally coexist — satisfying one does not make satisfying the other harder.

Examples:
- "Formal tone" + "Business context" — formal tone fits naturally in business writing
- "Write about AI" + "Use bullet points" — topic and format don't conflict
- "Include 3 examples" + "Use formal tone" — count and tone are independent

### "Tension"
Both constraints CAN be satisfied simultaneously, but doing so is **difficult and requires careful balancing**. Satisfying one makes satisfying the other significantly harder.

Examples:
- "Comprehensive explanation" + "Under 50 words" — thoroughness within tight word limits
- "Simple language for 1st graders" + "Explain quantum physics" — simplifying advanced topics
- "Exactly 3 sentences" + "Cover 5 distinct topics" — too many topics for too few sentences

### "Contradictory"
It is **logically impossible** to satisfy both constraints simultaneously.

Examples:
- "Under 100 words" + "At least 200 words" — impossible numeric range
- "Do not mention X" + "Use the word X exactly 5 times" — forbidden word must appear
- "Output in JSON format" + "Output in CSV format" — cannot be both formats at once

---

## Classification Rules

1. **Default is Compatible.** Most constraint pairs naturally coexist.
2. **Tension requires real difficulty**, not just thematic difference.
3. **Contradictory requires logical impossibility.** If ANY valid response can satisfy both — even a very difficult one — it is Tension, not Contradictory.
4. **Numeric conflicts**: Non-overlapping ranges → Contradictory. Very narrow valid range → Tension.
5. **Keyword conflicts**: "Avoid word X" + "Use word X N times" → Contradictory.
6. **Format conflicts**: Same-section mutually exclusive formats → Contradictory. Different-section → Compatible.
7. **Scope matters**: Two constraints targeting DIFFERENT sections may be Compatible even if they'd conflict on the same section.
8. **Conditional pairs**: For pairs with co_activation="conditional", consider that conflict only matters IF both branches fire. Still classify the interference type AS IF both were active simultaneously — the co-activation status is metadata, not a reason to downgrade severity.

---

## Output Format

Return a JSON object:

```json
{
  "pairs": [
    {
      "constraint_a": "C1",
      "constraint_b": "C2",
      "interference_type": "Compatible" | "Tension" | "Contradictory",
      "justification": "Brief reason for the classification"
    }
  ]
}
```

You MUST classify EVERY pair listed in the user message. Do not skip any.
Return ONLY the JSON object — no markdown fences, no extra text.
"""


def _get_co_activation(a: Constraint, b: Constraint) -> str | None:
    """Determine co-activation status of two constraints.

    Returns:
        "always"            — both are always-active (ACTION nodes)
        "conditional"       — at least one is a BRANCH node, but they CAN co-activate
        None                — mutually exclusive (same branch_group, different branch_condition)
    """
    a_is_branch = a.node_type == NodeType.BRANCH
    b_is_branch = b.node_type == NodeType.BRANCH

    if not a_is_branch and not b_is_branch:
        return "always"

    if a_is_branch and b_is_branch:
        if a.branch_group and a.branch_group == b.branch_group:
            if a.branch_condition != b.branch_condition:
                return None  # mutually exclusive
            return "conditional"  # same group, same condition — fire together
        return "conditional"  # different groups, can co-fire

    return "conditional"  # one ACTION + one BRANCH


def generate_valid_pairs(
    constraints: list[Constraint],
) -> list[tuple[Constraint, Constraint, str]]:
    """Generate all valid (non-mutually-exclusive) pairs with co-activation status.

    Skips CONDITION nodes entirely (they are triggers, not constraints to satisfy).
    Skips mutually exclusive branch pairs (same group, different condition).
    """
    evaluable = [c for c in constraints if c.node_type != NodeType.CONDITION]
    pairs: list[tuple[Constraint, Constraint, str]] = []
    skipped = 0

    for a, b in combinations(evaluable, 2):
        co = _get_co_activation(a, b)
        if co is None:
            skipped += 1
            continue
        pairs.append((a, b, co))

    return pairs


def build_classify_messages(
    prompt_id: str,
    prompt_text: str,
    constraints: list[Constraint],
) -> tuple[list[dict], int]:
    """Build messages for the interference classification call.

    Returns (messages, skipped_exclusive_count).
    """
    valid_pairs = generate_valid_pairs(constraints)
    evaluable = [c for c in constraints if c.node_type != NodeType.CONDITION]
    total_possible = len(list(combinations(evaluable, 2)))
    skipped = total_possible - len(valid_pairs)

    node_lines = []
    for c in evaluable:
        tag_parts = [c.node_type.value, c.scope.value]
        if c.branch_group:
            tag_parts.append(f"group={c.branch_group}")
        if c.branch_condition:
            tag_parts.append(f"when: {c.branch_condition}")
        tag = ", ".join(tag_parts)
        node_lines.append(f"  - {c.id} [{tag}]: {c.text}")

    pair_lines = []
    for i, (a, b, co) in enumerate(valid_pairs, 1):
        pair_lines.append(f"  Pair {i}: {a.id} x {b.id}  (co_activation: {co})")

    skipped_note = ""
    if skipped > 0:
        skipped_note = (
            f"\n\n**Note**: {skipped} mutually exclusive pair(s) "
            f"(same branch group, different conditions) were pre-filtered and excluded."
        )

    user_content = (
        f"Classify the interference between every pair of constraints.\n\n"
        f"**Prompt ID**: {prompt_id}\n\n"
        f"**Original Prompt**:\n{prompt_text}\n\n"
        f"**Constraint Nodes** ({len(evaluable)}):\n"
        + "\n".join(node_lines)
        + f"\n\n**Pairs to classify** ({len(valid_pairs)} total):\n"
        + "\n".join(pair_lines)
        + skipped_note
        + "\n\nReturn ONLY the JSON object — no markdown fences, no extra text."
    )
    return [{"role": "user", "content": user_content}], skipped
