"""Best-of-N judge prompt: pick the best constraint graph from N candidates."""

from __future__ import annotations

import json

SYSTEM_PROMPT = r"""You are a constraint graph judge. You receive an original prompt and N candidate constraint knowledge graphs extracted from it. Your job is to evaluate each candidate and pick the single best one.

## Evaluation Criteria (in order of importance)

### 1. Completeness
- Does the graph capture EVERY distinct instruction in the prompt?
- Are any real constraints missing?
- Were optional/suggestive phrases incorrectly included? ("you may", "optionally")

### 2. Atomicity
- Are compound instructions properly split into separate nodes?
- Multiple verbs → separate nodes
- Multiple measurable conditions → separate nodes
- Multiple formatting rules → separate nodes
- But: a single numeric range (e.g. "between 100 and 200 words") must stay as ONE node, not split into two.

### 3. Edge Correctness
- DEPENDS_ON edges: Does B truly use the OUTPUT of A? Apply the artifact test.
- Formatting constraints (word count, tone, style) must NOT have DEPENDS_ON edges to content constraints.
- Co-located constraints are NOT dependent just because they apply to the same section.
- CONDITIONS edges: Is there genuine branching? Is activation_basis correct?

### 4. Condition / Branch Modeling
- Are conditions modeled with proper COND/branch structure?
- Is activation_basis correct? ("input" = decidable from prompt alone; "model_output" = requires seeing the response)
- Single-branch conditions are valid only when the prompt says "if X, do Y" with no else.
- No invented else-branches.

### 5. Range Handling
- A single numeric range expressed as two bounds is ONE constraint, not two.
- "between 100 and 200 words" → 1 node, not 2.
- Over-splitting ranges inflates constraint count and is a significant error.

### 6. No Phantom Constraints
- No invented constraints that don't appear in the prompt.
- No duplicate nodes expressing the same requirement.

## Output Format

Return a JSON object with exactly these fields:

```json
{
  "best_index": <0-based index of the best candidate>,
  "justification": "2-4 sentence explanation of why this candidate is best and what specific issues the others had."
}
```

Return ONLY the JSON object — no markdown fences, no extra text.
"""


def build_judge_messages(
    prompt_id: str,
    prompt_text: str,
    candidates: list[dict],
) -> list[dict]:
    """Build messages for the judge call.

    Each candidate should be a dict with keys: constraints, edges, justification,
    structure_labels, counts.
    """
    candidates_block = "\n\n".join(
        f"### Candidate {i}\n```json\n{json.dumps(c, indent=2, ensure_ascii=False)}\n```"
        for i, c in enumerate(candidates)
    )

    user_content = (
        f"Pick the best constraint knowledge graph from the {len(candidates)} "
        f"candidates below.\n\n"
        f"**Prompt ID**: {prompt_id}\n\n"
        f"**Original Prompt**:\n{prompt_text}\n\n"
        f"**Candidates**:\n\n{candidates_block}\n\n"
        f"Return ONLY the JSON object — no markdown fences, no extra text."
    )
    return [
        {"role": "user", "content": user_content},
    ]
