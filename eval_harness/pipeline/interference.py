"""Standalone constraint interference classifier.

Takes a ConstraintGraph (from the structure analysis), generates valid pairs
(respecting conditional/branch semantics), sends them to the LLM, and derives
a prompt-level interference label from worst-case pair results.
"""

from __future__ import annotations

import logging

from pydantic import ValidationError

from eval_harness.llm.client import LLMClient
from eval_harness.models.constraint import Constraint, NodeType
from eval_harness.models.graph import ConstraintGraph
from eval_harness.models.interference import (
    InterferenceResult,
    InterferenceType,
    PairInterference,
)
from eval_harness.prompts.interference import (
    SYSTEM_PROMPT,
    build_classify_messages,
    generate_valid_pairs,
)

logger = logging.getLogger(__name__)

_TYPE_ALIASES: dict[str, str] = {
    "compatible": "Compatible",
    "tension": "Tension",
    "contradictory": "Contradictory",
    "conflict": "Contradictory",
    "conflicting": "Contradictory",
    "tense": "Tension",
    "no conflict": "Compatible",
    "none": "Compatible",
    "n/a": "Compatible",
}


def _normalize_pair(p: dict) -> None:
    """Fix common LLM output quirks before Pydantic validation."""
    it = p.get("interference_type", "")
    if isinstance(it, str):
        p["interference_type"] = _TYPE_ALIASES.get(it.lower().strip(), it)

    if "node_a" in p and "constraint_a" not in p:
        p["constraint_a"] = p.pop("node_a")
    if "node_b" in p and "constraint_b" not in p:
        p["constraint_b"] = p.pop("node_b")
    if "a" in p and "constraint_a" not in p:
        p["constraint_a"] = p.pop("a")
    if "b" in p and "constraint_b" not in p:
        p["constraint_b"] = p.pop("b")


def _derive_prompt_label(pairs: list[PairInterference]) -> InterferenceType:
    """Derive worst-case prompt-level label from all pairs."""
    for p in pairs:
        if p.interference_type == InterferenceType.CONTRADICTORY:
            return InterferenceType.CONTRADICTORY
    for p in pairs:
        if p.interference_type == InterferenceType.TENSION:
            return InterferenceType.TENSION
    return InterferenceType.COMPATIBLE


async def classify_interference(
    client: LLMClient,
    cg: ConstraintGraph,
    prompt_text: str,
) -> InterferenceResult:
    """Run interference classification on a constraint graph.

    Handles conditional constraints by:
    - Skipping CONDITION nodes (triggers, not evaluable constraints)
    - Skipping mutually exclusive pairs (same branch group, different condition)
    - Annotating each pair with its co-activation status (always/conditional)
    """
    evaluable = [c for c in cg.constraints if c.node_type != NodeType.CONDITION]

    if len(evaluable) < 2:
        return InterferenceResult(
            prompt_id=cg.prompt_id,
            pairs=[],
            prompt_label=InterferenceType.COMPATIBLE,
            worst_case_label=InterferenceType.COMPATIBLE,
            tension_count=0,
            contradictory_count=0,
            compatible_count=0,
            total_pairs=0,
            skipped_exclusive_pairs=0,
        )

    msgs, skipped = build_classify_messages(
        cg.prompt_id, prompt_text, cg.constraints,
    )
    raw = await client.call(SYSTEM_PROMPT, msgs, max_tokens=8192)

    raw_pairs = raw.get("pairs", [])
    for p in raw_pairs:
        _normalize_pair(p)

    valid_pairs_map = {}
    for a, b, co in generate_valid_pairs(cg.constraints):
        valid_pairs_map[(a.id, b.id)] = co
        valid_pairs_map[(b.id, a.id)] = co

    validated: list[PairInterference] = []
    for p in raw_pairs:
        try:
            ca = p.get("constraint_a", "")
            cb = p.get("constraint_b", "")
            co = valid_pairs_map.get((ca, cb), "always")
            p["co_activation"] = co
            validated.append(PairInterference(**p))
        except (ValidationError, KeyError, TypeError) as exc:
            logger.warning("Skipping malformed pair: %s — %s", p, exc)

    prompt_label = _derive_prompt_label(validated)

    tension_count = sum(
        1 for p in validated if p.interference_type == InterferenceType.TENSION
    )
    contradictory_count = sum(
        1 for p in validated if p.interference_type == InterferenceType.CONTRADICTORY
    )
    compatible_count = sum(
        1 for p in validated if p.interference_type == InterferenceType.COMPATIBLE
    )

    return InterferenceResult(
        prompt_id=cg.prompt_id,
        pairs=validated,
        prompt_label=prompt_label,
        worst_case_label=prompt_label,
        tension_count=tension_count,
        contradictory_count=contradictory_count,
        compatible_count=compatible_count,
        total_pairs=len(validated),
        skipped_exclusive_pairs=skipped,
    )
