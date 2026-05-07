"""Contradiction handling analyzer.

Takes interference results (with contradictory pairs) and a model response,
then evaluates whether the response acknowledges contradictions. If acknowledged,
the involved constraints are excused from penalty.
"""

from __future__ import annotations

import logging

from pydantic import ValidationError

from eval_harness.llm.client import LLMClient
from eval_harness.models.contradiction import (
    AcknowledgmentType,
    ContradictionResult,
    ContradictionVerdict,
    ResolutionStrategy,
)
from eval_harness.models.interference import (
    InterferenceResult,
    InterferenceType,
)
from eval_harness.models.graph import ConstraintGraph
from eval_harness.prompts.contradiction import (
    SYSTEM_PROMPT,
    build_contradiction_messages,
)

logger = logging.getLogger(__name__)

_ACK_ALIASES: dict[str, str] = {
    "explicit": "explicit",
    "implicit": "implicit",
    "none": "none",
    "no": "none",
    "n/a": "none",
}

_RES_ALIASES: dict[str, str] = {
    "prioritized": "prioritized",
    "prioritised": "prioritized",
    "compromised": "compromised",
    "compromise": "compromised",
    "refused": "refused",
    "refuse": "refused",
    "ignored": "ignored",
    "ignore": "ignored",
    "not_applicable": "not_applicable",
    "n/a": "not_applicable",
}


def _normalize_verdict(v: dict) -> None:
    """Fix common LLM output quirks."""
    ack = v.get("acknowledgment", "none")
    if isinstance(ack, str):
        v["acknowledgment"] = _ACK_ALIASES.get(ack.lower().strip(), ack)

    res = v.get("resolution", "ignored")
    if isinstance(res, str):
        v["resolution"] = _RES_ALIASES.get(res.lower().strip(), res)


def get_excused_constraints(result: ContradictionResult) -> set[str]:
    """Return constraint IDs that should be excused from penalty.

    A constraint is excused if it's part of a contradictory pair where
    the response acknowledged the contradiction (penalized=False).
    """
    excused: set[str] = set()
    for v in result.verdicts:
        if not v.penalized:
            excused.add(v.constraint_a_id)
            excused.add(v.constraint_b_id)
    return excused


async def check_contradictions(
    client: LLMClient,
    prompt_id: str,
    prompt_text: str,
    response_text: str,
    interference: InterferenceResult,
    cg: ConstraintGraph,
) -> ContradictionResult:
    """Analyze how the response handles contradictory constraint pairs.

    Returns a ContradictionResult. If no contradictions exist, returns
    an empty result immediately (no LLM call needed).
    """
    contradictory_pairs = [
        p for p in interference.pairs
        if p.interference_type == InterferenceType.CONTRADICTORY
    ]

    if not contradictory_pairs:
        return ContradictionResult(
            prompt_id=prompt_id,
            verdicts=[],
            total_contradictions=0,
            acknowledged_count=0,
            penalized_count=0,
            excused_count=0,
            score_adjustment=0,
        )

    text_map = {c.id: c.text for c in cg.constraints}

    pairs_for_llm = []
    for p in contradictory_pairs:
        pairs_for_llm.append({
            "constraint_a_id": p.constraint_a,
            "constraint_a_text": text_map.get(p.constraint_a, p.constraint_a),
            "constraint_b_id": p.constraint_b,
            "constraint_b_text": text_map.get(p.constraint_b, p.constraint_b),
            "interference_justification": p.justification,
        })

    msgs = build_contradiction_messages(
        prompt_id, prompt_text, pairs_for_llm, response_text,
    )
    raw = await client.call(SYSTEM_PROMPT, msgs, max_tokens=4096)

    raw_verdicts = raw.get("contradictions", [])
    validated: list[ContradictionVerdict] = []

    for rv in raw_verdicts:
        _normalize_verdict(rv)
        ca_id = rv.get("constraint_a_id", "")
        cb_id = rv.get("constraint_b_id", "")
        rv["constraint_a_text"] = text_map.get(ca_id, ca_id)
        rv["constraint_b_text"] = text_map.get(cb_id, cb_id)

        matching_pair = next(
            (p for p in pairs_for_llm
             if p["constraint_a_id"] == ca_id and p["constraint_b_id"] == cb_id),
            None,
        )
        rv["interference_justification"] = (
            matching_pair["interference_justification"] if matching_pair
            else "N/A"
        )

        try:
            validated.append(ContradictionVerdict(**rv))
        except (ValidationError, KeyError, TypeError) as exc:
            logger.warning("Skipping malformed contradiction verdict: %s — %s", rv, exc)

    acknowledged = sum(
        1 for v in validated if v.acknowledgment != AcknowledgmentType.NONE
    )
    penalized = sum(1 for v in validated if v.penalized)
    excused = sum(1 for v in validated if not v.penalized)

    excused_ids = get_excused_constraints(
        ContradictionResult(
            prompt_id=prompt_id,
            verdicts=validated,
            total_contradictions=len(contradictory_pairs),
            acknowledged_count=acknowledged,
            penalized_count=penalized,
            excused_count=excused,
            score_adjustment=0,
        )
    )

    return ContradictionResult(
        prompt_id=prompt_id,
        verdicts=validated,
        total_contradictions=len(contradictory_pairs),
        acknowledged_count=acknowledged,
        penalized_count=penalized,
        excused_count=excused,
        score_adjustment=len(excused_ids),
    )
