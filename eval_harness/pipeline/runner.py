"""Single-prompt orchestration: decompose → verify → build graph → classify."""

from __future__ import annotations

import asyncio
import logging
import re

from pydantic import ValidationError

from eval_harness.graph.builder import (
    GraphValidationError,
    build_graph,
    validate_graph,
)
from eval_harness.graph.classifier import classify
from eval_harness.llm.client import LLMClient
from eval_harness.models import Constraint, Edge
from eval_harness.models.graph import ConstraintGraph
from eval_harness.prompts.decompose import (
    SYSTEM_PROMPT as DECOMPOSE_SYSTEM,
    build_decompose_messages,
)
from eval_harness.prompts.verify import (
    SYSTEM_PROMPT as VERIFY_SYSTEM,
    build_verify_messages,
)
from eval_harness.prompts.judge import (
    SYSTEM_PROMPT as JUDGE_SYSTEM,
    build_judge_messages,
)

logger = logging.getLogger(__name__)

_NODE_TYPE_ALIASES = {
    "constraint": "action",
    "requirement": "action",
    "guard": "condition",
    "if": "condition",
}


_VERIFIABLE_ALIASES = {
    "semantic": "None (Semantic Only)",
    "semantic only": "None (Semantic Only)",
    "none": "None (Semantic Only)",
    "length": "Length/Count",
    "count": "Length/Count",
    "length/count": "Length/Count",
    "keywords": "Keywords/Lexical",
    "lexical": "Keywords/Lexical",
    "keywords/lexical": "Keywords/Lexical",
}

_FORMAT_ALIASES = {
    "none": "None",
    "table": "Tables (Markdown)",
    "markdown table": "Tables (Markdown)",
    "csv": "Structured Data (CSV)",
    "json": "Structured Data (JSON)",
    "xml": "Structured Data (XML)",
    "yaml": "Structured Data (YAML)",
    "bullet": "Lists (Bulleted)",
    "bulleted": "Lists (Bulleted)",
    "numbered": "Lists (Numbered)",
    "step-by-step": "Lists (Step-by-step)",
}


def _normalize_constraint(c: dict) -> None:
    """Fix common LLM mistakes in constraint dicts before Pydantic validation."""
    nt = c.get("node_type", "")
    if isinstance(nt, str):
        c["node_type"] = _NODE_TYPE_ALIASES.get(nt.lower(), nt)

    for key in ("branch_group", "branch_condition", "activation_basis", "measurable_target"):
        if c.get(key) in ("null", "None", ""):
            c[key] = None

    vt = c.get("verifiable_type", "")
    if isinstance(vt, str):
        c["verifiable_type"] = _VERIFIABLE_ALIASES.get(vt.lower(), vt)
    if "verifiable_type" not in c:
        c["verifiable_type"] = "None (Semantic Only)"

    ft = c.get("format_type", "")
    if isinstance(ft, str):
        c["format_type"] = _FORMAT_ALIASES.get(ft.lower(), ft)
    if "format_type" not in c:
        c["format_type"] = "None"

    if "measurable_target" not in c:
        c["measurable_target"] = None


def _normalize_edge(e: dict) -> None:
    """Fix common LLM mistakes in edge dicts before Pydantic validation."""
    if "from" in e and "source" not in e:
        e["source"] = e.pop("from")
    if "to" in e and "target" not in e:
        e["target"] = e.pop("to")


_LOWER_BOUND_RE = re.compile(
    r"(?:at\s+least|more\s+than|minimum|no\s+fewer\s+than|>=?)\s*(\d+)\s*(\w+)",
    re.IGNORECASE,
)
_UPPER_BOUND_RE = re.compile(
    r"(?:at\s+most|less\s+than|fewer\s+than|maximum|no\s+more\s+than|<=?)\s*(\d+)\s*(\w+)",
    re.IGNORECASE,
)


def _dedup_range_constraints(phase2: dict) -> dict:
    """Merge over-split numeric range constraints.

    Detects pairs like C2='>=400 words' + C3='<=405 words' and merges
    them into a single '400-405 words' node, redirecting edges.
    """
    constraints = phase2.get("constraints", [])
    edges = phase2.get("edges", [])

    lower_bounds: dict[str, tuple[int, int, dict]] = {}
    upper_bounds: dict[str, tuple[int, int, dict]] = {}

    for i, c in enumerate(constraints):
        if c.get("node_type") != "action":
            continue
        text = c.get("text", "")
        lm = _LOWER_BOUND_RE.search(text)
        if lm:
            lower_bounds[lm.group(2).lower()] = (i, int(lm.group(1)), c)
        um = _UPPER_BOUND_RE.search(text)
        if um:
            upper_bounds[um.group(2).lower()] = (i, int(um.group(1)), c)

    to_remove: set[str] = set()
    for metric in lower_bounds:
        if metric not in upper_bounds:
            continue
        li, lv, lc = lower_bounds[metric]
        ui, uv, uc = upper_bounds[metric]
        if li == ui:
            continue
        keep_id = lc["id"]
        remove_id = uc["id"]
        lc["text"] = f"{lv}-{uv} {metric}"
        to_remove.add(remove_id)
        for e in edges:
            if e.get("source") == remove_id:
                e["source"] = keep_id
            if e.get("target") == remove_id:
                e["target"] = keep_id

    if to_remove:
        phase2["constraints"] = [c for c in constraints if c.get("id") not in to_remove]
        phase2["edges"] = [e for e in edges if e["source"] != e["target"]]
        logger.info("Dedup merged %d range-split constraints: %s", len(to_remove), to_remove)

    return phase2


async def process_prompt(
    client: LLMClient,
    prompt_id: str,
    prompt_text: str,
) -> ConstraintGraph:
    """Process a single prompt through decompose → verify → build → classify.

    Raises on unrecoverable errors (unlike the batch runner which returns None).
    """
    msgs = build_decompose_messages(prompt_id, prompt_text)
    phase1 = await client.call(DECOMPOSE_SYSTEM, msgs, max_tokens=16384)

    try:
        msgs = build_verify_messages(prompt_id, prompt_text, phase1)
        phase2 = await client.call(VERIFY_SYSTEM, msgs)
    except Exception:
        logger.warning("Phase 2 failed for %s, using Phase 1 output", prompt_id)
        phase2 = phase1

    phase2 = _dedup_range_constraints(phase2)

    for c in phase2.get("constraints", []):
        _normalize_constraint(c)
    for e in phase2.get("edges", []):
        _normalize_edge(e)

    constraints = [Constraint(**c) for c in phase2["constraints"]]
    edges = [Edge(**e) for e in phase2["edges"]]
    justification = phase2.get("justification", "")

    cg = ConstraintGraph(
        prompt_id=prompt_id,
        constraints=constraints,
        edges=edges,
        justification=justification,
    )

    G = build_graph(cg)
    violations = validate_graph(G)
    if violations:
        logger.warning(
            "Graph violations for %s (proceeding anyway):\n%s",
            prompt_id,
            "\n".join(f"  - {v}" for v in violations),
        )

    result = classify(G)
    cg.classification = result

    logger.info(
        "Done %s → %s (total=%d, max_eval=%d)",
        prompt_id,
        [l.value for l in result.structure_labels],
        result.counts.total_constraints,
        result.counts.max_evaluable,
    )
    return cg


def _serialize_candidate(cg: ConstraintGraph) -> dict:
    """Serialize a ConstraintGraph to a dict suitable for the judge prompt."""
    return {
        "constraints": [c.model_dump(mode="json") for c in cg.constraints],
        "edges": [e.model_dump(mode="json") for e in cg.edges],
        "structure_labels": [
            lbl.value for lbl in cg.classification.structure_labels
        ],
        "counts": cg.classification.counts.model_dump(mode="json"),
        "justification": cg.justification,
    }


async def _safe_process(
    client: LLMClient, prompt_id: str, prompt_text: str, run_idx: int
) -> ConstraintGraph | None:
    """Wrapper that catches errors so asyncio.gather doesn't abort all runs."""
    try:
        return await process_prompt(client, prompt_id, prompt_text)
    except Exception:
        logger.exception("Generation %d failed for %s", run_idx, prompt_id)
        return None


async def process_prompt_best_of_n(
    client: LLMClient,
    prompt_id: str,
    prompt_text: str,
    n: int = 3,
) -> tuple[ConstraintGraph, list[ConstraintGraph], str]:
    """Run the pipeline N times concurrently, then use a judge to pick the best.

    Returns (best_graph, all_candidates, judge_justification).
    When n=1 or only one candidate succeeds, the judge step is skipped.
    """
    tasks = [
        _safe_process(client, prompt_id, prompt_text, i)
        for i in range(n)
    ]
    raw_results = await asyncio.gather(*tasks)
    candidates = [cg for cg in raw_results if cg is not None]

    if not candidates:
        raise RuntimeError(f"All {n} generations failed for {prompt_id}")

    if len(candidates) == 1:
        return candidates[0], candidates, "Only 1 generation succeeded — no judge needed."

    serialized = [_serialize_candidate(cg) for cg in candidates]
    msgs = build_judge_messages(prompt_id, prompt_text, serialized)

    try:
        judge_output = await client.call(JUDGE_SYSTEM, msgs)
        best_idx = int(judge_output.get("best_index", 0))
        justification = judge_output.get("justification", "No justification provided.")

        if best_idx < 0 or best_idx >= len(candidates):
            logger.warning(
                "Judge returned out-of-range index %d (have %d candidates), defaulting to 0",
                best_idx, len(candidates),
            )
            best_idx = 0
    except Exception:
        logger.exception("Judge call failed for %s, defaulting to candidate 0", prompt_id)
        best_idx = 0
        justification = "Judge call failed — defaulted to first candidate."

    logger.info(
        "Judge picked candidate %d of %d for %s",
        best_idx + 1, len(candidates), prompt_id,
    )
    return candidates[best_idx], candidates, justification
