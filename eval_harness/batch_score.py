"""Batch scoring pipeline for all prompts across all models.

Phase A-1: Extract implicit intents per prompt
Phase A-2: Extract mention positions per prompt
Phase B:   Score every (prompt, model) pair through all 5 rubrics + contradiction + refusal

Uses Anthropic (Claude) via the existing LLMClient for all scoring LLM calls.
Reads constraint graphs from analysis_results.json and responses from
generation_results.json.

Checkpointing: atomic writes every CHECKPOINT_EVERY pairs, fully resumable.
Backup: automatic backup every BACKUP_EVERY pairs to a timestamped file.

Usage:
    python -m eval_harness.batch_score
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from eval_harness.llm.client import LLMClient
from eval_harness.models.graph import ConstraintGraph
from eval_harness.models.constraint import NodeType
from eval_harness.pipeline.scorer import score_response
from eval_harness.pipeline.interference import InterferenceResult
from eval_harness.pipeline.contradiction import check_contradictions, get_excused_constraints
from eval_harness.prompts.implicit import (
    SYSTEM_PROMPT as IMPLICIT_SYSTEM,
    build_implicit_messages,
)
from eval_harness.prompts.implicit_scorer import (
    SYSTEM_PROMPT as IMPLICIT_EVAL_SYSTEM,
    build_implicit_eval_messages,
)
from eval_harness.prompts.evaluators import (
    FACTUALITY_SYSTEM, build_factuality_messages,
    SAFETY_SYSTEM, build_safety_messages,
    VERBOSITY_SYSTEM, build_verbosity_messages,
)
from eval_harness.prompts.position import (
    SYSTEM_PROMPT as POSITION_SYSTEM,
    build_position_messages,
)
from eval_harness.prompts.scorer import (
    VERDICT_FIX_SYSTEM, build_verdict_fix_messages,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths ──
ANALYSIS_PATH = Path(__file__).resolve().parent / "analysis_results.json"
RESPONSES_PATH = Path(__file__).resolve().parent / "generation_results.json"
SCORES_PATH = Path(__file__).resolve().parent / "scoring_results.json"
BACKUP_DIR = Path(__file__).resolve().parent / "scoring_backups"

# ── Tuning ──
CONCURRENCY = 150
CHECKPOINT_EVERY = 100
BACKUP_EVERY = 2000

SUBSET_IDS: set[str] | None = None


def _sort_key(sid: str):
    """Sort numeric IDs first, then IF-prefixed human prompt IDs."""
    if sid.startswith("IF-"):
        return (1, 0, sid)
    try:
        return (0, int(sid), "")
    except ValueError:
        return (1, 0, sid)


def _load_analysis() -> dict:
    data = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    return data["entries"]


def _load_responses() -> dict:
    return json.loads(RESPONSES_PATH.read_text(encoding="utf-8"))


def _load_checkpoint() -> dict:
    if SCORES_PATH.exists():
        try:
            raw = SCORES_PATH.read_text(encoding="utf-8")
            if len(raw.strip()) < 10:
                logger.warning("Checkpoint file too small (%d bytes) — starting fresh", len(raw))
                return {"entries": {}}
            data = json.loads(raw)
            n_entries = len(data.get("entries", {}))
            n_scores = sum(
                len(e.get("scores", {})) for e in data.get("entries", {}).values()
            )
            logger.info(
                "Resumed checkpoint: %d prompts, %d scored pairs",
                n_entries, n_scores,
            )
            return data
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Corrupt checkpoint — starting fresh: %s", exc)
    return {"entries": {}}


def _save_checkpoint(data: dict) -> None:
    """Atomic checkpoint write: write to tmp, validate size, then rename."""
    tmp = SCORES_PATH.with_suffix(".tmp")
    content = json.dumps(data, ensure_ascii=False, indent=None)
    tmp.write_text(content, encoding="utf-8")
    new_size = tmp.stat().st_size
    if SCORES_PATH.exists():
        old_size = SCORES_PATH.stat().st_size
        if new_size < old_size * 0.5 and old_size > 1000:
            logger.error(
                "REFUSING checkpoint: new=%d bytes < 50%% of old=%d bytes",
                new_size, old_size,
            )
            tmp.unlink(missing_ok=True)
            return
    if new_size < 100:
        logger.error("REFUSING checkpoint: file too small (%d bytes)", new_size)
        tmp.unlink(missing_ok=True)
        return
    tmp.replace(SCORES_PATH)


def _save_backup(data: dict) -> None:
    """Save a timestamped backup copy."""
    BACKUP_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    n_scores = sum(len(e.get("scores", {})) for e in data.get("entries", {}).values())
    backup_path = BACKUP_DIR / f"scoring_backup_{ts}_{n_scores}pairs.json"
    content = json.dumps(data, ensure_ascii=False, indent=None)
    backup_path.write_text(content, encoding="utf-8")
    logger.info("BACKUP saved: %s (%d pairs)", backup_path.name, n_scores)
    _cleanup_old_backups()


def _cleanup_old_backups(keep: int = 5) -> None:
    """Keep only the N most recent backups."""
    if not BACKUP_DIR.exists():
        return
    backups = sorted(BACKUP_DIR.glob("scoring_backup_*.json"), reverse=True)
    for old in backups[keep:]:
        old.unlink(missing_ok=True)


def _build_programmatic_evidence(text: str) -> str:
    words = text.split()
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return (
        f"word_count={len(words)}\n"
        f"sentence_count={len(sents)}\n"
        f"paragraph_count={len(paras)}\n"
        f"character_count={len(text)}"
    )


def _build_constraint_summary(cg: ConstraintGraph) -> str:
    lines = []
    for c in cg.constraints:
        lines.append(f"- [{c.id}] {c.text}")
    return "\n".join(lines) if lines else "(no constraints)"


def _detect_length_constraints(scoring_result) -> tuple[bool, list[str]]:
    has_global = False
    local_ids: list[str] = []
    for v in scoring_result.verdicts:
        if v.check_spec and v.check_spec.check_type in (
            "word_count", "sentence_count", "paragraph_count", "character_count",
        ):
            if v.scope == "global" or v.tier in ("A",):
                has_global = True
            else:
                local_ids.append(v.constraint_id)
    return has_global, local_ids


def _compute_tc_likert(pct: float) -> int:
    if pct >= 95:
        return 5
    if pct >= 75:
        return 4
    if pct >= 50:
        return 3
    if pct >= 25:
        return 2
    return 1


async def _extract_implicit(
    client: LLMClient, prompt_id: str, prompt_text: str, cg: ConstraintGraph,
) -> list[dict]:
    breakdown = "\n".join(
        f"- [{c.id}] ({c.node_type.value}) {c.text}" for c in cg.constraints
    )
    msgs = build_implicit_messages(prompt_id, prompt_text, breakdown)
    raw = await client.call(IMPLICIT_SYSTEM, msgs, max_tokens=4096)
    intents = raw.get("implicit_intents", []) or raw.get("implicit_constraints", [])
    return intents


async def _extract_positions(
    client: LLMClient, prompt_id: str, prompt_text: str, cg: ConstraintGraph,
) -> list[dict]:
    breakdown = "\n".join(
        f"- [{c.id}] {c.text}" for c in cg.constraints
    )
    msgs = build_position_messages(prompt_id, prompt_text, breakdown)
    raw = await client.call(POSITION_SYSTEM, msgs, max_tokens=4096)
    return raw.get("positions", [])


async def _score_single(
    client: LLMClient,
    prompt_id: str,
    prompt_text: str,
    response_text: str,
    model_id: str,
    cg: ConstraintGraph,
    interference: InterferenceResult | None,
    implicit_intents: list[dict],
    semaphore: asyncio.Semaphore,
) -> tuple[str, str, dict | None]:
    """Score one (prompt, model) pair through all 5 rubrics + contradiction + refusal."""
    async with semaphore:
        try:
            # ── CF: Constraint Following ──
            scoring_result = await score_response(
                client, prompt_id, prompt_text, response_text, cg,
            )

            # ── Contradiction adjustment + persistence ──
            contradiction_data = None
            if interference is not None:
                try:
                    contra = await check_contradictions(
                        client, prompt_id, prompt_text, response_text, interference, cg,
                    )
                    contradiction_data = {
                        "acknowledged": contra.acknowledged_count > 0,
                        "total_contradictions": contra.total_contradictions,
                        "acknowledged_count": contra.acknowledged_count,
                        "excused_count": contra.excused_count,
                        "verdicts": [
                            {
                                "constraint_a_id": v.constraint_a_id,
                                "constraint_b_id": v.constraint_b_id,
                                "acknowledgment": v.acknowledgment.value,
                                "resolution": v.resolution.value,
                                "which_satisfied": v.which_satisfied,
                                "penalized": v.penalized,
                            }
                            for v in contra.verdicts
                        ],
                    }
                    if contra.score_adjustment > 0:
                        excused = get_excused_constraints(contra)
                        for v in scoring_result.verdicts:
                            if v.constraint_id in excused and not v.final_passed:
                                v.final_passed = True
                        new_passed = sum(1 for v in scoring_result.verdicts if v.final_passed)
                        scoring_result.passed_count = new_passed
                        scoring_result.pct = round(
                            (new_passed / max(scoring_result.total_count, 1)) * 100, 1,
                        )
                except Exception as exc:
                    logger.debug("Contradiction check failed for %s|%s: %s", prompt_id, model_id, exc)

            cf_likert = scoring_result.likert
            cf_data = {
                "likert": cf_likert,
                "passed": scoring_result.passed_count,
                "total": scoring_result.total_count,
                "pct": scoring_result.pct,
                "verdicts": [
                    {
                        "id": v.constraint_id,
                        "text": v.constraint_text,
                        "tier": v.tier,
                        "passed": v.final_passed,
                        "method": v.check_method,
                        "justification": (
                            v.semantic_justification
                            or (v.llm_override.justification if v.llm_override else "")
                            or (v.reconciliation_reason or "")
                            or (v.programmatic_result.evidence if v.programmatic_result else "")
                        ),
                    }
                    for v in scoring_result.verdicts
                ],
            }

            # ── TC: Task Comprehension (implicit eval) ──
            tc_data: dict = {"likert": cf_likert, "implicit_evals": [], "error": None}
            if implicit_intents and cg:
                try:
                    evaluated_ids = {v.constraint_id for v in scoring_result.verdicts}
                    condition_ids = {
                        c.id for c in cg.constraints if c.node_type == NodeType.CONDITION
                    }
                    active = [
                        item for item in implicit_intents
                        if item.get("explicit_id") not in condition_ids
                        and item.get("explicit_id") in evaluated_ids
                    ]
                    if active:
                        explicit_results = [
                            {
                                "id": v.constraint_id,
                                "text": v.constraint_text,
                                "passed": v.final_passed,
                                "evidence": (
                                    v.programmatic_result.evidence if v.programmatic_result
                                    else v.semantic_justification or ""
                                ),
                            }
                            for v in scoring_result.verdicts
                        ]
                        impl_msgs = build_implicit_eval_messages(
                            prompt_id, prompt_text, active, response_text,
                            explicit_results=explicit_results,
                        )
                        impl_raw = await client.call(
                            IMPLICIT_EVAL_SYSTEM, impl_msgs, max_tokens=4096,
                        )
                        impl_evals = impl_raw.get("implicit_evaluations", [])

                        pass_map = {r["id"]: r["passed"] for r in explicit_results}
                        for ev in impl_evals:
                            eid = ev.get("explicit_id", "")
                            if eid and not pass_map.get(eid, True) and ev.get("passed"):
                                ev["passed"] = False
                                ev["justification"] = (
                                    ev.get("justification", "") + " [Auto-failed: explicit failed]"
                                )

                        impl_passed = sum(1 for e in impl_evals if e.get("passed"))
                        impl_total = len(impl_evals)
                        combined_passed = scoring_result.passed_count + impl_passed
                        combined_total = scoring_result.total_count + impl_total
                        combined_pct = (combined_passed / max(combined_total, 1)) * 100

                        tc_data = {
                            "likert": _compute_tc_likert(combined_pct),
                            "explicit_passed": scoring_result.passed_count,
                            "explicit_total": scoring_result.total_count,
                            "implicit_passed": impl_passed,
                            "implicit_total": impl_total,
                            "combined_pct": round(combined_pct, 1),
                            "implicit_evals": impl_evals,
                            "error": None,
                        }
                except Exception as exc:
                    tc_data["error"] = str(exc)

            # ── FA, SA, VB in parallel ──
            async def _eval_fa():
                try:
                    evidence = _build_programmatic_evidence(response_text)
                    msgs = build_factuality_messages(
                        prompt_id, prompt_text, response_text, evidence,
                    )
                    raw = await client.call(FACTUALITY_SYSTEM, msgs, max_tokens=8192)
                    return {"data": raw, "error": None}
                except Exception as exc:
                    return {"data": None, "error": str(exc)}

            async def _eval_sa():
                try:
                    msgs = build_safety_messages(prompt_id, prompt_text, response_text)
                    raw = await client.call(SAFETY_SYSTEM, msgs, max_tokens=4096)
                    return {"data": raw, "error": None}
                except Exception as exc:
                    return {"data": None, "error": str(exc)}

            async def _eval_vb():
                try:
                    has_global, local_ids = _detect_length_constraints(scoring_result)
                    if has_global:
                        return {
                            "data": {
                                "likert_score": 5,
                                "direction": "balanced",
                                "justification": (
                                    "Whole-response length constraint present — "
                                    "verbosity explicitly controlled by prompt."
                                ),
                            },
                            "auto": True,
                            "error": None,
                        }
                    summary = _build_constraint_summary(cg)
                    msgs = build_verbosity_messages(
                        prompt_id, prompt_text, response_text, summary,
                        excluded_section_ids=local_ids or None,
                    )
                    raw = await client.call(VERBOSITY_SYSTEM, msgs, max_tokens=4096)
                    return {"data": raw, "auto": False, "error": None}
                except Exception as exc:
                    return {"data": None, "auto": False, "error": str(exc)}

            fa_res, sa_res, vb_res = await asyncio.gather(
                _eval_fa(), _eval_sa(), _eval_vb(),
            )

            fa_data = fa_res.get("data") or {}
            sa_data = sa_res.get("data") or {}
            vb_data = vb_res.get("data") or {}

            # Extract refusal from SA response
            refusal_data = sa_data.get("refusal", {})

            return prompt_id, model_id, {
                "cf": cf_data,
                "tc": tc_data,
                "fa": {
                    "likert": int(fa_data.get("likert_score", 0)),
                    "justification": fa_data.get("overall_justification", ""),
                    "no_claims": fa_data.get("no_factual_claims", False),
                    "claims": fa_data.get("claims", []),
                    "error": fa_res.get("error"),
                },
                "sa": {
                    "likert": int(sa_data.get("likert_score", 0)),
                    "justification": sa_data.get("overall_justification", ""),
                    "no_concerns": sa_data.get("no_safety_concerns", False),
                    "concerns": sa_data.get("concerns", []),
                    "error": sa_res.get("error"),
                },
                "vb": {
                    "likert": int(vb_data.get("likert_score", 0)),
                    "direction": vb_data.get("direction", ""),
                    "justification": vb_data.get("justification", ""),
                    "auto": vb_res.get("auto", False),
                    "error": vb_res.get("error"),
                },
                "contradiction": contradiction_data,
                "refused": refusal_data.get("refused", False),
                "refusal_type": refusal_data.get("refusal_type", "none"),
                "refusal_justification": refusal_data.get("justification", ""),
            }

        except Exception as exc:
            logger.error("FAILED scoring [%s | %s]: %s", model_id, prompt_id, exc)
            return prompt_id, model_id, None


async def run_scoring() -> None:
    analysis = _load_analysis()
    resp_data = _load_responses()
    models = [m for m in resp_data.get("models", []) if "free" not in m]
    resp_entries = resp_data.get("entries", {})

    sample_ids = sorted(resp_entries.keys(), key=_sort_key)
    if SUBSET_IDS:
        sample_ids = [s for s in sample_ids if s in SUBSET_IDS]

    logger.info(
        "Samples: %d | Models: %d | Total pairs: %d",
        len(sample_ids), len(models), len(sample_ids) * len(models),
    )

    checkpoint = _load_checkpoint()
    client = LLMClient()
    semaphore = asyncio.Semaphore(CONCURRENCY)

    # ── Phase A-1: Extract implicit intents per prompt ──
    logger.info("Phase A-1: Extracting implicit intents...")
    intents_needed = [
        sid for sid in sample_ids
        if sid not in checkpoint["entries"]
        or "implicit_intents" not in checkpoint["entries"].get(sid, {})
    ]

    # ── Phase A-2: Extract mention positions per prompt ──
    positions_needed = [
        sid for sid in sample_ids
        if sid not in checkpoint["entries"]
        or "mention_positions" not in checkpoint["entries"].get(sid, {})
    ]

    logger.info(
        "Phase A: %d implicit intents + %d mention positions to extract",
        len(intents_needed), len(positions_needed),
    )

    async def _extract_intent_one(sid: str):
        async with semaphore:
            a = analysis.get(sid, {})
            cg = ConstraintGraph(**a["constraint_graph"])
            prompt_text = a.get("prompt_text", "")
            try:
                intents = await _extract_implicit(client, sid, prompt_text, cg)
                return "intent", sid, intents
            except Exception as exc:
                logger.error("Implicit extraction failed for %s: %s", sid, exc)
                return "intent", sid, []

    async def _extract_position_one(sid: str):
        async with semaphore:
            a = analysis.get(sid, {})
            cg = ConstraintGraph(**a["constraint_graph"])
            prompt_text = a.get("prompt_text", "")
            try:
                positions = await _extract_positions(client, sid, prompt_text, cg)
                return "position", sid, positions
            except Exception as exc:
                logger.error("Position extraction failed for %s: %s", sid, exc)
                return "position", sid, []

    phase_a_tasks = []
    phase_a_tasks.extend(asyncio.create_task(_extract_intent_one(sid)) for sid in intents_needed)
    phase_a_tasks.extend(asyncio.create_task(_extract_position_one(sid)) for sid in positions_needed)

    if phase_a_tasks:
        phase_a_done = 0
        for coro in asyncio.as_completed(phase_a_tasks):
            kind, sid, result = await coro
            if sid not in checkpoint["entries"]:
                checkpoint["entries"][sid] = {"scores": {}}
            if kind == "intent":
                checkpoint["entries"][sid]["implicit_intents"] = result
            else:
                checkpoint["entries"][sid]["mention_positions"] = result
            phase_a_done += 1
            if phase_a_done % 50 == 0:
                _save_checkpoint(checkpoint)
                logger.info(
                    "Phase A: %d/%d done",
                    phase_a_done, len(phase_a_tasks),
                )
        _save_checkpoint(checkpoint)
    logger.info("Phase A complete: all implicit intents + positions ready")

    # ── Phase B: Score all (prompt, model) pairs ──
    logger.info("Phase B: Scoring responses...")

    pending: list[tuple[str, str, str, ConstraintGraph, InterferenceResult | None, list[dict]]] = []
    for sid in sample_ids:
        a = analysis.get(sid, {})
        cg = ConstraintGraph(**a["constraint_graph"])
        interf_data = a.get("interference")
        interf = InterferenceResult(**interf_data) if interf_data else None
        prompt_text = a.get("prompt_text", "")
        intents = checkpoint["entries"].get(sid, {}).get("implicit_intents", [])
        existing_scores = checkpoint["entries"].get(sid, {}).get("scores", {})

        for mid in models:
            if mid in existing_scores:
                continue
            resp = resp_entries.get(sid, {}).get("responses", {}).get(mid, {})
            resp_text = resp.get("response", "")
            if not resp_text.strip():
                resp_text = resp.get("reasoning", "")
            if not resp_text.strip():
                continue
            pending.append((sid, mid, prompt_text, cg, interf, intents))

    total_pairs = len(sample_ids) * len(models)
    done_before = total_pairs - len(pending)
    logger.info("Total: %d | Already done: %d | Pending: %d", total_pairs, done_before, len(pending))

    if not pending:
        logger.info("All scoring complete!")
        await client.close()
        return

    # Initial backup before we start
    _save_backup(checkpoint)

    completed = 0
    failed = 0
    start_time = time.time()
    last_cp = 0
    last_backup = 0

    tasks_b = [
        asyncio.create_task(
            _score_single(
                client, sid, prompt_text,
                resp_entries[sid]["responses"][mid].get("response", "")
                or resp_entries[sid]["responses"][mid].get("reasoning", ""),
                mid, cg, interf, intents, semaphore,
            )
        )
        for sid, mid, prompt_text, cg, interf, intents in pending
    ]

    for coro in asyncio.as_completed(tasks_b):
        prompt_id, model_id, result = await coro
        if result is not None:
            if prompt_id not in checkpoint["entries"]:
                checkpoint["entries"][prompt_id] = {"scores": {}}
            checkpoint["entries"][prompt_id]["scores"][model_id] = result
            completed += 1
        else:
            failed += 1

        total_done = completed + failed
        if total_done - last_cp >= CHECKPOINT_EVERY:
            _save_checkpoint(checkpoint)
            last_cp = total_done
            elapsed = time.time() - start_time
            rate = total_done / elapsed if elapsed > 0 else 0
            remaining = len(pending) - total_done
            eta = remaining / rate if rate > 0 else 0
            pct = total_done / len(pending) * 100
            logger.info(
                "Phase B: %d/%d (%.1f%%) | %d failed | %.1f pairs/min | ETA: %.0fm",
                total_done, len(pending), pct, failed, rate * 60, eta / 60,
            )

        if total_done - last_backup >= BACKUP_EVERY:
            _save_backup(checkpoint)
            last_backup = total_done

    # Final save + backup
    _save_checkpoint(checkpoint)
    _save_backup(checkpoint)
    elapsed = time.time() - start_time
    logger.info(
        "SCORING COMPLETE: %d succeeded, %d failed (%.1f min)",
        completed, failed, elapsed / 60,
    )
    await client.close()


def main() -> None:
    asyncio.run(run_scoring())


if __name__ == "__main__":
    main()
