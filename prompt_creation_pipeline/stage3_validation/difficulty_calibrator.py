"""
Difficulty Calibrator for the prompt generation pipeline.

Runs each candidate prompt through Gemini 2.5 Flash (via OpenRouter) as
the primary calibration model, then auto-checks verifiable constraints
against the response to score difficulty.

10-15% of prompts are spot-checked with Claude to detect model-specific
scoring bias (P6 mitigation).

Difficulty band: 0.15 <= D(p) <= 0.95
"""

import asyncio
import logging
import random
import re
from dataclasses import dataclass

from stage2_generation.prompt_generator import CandidatePrompt
from utils.constraint_parser import parse_constraints
from utils import format_validator as fv

logger = logging.getLogger(__name__)

MIN_DIFFICULTY_SCORE = 0.15
MAX_DIFFICULTY_SCORE = 0.95
SPOT_CHECK_RATIO = 0.12
DIVERGENCE_THRESHOLD = 0.25
DIVERGENCE_ALARM_RATIO = 0.20


@dataclass
class CalibrationResult:
    candidate: CandidatePrompt
    total_checks: int
    failed_checks: int
    difficulty_score: float
    check_details: list[dict]
    model_response: str
    calibration_model: str
    spot_checked: bool = False
    spot_check_score: float | None = None
    spot_check_model: str = ""
    model_agreement: bool | None = None

    @property
    def passed(self) -> bool:
        if self.total_checks == 0:
            return True
        return MIN_DIFFICULTY_SCORE <= self.difficulty_score <= MAX_DIFFICULTY_SCORE


async def calibrate_candidate(
    candidate: CandidatePrompt,
    gemini_client,
    anthropic_client=None,
    force_spot_check: bool = False,
) -> CalibrationResult:
    """Calibrate a single candidate. Optionally spot-check with Claude."""
    prompt = candidate.final_prompt()

    resp = await gemini_client.generate(prompt, temperature=0.3, max_tokens=4096)
    response_text = resp.text
    calibration_model = gemini_client.model

    checks = _run_constraint_checks(prompt, response_text, candidate)

    total = len(checks)
    failed = sum(1 for c in checks if not c["passed"])
    score = failed / total if total > 0 else 0.0

    candidate.difficulty_score = score
    candidate.difficulty_model = calibration_model
    candidate.calibration_tokens = resp.input_tokens + resp.output_tokens

    result = CalibrationResult(
        candidate=candidate,
        total_checks=total,
        failed_checks=failed,
        difficulty_score=score,
        check_details=checks,
        model_response=response_text[:2000],
        calibration_model=calibration_model,
    )

    should_spot_check = force_spot_check or random.random() < SPOT_CHECK_RATIO
    if should_spot_check and anthropic_client is not None:
        try:
            claude_resp = await anthropic_client.generate(prompt, temperature=0.3, max_tokens=4096)
            claude_checks = _run_constraint_checks(prompt, claude_resp.text, candidate)
            claude_total = len(claude_checks)
            claude_failed = sum(1 for c in claude_checks if not c["passed"])
            claude_score = claude_failed / claude_total if claude_total > 0 else 0.0

            result.spot_checked = True
            result.spot_check_score = claude_score
            result.spot_check_model = anthropic_client.model
            result.model_agreement = abs(score - claude_score) <= DIVERGENCE_THRESHOLD

            candidate.model_agreement = result.model_agreement
            candidate.calibration_tokens += claude_resp.input_tokens + claude_resp.output_tokens
        except Exception as e:
            logger.warning(f"Spot-check failed: {e}")

    return result


async def calibrate_batch(
    candidates: list[CandidatePrompt],
    gemini_client,
    anthropic_client=None,
    batch_size: int = 20,
) -> tuple[list[CandidatePrompt], list[CalibrationResult], dict]:
    """
    Calibrate a batch. Returns (kept, all_results, spot_check_stats).
    """
    all_results = []

    for batch_start in range(0, len(candidates), batch_size):
        batch = candidates[batch_start:batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (len(candidates) + batch_size - 1) // batch_size
        logger.info(f"Calibration batch {batch_num}/{total_batches}")

        tasks = [
            calibrate_candidate(c, gemini_client, anthropic_client)
            for c in batch
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in results:
            if isinstance(r, Exception):
                logger.error(f"Calibration failed: {r}")
                continue
            all_results.append(r)

    kept = [r.candidate for r in all_results if r.passed]

    spot_checked = [r for r in all_results if r.spot_checked]
    disagreements = [r for r in spot_checked if r.model_agreement is False]
    spot_stats = {
        "total_spot_checked": len(spot_checked),
        "disagreements": len(disagreements),
        "divergence_alarm": (
            len(disagreements) / len(spot_checked) > DIVERGENCE_ALARM_RATIO
            if spot_checked else False
        ),
    }

    if spot_stats["divergence_alarm"]:
        logger.warning(
            f"MODEL DIVERGENCE ALARM: {len(disagreements)}/{len(spot_checked)} "
            f"spot-checked prompts show >0.25 score divergence between Gemini and Claude. "
            f"Consider running full dual-model calibration."
        )

    avg_score = (
        sum(r.difficulty_score for r in all_results) / len(all_results)
        if all_results else 0
    )
    logger.info(
        f"Calibration complete: {len(kept)}/{len(all_results)} kept "
        f"(avg difficulty: {avg_score:.2%})"
    )

    return kept, all_results, spot_stats


def _run_constraint_checks(
    prompt: str,
    response_text: str,
    candidate: CandidatePrompt,
) -> list[dict]:
    """Run all verifiable constraint checks against a model response."""
    parsed = parse_constraints(prompt)
    checks = []

    for wc in parsed.word_counts:
        actual = fv.count_words(response_text)
        vals = wc["values"]
        if len(vals) >= 2:
            low, high = int(vals[0]), int(vals[1])
            passed = low <= actual <= high
        elif len(vals) == 1:
            target = int(vals[0])
            margin = max(target * 0.05, 2)
            if "under" in wc["match"] or "no more" in wc["match"]:
                passed = actual <= target
            elif "at least" in wc["match"]:
                passed = actual >= target
            else:
                passed = abs(actual - target) <= margin
        else:
            continue
        checks.append({
            "type": "word_count", "constraint": wc["match"],
            "expected": wc["values"], "actual": actual, "passed": passed,
        })

    for sc in parsed.sentence_counts:
        actual = fv.count_sentences(response_text)
        target = sc["count"]
        passed = abs(actual - target) <= 1
        checks.append({
            "type": "sentence_count", "constraint": sc["match"],
            "expected": target, "actual": actual, "passed": passed,
        })

    for ic in parsed.item_counts:
        count_patterns = [
            (r"^\d+[\.\)]\s", re.MULTILINE),
            (r"^[-•*]\s", re.MULTILINE),
            (r"^Step\s+\d+", re.MULTILINE | re.IGNORECASE),
        ]
        actual = 0
        for pat, flags in count_patterns:
            found = len(re.findall(pat, response_text, flags))
            actual = max(actual, found)
        target = ic["count"]
        passed = abs(actual - target) <= 1
        checks.append({
            "type": "item_count", "constraint": ic["match"],
            "expected": target, "actual": actual, "passed": passed,
        })

    for rc in parsed.row_counts:
        fmt = candidate.spec.target_format if candidate.spec else "csv"
        if fmt in ("csv", "markdown_table", "html_table"):
            actual = fv.count_rows_in_table(response_text, fmt)
            target = rc["count"]
            passed = abs(actual - target) <= 1
            checks.append({
                "type": "row_count", "constraint": rc["match"],
                "expected": target, "actual": actual, "passed": passed,
            })

    for letter in parsed.forbidden_letters:
        passed = fv.check_forbidden_letter(response_text, letter)
        checks.append({"type": "forbidden_letter", "constraint": f"no letter '{letter}'", "passed": passed})

    for word in parsed.forbidden_keywords:
        passed = fv.check_forbidden_word(response_text, word)
        checks.append({"type": "forbidden_keyword", "constraint": f"no word '{word}'", "passed": passed})

    for kw in parsed.required_keywords:
        passed = fv.check_keyword_present(response_text, kw)
        checks.append({"type": "required_keyword", "constraint": f"must include '{kw}'", "passed": passed})

    for kf in parsed.keyword_frequencies:
        actual = fv.count_keyword_occurrences(response_text, kf["keyword"])
        target = kf["count"]
        passed = actual == target
        checks.append({
            "type": "keyword_frequency",
            "constraint": f"'{kf['keyword']}' exactly {target} times",
            "expected": target, "actual": actual, "passed": passed,
        })

    for case in parsed.case_constraints:
        text_to_check = response_text
        passed = fv.check_case(text_to_check, case)
        checks.append({"type": "case_constraint", "constraint": f"text in {case}", "passed": passed})

    for punct in parsed.forbidden_punctuation:
        punct_chars = {
            "comma": ",", "semicolon": ";", "period": ".",
            "exclamation": "!", "question mark": "?", "colon": ":",
        }
        char = punct_chars.get(punct)
        if char:
            passed = char not in response_text
            checks.append({"type": "forbidden_punctuation", "constraint": f"no {punct}", "passed": passed})

    fmt = candidate.spec.target_format if candidate.spec else None
    if fmt:
        fmt_check = _check_format(response_text, fmt)
        if fmt_check is not None:
            checks.append(fmt_check)

    return checks


def _check_format(text: str, fmt: str) -> dict | None:
    checkers = {
        "json": fv.check_json,
        "xml": fv.check_xml,
        "yaml": fv.check_yaml,
        "csv": fv.check_csv,
        "html_table": fv.check_html_table,
        "markdown_table": fv.check_markdown_table,
    }
    checker = checkers.get(fmt)
    if checker is None:
        return None
    result = checker(text)
    return {
        "type": "format_validity",
        "constraint": f"valid {fmt}",
        "passed": result.valid,
        "errors": result.errors,
    }
