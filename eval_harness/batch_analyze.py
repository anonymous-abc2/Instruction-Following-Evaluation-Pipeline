"""Batch constraint analysis for all prompts.

Reads prompts from the input Excel file, runs the full structure analysis
pipeline on each, and saves results to analysis_results.json with incremental
checkpointing.

Usage:
    python -m eval_harness.batch_analyze
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import openpyxl

from eval_harness.llm.client import LLMClient
from eval_harness.pipeline.runner import process_prompt
from eval_harness.pipeline.interference import classify_interference

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

EXCEL_PATH = Path(__file__).resolve().parent.parent / "data" / "prompts.xlsx"
SHEET_NAME = "Prompts"
OUTPUT_PATH = Path(__file__).resolve().parent / "analysis_results.json"

CONCURRENCY = 30
CHECKPOINT_EVERY = 50


def load_prompts() -> list[tuple[str, str]]:
    """Load (sample_id, prompt_text) pairs from the Excel file."""
    wb = openpyxl.load_workbook(EXCEL_PATH, read_only=True)
    ws = wb[SHEET_NAME]
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    sample_idx = headers.index("Sample #")
    prompt_idx = headers.index("Final Prompt")

    prompts: list[tuple[str, str]] = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        sample_id = row[sample_idx]
        prompt_text = row[prompt_idx]
        if sample_id is not None and prompt_text:
            prompts.append((str(int(sample_id)), str(prompt_text)))
    wb.close()
    logger.info("Loaded %d prompts from %s", len(prompts), EXCEL_PATH.name)
    return prompts


def load_checkpoint() -> dict:
    """Load existing checkpoint if it exists."""
    if OUTPUT_PATH.exists():
        try:
            data = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
            logger.info(
                "Resumed checkpoint: %d/%d completed",
                data.get("completed", 0),
                data.get("total", 0),
            )
            return data
        except (json.JSONDecodeError, KeyError):
            logger.warning("Corrupt checkpoint file — starting fresh")
    return {"version": 1, "total": 0, "completed": 0, "failed": 0, "entries": {}}


def save_checkpoint(data: dict) -> None:
    """Persist current results to disk."""
    OUTPUT_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=None),
        encoding="utf-8",
    )


class UsageLimitHit(Exception):
    """Raised when API usage limit is reached — signals early stop."""


async def process_single(
    client: LLMClient,
    prompt_id: str,
    prompt_text: str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, dict | None]:
    """Process a single prompt with concurrency control."""
    async with semaphore:
        try:
            cg = await process_prompt(client, prompt_id, prompt_text)
            interference = await classify_interference(client, cg, prompt_text)
            return prompt_id, {
                "prompt_id": prompt_id,
                "prompt_text": prompt_text,
                "constraint_graph": cg.model_dump(mode="json"),
                "interference": interference.model_dump(mode="json"),
            }
        except Exception as exc:
            err_str = str(exc)
            if "usage limits" in err_str or "usage limit" in err_str:
                raise UsageLimitHit(err_str) from exc
            logger.error("FAILED prompt %s: %s", prompt_id, exc)
            return prompt_id, None


async def run_batch(prompts: list[tuple[str, str]]) -> None:
    """Run the full batch analysis with checkpointing."""
    data = load_checkpoint()
    data["total"] = len(prompts)
    data["failed"] = 0

    already_done = set(data["entries"].keys())
    pending = [(pid, text) for pid, text in prompts if pid not in already_done]
    logger.info(
        "Total: %d | Already done: %d | Pending: %d",
        len(prompts),
        len(already_done),
        len(pending),
    )

    if not pending:
        logger.info("All prompts already processed!")
        return

    client = LLMClient()
    semaphore = asyncio.Semaphore(CONCURRENCY)

    completed_this_run = 0
    failed_this_run = 0
    start_time = time.time()
    last_checkpoint = 0

    tasks = [
        asyncio.create_task(process_single(client, pid, text, semaphore))
        for pid, text in pending
    ]

    usage_limit_hit = False
    for coro in asyncio.as_completed(tasks):
        try:
            prompt_id, result = await coro
        except UsageLimitHit as exc:
            logger.error("API USAGE LIMIT HIT: %s", exc)
            logger.info("Stopping early — re-run after limit resets to resume.")
            usage_limit_hit = True
            break

        if result is not None:
            data["entries"][prompt_id] = result
            data["completed"] = len(data["entries"])
            completed_this_run += 1
        else:
            data["failed"] = data.get("failed", 0) + 1
            failed_this_run += 1

        total_done = completed_this_run + failed_this_run
        if total_done - last_checkpoint >= CHECKPOINT_EVERY:
            save_checkpoint(data)
            last_checkpoint = total_done
            elapsed = time.time() - start_time
            rate = total_done / elapsed if elapsed > 0 else 0
            remaining = len(pending) - total_done
            eta = remaining / rate if rate > 0 else 0
            logger.info(
                "Progress: %d/%d done (%d failed) | Rate: %.1f/min | ETA: %.0fm",
                total_done,
                len(pending),
                failed_this_run,
                rate * 60,
                eta / 60,
            )

    if usage_limit_hit:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    save_checkpoint(data)
    elapsed = time.time() - start_time
    logger.info(
        "BATCH %s: %d succeeded, %d failed, %.1f minutes elapsed",
        "STOPPED (usage limit)" if usage_limit_hit else "COMPLETE",
        completed_this_run,
        failed_this_run,
        elapsed / 60,
    )
    await client.close()


def main():
    prompts = load_prompts()
    if not prompts:
        logger.error("No prompts loaded — check the Excel file path")
        sys.exit(1)
    asyncio.run(run_batch(prompts))


if __name__ == "__main__":
    main()
