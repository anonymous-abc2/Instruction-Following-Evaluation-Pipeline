"""Batch response generation across all prompts and models via OpenRouter.

Sends each prompt as a single user message (no system prompt) with temperature=0,
following standard instruction-following evaluation conventions.

Supports checkpointing and resume: skips any (sample_id, model_id) pair already
recorded in generation_results.json.

Usage:
    python -m eval_harness.batch_generate
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI, APIError, APIConnectionError, RateLimitError

from eval_harness import response_gen_config as config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_prompts() -> list[tuple[str, str]]:
    """Load (sample_id, prompt_text) pairs from the analysis results cache."""
    data = json.loads(config.COMBINED_JSON_CACHE.read_text(encoding="utf-8"))
    prompts = []
    for sid, entry in data["entries"].items():
        prompt_text = entry.get("prompt_text", "")
        if prompt_text:
            prompts.append((sid, prompt_text))
    prompts.sort(key=lambda x: int(x[0]) if x[0].isdigit() else float("inf"))
    logger.info("Loaded %d prompts from combined cache", len(prompts))
    return prompts


def load_checkpoint() -> dict:
    if config.OUTPUT_JSON.exists():
        try:
            data = json.loads(config.OUTPUT_JSON.read_text(encoding="utf-8"))
            done = sum(
                len(e.get("responses", {})) for e in data.get("entries", {}).values()
            )
            logger.info("Resumed checkpoint: %d response(s) already recorded", done)
            return data
        except (json.JSONDecodeError, KeyError):
            logger.warning("Corrupt checkpoint — starting fresh")
    return {
        "total_prompts": 0,
        "models": config.MODELS,
        "entries": {},
    }


def save_checkpoint(data: dict) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=None)
    tmp = config.OUTPUT_JSON.with_suffix(".tmp")
    tmp.write_text(payload, encoding="utf-8")
    if tmp.stat().st_size < 1000:
        logger.error("Checkpoint write too small (%d bytes) — disk full? Skipping.", tmp.stat().st_size)
        tmp.unlink(missing_ok=True)
        return
    tmp.replace(config.OUTPUT_JSON)


def build_pending_tasks(
    prompts: list[tuple[str, str]], data: dict
) -> list[tuple[str, str, str]]:
    pending: list[tuple[str, str, str]] = []
    for sample_id, prompt_text in prompts:
        existing = data["entries"].get(sample_id, {}).get("responses", {})
        for model_id in config.MODELS:
            if model_id not in existing:
                pending.append((sample_id, prompt_text, model_id))
    return pending


async def generate_single(
    client: AsyncOpenAI,
    sample_id: str,
    prompt_text: str,
    model_id: str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str, dict | None]:
    async with semaphore:
        last_error: Exception | None = None
        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                t0 = time.monotonic()
                response = await client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt_text}],
                    temperature=config.TEMPERATURE,
                    top_p=config.TOP_P,
                    max_tokens=config.MAX_TOKENS,
                    n=1,
                )
                latency = time.monotonic() - t0
                choice = response.choices[0]
                usage = response.usage
                msg = choice.message

                content = msg.content or ""
                reasoning = ""
                if hasattr(msg, "reasoning") and msg.reasoning:
                    reasoning = msg.reasoning

                return sample_id, model_id, {
                    "response": content,
                    "reasoning": reasoning,
                    "finish_reason": choice.finish_reason,
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    "latency_s": round(latency, 2),
                    "model_id": model_id,
                }

            except RateLimitError as exc:
                last_error = exc
                delay = config.RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    "Rate limited [%s | sample %s] (attempt %d/%d), "
                    "retrying in %.1fs",
                    model_id, sample_id, attempt, config.MAX_RETRIES, delay,
                )
                await asyncio.sleep(delay)

            except APIConnectionError as exc:
                last_error = exc
                delay = config.RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    "Connection error [%s | sample %s] (attempt %d/%d): %s",
                    model_id, sample_id, attempt, config.MAX_RETRIES, exc,
                )
                await asyncio.sleep(delay)

            except APIError as exc:
                if exc.status_code and exc.status_code >= 500:
                    last_error = exc
                    delay = config.RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "Server error %d [%s | sample %s] (attempt %d/%d)",
                        exc.status_code, model_id, sample_id,
                        attempt, config.MAX_RETRIES,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "FAILED [%s | sample %s]: API error %s — %s",
                        model_id, sample_id, exc.status_code, exc.message,
                    )
                    return sample_id, model_id, None

            except Exception as exc:
                last_error = exc
                logger.error(
                    "FAILED [%s | sample %s]: %s",
                    model_id, sample_id, exc,
                )
                return sample_id, model_id, None

        logger.error(
            "FAILED [%s | sample %s] after %d retries: %s",
            model_id, sample_id, config.MAX_RETRIES, last_error,
        )
        return sample_id, model_id, None


async def run_batch(prompts: list[tuple[str, str]]) -> None:
    data = load_checkpoint()
    data["total_prompts"] = len(prompts)
    data["models"] = config.MODELS

    for sample_id, prompt_text in prompts:
        if sample_id not in data["entries"]:
            data["entries"][sample_id] = {
                "prompt_text": prompt_text,
                "responses": {},
            }

    pending = build_pending_tasks(prompts, data)
    total_tasks = len(prompts) * len(config.MODELS)
    done_before = total_tasks - len(pending)

    logger.info(
        "Total tasks: %d | Already done: %d | Pending: %d",
        total_tasks, done_before, len(pending),
    )

    if not pending:
        logger.info("All tasks already completed!")
        return

    client = AsyncOpenAI(
        api_key=config.OPENROUTER_API_KEY,
        base_url=config.OPENROUTER_BASE_URL,
        timeout=config.HTTP_TIMEOUT,
    )
    semaphore = asyncio.Semaphore(config.CONCURRENCY)

    completed = 0
    failed = 0
    start_time = time.time()
    last_checkpoint = 0

    tasks = [
        asyncio.create_task(
            generate_single(client, sid, text, mid, semaphore)
        )
        for sid, text, mid in pending
    ]

    for coro in asyncio.as_completed(tasks):
        sample_id, model_id, result = await coro

        if result is not None:
            data["entries"][sample_id]["responses"][model_id] = result
            completed += 1
        else:
            failed += 1

        total_done = completed + failed
        if total_done - last_checkpoint >= config.CHECKPOINT_EVERY:
            save_checkpoint(data)
            last_checkpoint = total_done
            elapsed = time.time() - start_time
            rate = total_done / elapsed if elapsed > 0 else 0
            remaining = len(pending) - total_done
            eta = remaining / rate if rate > 0 else 0
            logger.info(
                "Progress: %d/%d done (%d failed) | Rate: %.1f/min | ETA: %.0fm",
                total_done, len(pending), failed,
                rate * 60, eta / 60,
            )

    save_checkpoint(data)
    elapsed = time.time() - start_time
    logger.info(
        "BATCH COMPLETE: %d succeeded, %d failed out of %d tasks (%.1f min)",
        completed, failed, len(pending), elapsed / 60,
    )
    await client.close()


def main() -> None:
    prompts = load_prompts()
    if not prompts:
        logger.error("No prompts loaded — check the combined cache")
        sys.exit(1)
    asyncio.run(run_batch(prompts))


if __name__ == "__main__":
    main()
