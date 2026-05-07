"""Async Claude API wrapper with retry, JSON parsing, and schema validation."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import threading

import anthropic

from eval_harness import config

logger = logging.getLogger(__name__)

INPUT_PRICE_PER_TOKEN = 15.0 / 1_000_000   # $15 per 1M input tokens
OUTPUT_PRICE_PER_TOKEN = 75.0 / 1_000_000   # $75 per 1M output tokens


class CreditDepletedError(Exception):
    """Raised when the Anthropic account has no credits left."""


class AllKeysExhaustedError(Exception):
    """Raised when all API keys in the pool are depleted or invalid."""


class LLMClient:
    """Thin async wrapper around the Anthropic SDK with token tracking."""

    def __init__(self) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=config.ANTHROPIC_API_KEY)
        self._lock = threading.Lock()
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_calls: int = 0
        self.total_failures: int = 0

    @property
    def total_cost_usd(self) -> float:
        return (
            self.total_input_tokens * INPUT_PRICE_PER_TOKEN
            + self.total_output_tokens * OUTPUT_PRICE_PER_TOKEN
        )

    def _track_usage(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_calls += 1

    def _track_failure(self) -> None:
        with self._lock:
            self.total_failures += 1

    async def check_credits(self) -> bool:
        """Make a minimal test call to verify the API key has credits.

        Returns True if credits are available, raises CreditDepletedError otherwise.
        """
        try:
            resp = await self._client.messages.create(
                model=config.MODEL_NAME,
                max_tokens=10,
                system="Reply with the single word OK in JSON: {\"status\": \"ok\"}",
                messages=[{"role": "user", "content": "ping"}],
            )
            if resp.content:
                self._track_usage(resp.usage.input_tokens, resp.usage.output_tokens)
            return True
        except anthropic.APIStatusError as exc:
            if "credit balance" in str(exc).lower():
                raise CreditDepletedError(
                    "Anthropic credit balance is too low. "
                    "Please add credits before running the retry."
                ) from exc
            raise

    async def call(
        self,
        system_prompt: str,
        messages: list[dict],
        *,
        max_tokens: int | None = None,
    ) -> dict:
        """Send a request to Claude and return parsed JSON.

        Retries on transient errors with exponential backoff + jitter.
        Strips markdown fences if the model wraps the JSON.
        Raises CreditDepletedError immediately on credit exhaustion (no retry).
        """
        max_tokens = max_tokens or config.MAX_TOKENS
        last_error: Exception | None = None

        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                response = await self._client.messages.create(
                    model=config.MODEL_NAME,
                    max_tokens=max_tokens,
                    system=system_prompt,
                    messages=messages,
                )
                self._track_usage(
                    response.usage.input_tokens, response.usage.output_tokens
                )
                raw = response.content[0].text if response.content else ""

                if not raw or not raw.strip():
                    is_refusal = response.stop_reason == "refusal"
                    max_empty_retries = 3 if is_refusal else config.MAX_RETRIES
                    last_error = RuntimeError(
                        f"Empty response (stop_reason={response.stop_reason}, "
                        f"usage=in:{response.usage.input_tokens}/out:{response.usage.output_tokens})"
                    )
                    if attempt >= max_empty_retries:
                        break
                    logger.warning(
                        "Empty response from LLM (attempt %d/%d, stop=%s, "
                        "in_tokens=%d, out_tokens=%d) — retrying",
                        attempt, max_empty_retries, response.stop_reason,
                        response.usage.input_tokens, response.usage.output_tokens,
                    )
                    delay = 0.5 if is_refusal else config.RETRY_BASE_DELAY * attempt
                    await asyncio.sleep(delay)
                    continue

                return _parse_json(raw)

            except anthropic.RateLimitError as exc:
                last_error = exc
                base_delay = config.RETRY_BASE_DELAY * (2 ** (attempt - 1))
                delay = base_delay * (1 + random.random() * 0.3)
                logger.warning(
                    "Rate limited (attempt %d/%d), retrying in %.1fs",
                    attempt,
                    config.MAX_RETRIES,
                    delay,
                )
                await asyncio.sleep(delay)

            except anthropic.APIStatusError as exc:
                if "credit balance" in str(exc).lower():
                    self._track_failure()
                    raise CreditDepletedError(
                        f"Anthropic credit balance depleted: {exc}"
                    ) from exc
                if exc.status_code >= 500:
                    last_error = exc
                    base_delay = config.RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    delay = base_delay * (1 + random.random() * 0.3)
                    logger.warning(
                        "Server error %d (attempt %d/%d), retrying in %.1fs",
                        exc.status_code,
                        attempt,
                        config.MAX_RETRIES,
                        delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    self._track_failure()
                    raise

            except json.JSONDecodeError as exc:
                last_error = exc
                logger.warning(
                    "JSON parse failed (attempt %d/%d): %s | raw[:200]=%r",
                    attempt,
                    config.MAX_RETRIES,
                    exc,
                    raw[:200] if raw else "<empty>",
                )
                if attempt < config.MAX_RETRIES:
                    await asyncio.sleep(config.RETRY_BASE_DELAY)

        self._track_failure()
        raise RuntimeError(
            f"LLM call failed after {config.MAX_RETRIES} attempts: {last_error}"
        )

    async def close(self) -> None:
        await self._client.close()


def _repair_json(text: str) -> str:
    """Best-effort repair of truncated JSON from LLM output.

    Strategy: find the last complete object ('}') before the error,
    then close any open arrays/objects.
    """
    # First try: close any open string, then balance brackets
    in_string = False
    escape = False
    for ch in text:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string

    if in_string:
        text += '"'

    depth_brace = text.count("{") - text.count("}")
    depth_bracket = text.count("[") - text.count("]")
    text += "]" * max(depth_bracket, 0)
    text += "}" * max(depth_brace, 0)

    try:
        return text if json.loads(text) else text
    except json.JSONDecodeError:
        pass

    # Second try: truncate to last complete '},' or '}' and close up
    last_complete = text.rfind("},")
    if last_complete == -1:
        last_complete = text.rfind("}")
    if last_complete > 0:
        truncated = text[: last_complete + 1]
        depth_brace = truncated.count("{") - truncated.count("}")
        depth_bracket = truncated.count("[") - truncated.count("]")
        truncated += "]" * max(depth_bracket, 0)
        truncated += "}" * max(depth_brace, 0)
        try:
            json.loads(truncated)
            return truncated
        except json.JSONDecodeError:
            pass

    return text


def _parse_json(raw: str) -> dict:
    """Extract JSON from LLM output, stripping markdown fences if present."""
    text = raw.strip()
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        text = match.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract the first complete JSON object from anywhere in text
        # (handles LLM preamble text before/after the JSON)
        extracted = _extract_first_json_object(text)
        if extracted is not None:
            return extracted
        repaired = _repair_json(text)
        return json.loads(repaired)


def _extract_first_json_object(text: str) -> dict | None:
    """Extract the first complete JSON object from text that may have trailing data."""
    depth = 0
    in_string = False
    escape = False
    start = text.index("{") if "{" in text else -1
    if start == -1:
        return None
    for i, ch in enumerate(text[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None
