"""
Wrapper around the Anthropic API with rate limiting, retries, and batch support.
"""

import asyncio
import os
import time
import logging
from dataclasses import dataclass

import anthropic

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-4-6"
GENERATION_MODEL = "claude-opus-4-6"

MAX_RETRIES = 5
BASE_BACKOFF = 2.0
MAX_CONCURRENT = 30


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    latency_ms: float


class AnthropicClient:
    def __init__(self, model: str | None = None, max_concurrent: int = MAX_CONCURRENT):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required")
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.model = model or DEFAULT_MODEL
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_calls = 0

    async def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 4096,
        temperature: float = 1.0,
    ) -> LLMResponse:
        async with self.semaphore:
            return await self._call_with_retry(prompt, system, max_tokens, temperature)

    async def _call_with_retry(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> LLMResponse:
        for attempt in range(MAX_RETRIES):
            try:
                start = time.monotonic()
                messages = [{"role": "user", "content": prompt}]
                kwargs = dict(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=messages,
                    temperature=temperature,
                )
                if system:
                    kwargs["system"] = system

                response = await self.client.messages.create(**kwargs)

                latency = (time.monotonic() - start) * 1000
                text = response.content[0].text if response.content else ""

                self._total_input_tokens += response.usage.input_tokens
                self._total_output_tokens += response.usage.output_tokens
                self._total_calls += 1

                return LLMResponse(
                    text=text,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    model=response.model,
                    latency_ms=latency,
                )

            except anthropic.RateLimitError:
                wait = BASE_BACKOFF * (2 ** attempt)
                logger.warning(f"Rate limited, waiting {wait:.1f}s (attempt {attempt+1})")
                await asyncio.sleep(wait)
            except anthropic.APIError as e:
                if attempt == MAX_RETRIES - 1:
                    raise
                wait = BASE_BACKOFF * (2 ** attempt)
                logger.warning(f"API error: {e}, retrying in {wait:.1f}s")
                await asyncio.sleep(wait)

        raise RuntimeError(f"Failed after {MAX_RETRIES} retries")

    async def generate_batch(
        self,
        prompts: list[str],
        system: str = "",
        max_tokens: int = 4096,
        temperature: float = 1.0,
    ) -> list[LLMResponse]:
        tasks = [
            self.generate(p, system=system, max_tokens=max_tokens, temperature=temperature)
            for p in prompts
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)

    def get_usage_stats(self) -> dict:
        return {
            "total_calls": self._total_calls,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
        }
