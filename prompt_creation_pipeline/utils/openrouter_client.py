"""
Async client for Gemini 2.5 Flash via OpenRouter API.

Uses the OpenAI-compatible API format. Rate limiting, retries, and
usage tracking mirror the pattern in anthropic_client.py.
"""

import asyncio
import os
import time
import logging
from dataclasses import dataclass

from openai import AsyncOpenAI, RateLimitError, APIError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "google/gemini-2.5-flash"
MAX_RETRIES = 5
BASE_BACKOFF = 2.0
MAX_CONCURRENT = 20


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    latency_ms: float


class OpenRouterClient:
    def __init__(
        self,
        model: str | None = None,
        max_concurrent: int = MAX_CONCURRENT,
    ):
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY environment variable is required. "
                "Get one at https://openrouter.ai/keys"
            )
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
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
        temperature: float = 0.3,
    ) -> LLMResponse:
        async with self.semaphore:
            return await self._call_with_retry(prompt, system, max_tokens, temperature)

    async def _call_with_retry(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> LLMResponse:
        for attempt in range(MAX_RETRIES):
            try:
                start = time.monotonic()
                messages = []
                if system:
                    messages.append({"role": "system", "content": system})
                messages.append({"role": "user", "content": prompt})

                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

                latency = (time.monotonic() - start) * 1000
                text = response.choices[0].message.content or ""

                input_tokens = response.usage.prompt_tokens if response.usage else 0
                output_tokens = response.usage.completion_tokens if response.usage else 0

                self._total_input_tokens += input_tokens
                self._total_output_tokens += output_tokens
                self._total_calls += 1

                return LLMResponse(
                    text=text,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    model=self.model,
                    latency_ms=latency,
                )

            except RateLimitError:
                wait = BASE_BACKOFF * (2 ** attempt)
                logger.warning(f"OpenRouter rate limited, waiting {wait:.1f}s (attempt {attempt+1})")
                await asyncio.sleep(wait)
            except APIError as e:
                if attempt == MAX_RETRIES - 1:
                    raise
                wait = BASE_BACKOFF * (2 ** attempt)
                logger.warning(f"OpenRouter API error: {e}, retrying in {wait:.1f}s")
                await asyncio.sleep(wait)

        raise RuntimeError(f"OpenRouter: failed after {MAX_RETRIES} retries")

    async def generate_batch(
        self,
        prompts: list[str],
        system: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> list[LLMResponse]:
        tasks = [
            self.generate(p, system=system, max_tokens=max_tokens, temperature=temperature)
            for p in prompts
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)

    def get_usage_stats(self) -> dict:
        return {
            "model": self.model,
            "total_calls": self._total_calls,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
        }
