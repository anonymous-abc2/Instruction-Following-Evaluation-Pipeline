"""Configuration for the response generation pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

MODELS: list[str] = [
    "openai/gpt-5.5",
    "google/gemini-3.1-pro-preview",
    "moonshotai/kimi-k2.6",
    "meta-llama/llama-4-maverick",
    "qwen/qwen3.5-397b-a17b",
    "z-ai/glm-5.1",
    "mistralai/ministral-14b-2512",
    "deepseek/deepseek-v4-pro",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "x-ai/grok-4.20",
    "deepseek/deepseek-r1-0528",
    "qwen/qwen3.6-max-preview",
    "x-ai/grok-4.3",
]

# Standard instruction-following evaluation parameters
TEMPERATURE: float = 0
TOP_P: float = 1.0
MAX_TOKENS: int = 65536

CONCURRENCY: int = 14
MAX_RETRIES: int = 10
RETRY_BASE_DELAY: float = 3.0
HTTP_TIMEOUT: float = 900.0
CHECKPOINT_EVERY: int = 200

DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"

INPUT_EXCEL: Path = DATA_DIR / "prompts.xlsx"
OUTPUT_JSON: Path = Path(__file__).resolve().parent / "generation_results.json"
OUTPUT_EXCEL: Path = Path(__file__).resolve().parent.parent / "outputs" / "model_responses.xlsx"

COMBINED_JSON_CACHE: Path = Path(__file__).resolve().parent / "analysis_results.json"
