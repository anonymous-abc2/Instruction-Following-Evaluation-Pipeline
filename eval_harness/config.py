from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

ANTHROPIC_API_KEY: str = os.environ.get("ANTHROPIC_API_KEY", "")
ACCESS_CODE: str = os.environ.get("ACCESS_CODE", "")
MODEL_NAME: str = "claude-opus-4-6"
MAX_CONCURRENCY: int = 5
MAX_RETRIES: int = 10
RETRY_BASE_DELAY: float = 2.0
MAX_TOKENS: int = 8192

# Multi-key support
ANTHROPIC_API_KEYS: list[str] = [
    k.strip() for k in os.environ.get("ANTHROPIC_API_KEYS", "").split(",") if k.strip()
] or ([ANTHROPIC_API_KEY] if ANTHROPIC_API_KEY else [])

# Per-key rate limits (80% of Anthropic account tier for safety margin)
OUTPUT_TOKENS_PER_MIN: int = 72_000
INPUT_TOKENS_PER_MIN: int = 360_000
REQUESTS_PER_MIN: int = 800

DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"

INPUT_EXCEL: Path = DATA_DIR / "prompts.xlsx"

DATASETS: dict[str, dict] = {
    "default": {
        "label": "default",
        "excel": DATA_DIR / "prompts.xlsx",
        "cache": Path(__file__).resolve().parent / "results_cache.json",
    },
}
