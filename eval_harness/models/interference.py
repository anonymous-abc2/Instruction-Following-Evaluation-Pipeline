"""Data models for constraint interference analysis."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class InterferenceType(str, Enum):
    COMPATIBLE = "Compatible"
    TENSION = "Tension"
    CONTRADICTORY = "Contradictory"


class PairInterference(BaseModel):
    constraint_a: str
    constraint_b: str
    interference_type: InterferenceType
    justification: str
    co_activation: str = "always"  # "always", "conditional", "mutually_exclusive"


class InterferenceResult(BaseModel):
    """Full interference analysis for a single prompt."""

    prompt_id: str
    pairs: list[PairInterference]
    prompt_label: InterferenceType
    worst_case_label: InterferenceType
    tension_count: int
    contradictory_count: int
    compatible_count: int
    total_pairs: int
    skipped_exclusive_pairs: int = 0
