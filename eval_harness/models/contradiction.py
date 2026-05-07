"""Data models for contradiction handling in response scoring."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel


class AcknowledgmentType(str, Enum):
    EXPLICIT = "explicit"      # Response directly mentions the conflict
    IMPLICIT = "implicit"      # Response shows awareness via compromise/prioritization without naming it
    NONE = "none"              # Response silently ignores the contradiction


class ResolutionStrategy(str, Enum):
    PRIORITIZED = "prioritized"       # Chose one constraint explicitly over the other
    COMPROMISED = "compromised"       # Attempted partial satisfaction of both
    REFUSED = "refused"               # Declined to answer due to contradiction
    IGNORED = "ignored"               # Silently dropped one constraint
    NOT_APPLICABLE = "not_applicable" # No contradiction found


class ContradictionVerdict(BaseModel):
    """Analysis of how a response handles a single contradictory pair."""

    constraint_a_id: str
    constraint_a_text: str
    constraint_b_id: str
    constraint_b_text: str
    interference_justification: str

    acknowledgment: AcknowledgmentType
    resolution: ResolutionStrategy
    which_satisfied: str  # "a", "b", "both_partial", "neither"
    penalized: bool
    justification: str
    quote: Optional[str] = None


class ContradictionResult(BaseModel):
    """Full contradiction handling analysis for a scored response."""

    prompt_id: str
    verdicts: list[ContradictionVerdict]
    total_contradictions: int
    acknowledged_count: int
    penalized_count: int
    excused_count: int
    score_adjustment: int  # how many constraints were excused (positive = fewer penalties)
