from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel

from .constraint import Constraint, Edge


class StructureLabel(str, Enum):
    SIMPLE = "Simple"
    PARALLEL = "Parallel"
    CHAIN = "Chain"
    CONDITIONAL = "Conditional"


class ConstraintCounts(BaseModel):
    total_constraints: int
    always_active: int
    conditional_groups: dict[str, list[str]]
    max_evaluable: int
    min_evaluable: int


class ClassificationResult(BaseModel):
    structure_labels: list[StructureLabel]
    counts: ConstraintCounts


class ConstraintGraph(BaseModel):
    """Full knowledge-graph output for a single prompt."""

    prompt_id: str
    constraints: list[Constraint]
    edges: list[Edge]
    classification: Optional[ClassificationResult] = None
    justification: str = ""
