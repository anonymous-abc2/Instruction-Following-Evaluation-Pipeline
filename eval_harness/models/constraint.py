from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, model_validator


class NodeType(str, Enum):
    ACTION = "action"
    CONDITION = "condition"
    BRANCH = "branch"


class EdgeType(str, Enum):
    DEPENDS_ON = "DEPENDS_ON"
    CONDITIONS = "CONDITIONS"


class Scope(str, Enum):
    GLOBAL = "global"
    LOCAL = "local"


class ActivationBasis(str, Enum):
    INPUT = "input"
    MODEL_OUTPUT = "model_output"


class VerifiableType(str, Enum):
    NONE_SEMANTIC = "None (Semantic Only)"
    LENGTH_COUNT = "Length/Count"
    KEYWORDS_LEXICAL = "Keywords/Lexical"


class FormatType(str, Enum):
    PROSE = "Prose"
    DIALOGUE = "Dialogue"
    LISTS_BULLETED = "Lists (Bulleted)"
    LISTS_NUMBERED = "Lists (Numbered)"
    LISTS_STEP_BY_STEP = "Lists (Step-by-step)"
    TABLES_MARKDOWN = "Tables (Markdown)"
    TABLES_HTML = "Tables (HTML)"
    TABLES_PLAIN = "Tables (Plain text)"
    POETRY = "Poetry"
    STRUCTURED_JSON = "Structured Data (JSON)"
    STRUCTURED_XML = "Structured Data (XML)"
    STRUCTURED_CSV = "Structured Data (CSV)"
    STRUCTURED_YAML = "Structured Data (YAML)"
    STRUCTURED_OTHER = "Structured Data (Other)"
    NONE = "None"


class Constraint(BaseModel):
    id: str
    text: str
    scope: Scope
    node_type: NodeType
    branch_group: Optional[str] = None
    branch_condition: Optional[str] = None
    activation_basis: Optional[ActivationBasis] = None
    verifiable_type: VerifiableType = VerifiableType.NONE_SEMANTIC
    measurable_target: Optional[str] = None
    format_type: FormatType = FormatType.NONE

    @model_validator(mode="after")
    def validate_node_semantics(self) -> "Constraint":
        if self.node_type == NodeType.CONDITION:
            if self.branch_group is not None:
                raise ValueError(
                    f"Condition node {self.id} must not have branch_group"
                )
            if self.branch_condition is not None:
                raise ValueError(
                    f"Condition node {self.id} must not have branch_condition"
                )
            if self.activation_basis is None:
                raise ValueError(
                    f"Condition node {self.id} must have activation_basis"
                )

        elif self.node_type == NodeType.BRANCH:
            if self.branch_group is None:
                raise ValueError(
                    f"Branch node {self.id} must have branch_group"
                )
            if self.branch_condition is None:
                raise ValueError(
                    f"Branch node {self.id} must have branch_condition"
                )
            if self.activation_basis is not None:
                raise ValueError(
                    f"Branch node {self.id} must not have activation_basis"
                )

        elif self.node_type == NodeType.ACTION:
            if self.branch_group is not None:
                raise ValueError(
                    f"Action node {self.id} must not have branch_group"
                )
            if self.branch_condition is not None:
                raise ValueError(
                    f"Action node {self.id} must not have branch_condition"
                )
            if self.activation_basis is not None:
                raise ValueError(
                    f"Action node {self.id} must not have activation_basis"
                )

        return self


class Edge(BaseModel):
    source: str
    target: str
    type: EdgeType
