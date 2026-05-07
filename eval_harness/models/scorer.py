"""Data models for the constraint-following scorer."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class CheckSpec(BaseModel):
    """LLM-generated programmatic check specification for a verifiable constraint."""

    check_type: str  # word_count, sentence_count, item_count, keyword_count, forbidden_word, forbidden_letter, format_check
    pattern: Optional[str] = None  # regex pattern (if applicable)
    target_value: Optional[int] = None
    operator: str = "eq"  # eq, gte, lte, gt, lt
    keyword: Optional[str] = None  # for keyword/forbidden checks
    case_insensitive: bool = True
    explanation: str = ""
    format_hint: Optional[str] = None  # "json", "csv", "table_markdown", "dialogue", etc.


class ProgrammaticResult(BaseModel):
    """Result of running a programmatic (regex/count) check."""

    passed: bool
    actual_value: Optional[int] = None
    expected: str = ""
    evidence: str = ""
    match_positions: list[int] = []
    confidence: float = 1.0


class LLMOverrideResult(BaseModel):
    """Result of LLM verifying/overriding a programmatic check."""

    final_passed: bool
    overridden: bool = False
    justification: str = ""


class ConstraintVerdict(BaseModel):
    """Full trace of scoring a single constraint through all layers."""

    constraint_id: str
    constraint_text: str
    verifiable_type: str
    format_type: str
    scope: str
    check_method: str  # "programmatic", "programmatic+section", "programmatic+llm", "semantic"
    tier: str = "A"  # A=global prog, B=local prog, C=section+prog, D=hard+llm, E=semantic

    check_spec: Optional[CheckSpec] = None
    all_check_specs: list[CheckSpec] = []
    extracted_section: Optional[str] = None
    extraction_scope: Optional[str] = None
    programmatic_result: Optional[ProgrammaticResult] = None
    all_programmatic_results: list[ProgrammaticResult] = []
    llm_override: Optional[LLMOverrideResult] = None
    semantic_justification: Optional[str] = None

    reconciliation_source: Optional[str] = None  # "agreed_pass", "agreed_fail", "llm_overruled", "prog_overruled"
    reconciliation_reason: Optional[str] = None

    final_passed: bool = False


class ScoringResult(BaseModel):
    """Aggregated scoring result for a full response."""

    prompt_id: str
    verdicts: list[ConstraintVerdict]
    passed_count: int
    total_count: int
    pct: float
    likert: int
    verifiable_passed: int = 0
    verifiable_total: int = 0
    semantic_passed: int = 0
    semantic_total: int = 0
    override_count: int = 0
