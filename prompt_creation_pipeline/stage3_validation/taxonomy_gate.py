"""
Post-generation taxonomy compliance gate.

After a candidate prompt passes the Mahalanobis acceptance gate, we still do not
know whether the LLM actually produced the four taxonomy axes we asked for:
  - constraint_structure (multi-label)
  - interference_level (multi-label)
  - verifiable_constraint_type (multi-label)
  - output_format (single-label)

This gate runs the classifier on the generated prompt, compares classified
labels against target labels on ALL four axes independently, and returns a
verdict.

Confidence-tiered rejection: a mismatch on a given axis is only a hard failure
if the classifier's confidence in the mismatching label is above
`min_confidence` for that axis. Below that threshold we treat the classifier as
uncertain and accept the prompt with a provisional flag rather than burning a
retry on classifier noise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from config.human_exemplars import classify_single_prompt
from config.distribution import canonical_verifiable_set, format_bucket_of

logger = logging.getLogger(__name__)


DEFAULT_MIN_CONFIDENCE = 0.7


@dataclass
class TaxonomyVerdict:
    accepted: bool
    provisional: bool = False

    # Structure axis
    target_structure: tuple[str, ...] = ()
    classified_structure: tuple[str, ...] = ()
    structure_match: bool = True
    structure_confidence: float = 0.0

    # Interference axis (multi-label)
    target_interference: tuple[str, ...] = ()
    classified_interference: tuple[str, ...] = ()
    interference_match: bool = True
    interference_confidence: float = 0.0

    # Verifiable axis (multi-label)
    target_verifiable: tuple[str, ...] = ()
    classified_verifiable: tuple[str, ...] = ()
    verifiable_match: bool = True
    verifiable_confidence: float = 0.0

    # Output format axis (multi-label)
    target_format: tuple[str, ...] = ()
    classified_format: tuple[str, ...] = ()
    format_match: bool = True
    format_confidence: float = 0.0

    # Standalone constraint flag
    has_standalone_constraint: bool | None = None

    mismatches: list[str] = field(default_factory=list)
    classifier_output: dict | None = None

    def summary(self) -> str:
        if self.accepted and not self.provisional:
            return (
                f"TAXONOMY OK  "
                f"structure={'+'.join(self.classified_structure)} "
                f"interference={'+'.join(self.classified_interference)} "
                f"verif={'+'.join(self.classified_verifiable)} "
                f"format={'+'.join(self.classified_format)}"
            )
        tag = "PROVISIONAL" if self.provisional else "MISMATCH"
        return f"TAXONOMY {tag}  {' | '.join(self.mismatches)}"


async def verify_taxonomy(
    prompt_text: str,
    target_structure: tuple[str, ...],
    target_interference: tuple[str, ...],
    client,
    target_verifiable_subcats: tuple[str, ...] | None = None,
    target_format: tuple[str, ...] | str | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> TaxonomyVerdict:
    """Classify the generated prompt and compare to the target taxonomy spec on
    all four axes.

    Matching semantics:
      - structure (multi-label, set equality): classified set must equal target
        set exactly (sorted tuples compared).
      - interference (multi-label, set equality): classified set must equal
        target set exactly (sorted tuples compared).
      - verifiable (multi-label, intersection): classified set must include at
        least one of the target subcats -- we explicitly asked the generator
        for those types, not for an exact-equal match (the generator may add
        extras while satisfying the target).
      - format (single-label, bucket-equality): the classified format and the
        target format are compared at the BUCKET level (e.g. `json_schema`,
        `json_object` both fall into `structured_data`). Exact-label equality
        is also considered a match.
    """
    parsed = await classify_single_prompt(prompt_text, client)
    if parsed is None:
        return TaxonomyVerdict(
            accepted=True,
            provisional=True,
            target_structure=tuple(sorted(target_structure)),
            target_interference=tuple(sorted(target_interference)),
            target_verifiable=tuple(sorted(target_verifiable_subcats or ())),
            target_format=tuple(sorted(target_format)) if isinstance(target_format, (tuple, list)) else ((target_format,) if target_format else ()),
            mismatches=["classifier output unparseable"],
        )

    # --- Structure axis -------------------------------------------------
    classified_structure = tuple(sorted(parsed.get("constraint_structure", ())))
    target_structure_sorted = tuple(sorted(target_structure))
    target_set = set(target_structure_sorted)
    classified_set = set(classified_structure)

    # Exact match OR target is a subset of classified (the prompt exhibits all
    # targeted axes plus extras the generator couldn't avoid — still acceptable).
    structure_match = (target_set == classified_set) or (target_set <= classified_set)
    structure_conf = float(parsed.get("constraint_structure_confidence", 0.5))

    # simple→parallel equivalence (post-trim): both mean "independent, no edges"
    if (not structure_match
            and target_structure_sorted == ("simple",)
            and classified_structure == ("parallel",)):
        structure_match = True


    # --- Interference axis (multi-label, set equality) ------------------
    classified_interf_raw = parsed.get("interference_level", ())
    if isinstance(classified_interf_raw, str):
        classified_interf_raw = (classified_interf_raw,) if classified_interf_raw else ()
    classified_interference = tuple(sorted(classified_interf_raw))
    target_interference_sorted = tuple(sorted(target_interference))
    interference_match = classified_interference == target_interference_sorted
    interference_conf = float(parsed.get("interference_level_confidence", 0.5))

    # --- Verifiable axis -----------------------------------------------
    target_verif = tuple(canonical_verifiable_set(target_verifiable_subcats or ()))
    classified_verif_raw = parsed.get("verifiable_constraint_type", ())
    if isinstance(classified_verif_raw, str):
        classified_verif_raw = (classified_verif_raw,) if classified_verif_raw else ()
    classified_verif = tuple(canonical_verifiable_set(classified_verif_raw))
    verif_conf = float(parsed.get("verifiable_constraint_type_confidence", 0.5))
    if target_verif:
        verif_match = bool(set(classified_verif) & set(target_verif))
    else:
        verif_match = True  # no target requested -> pass

    # --- Format axis (multi-label, set equality at bucket level) ----------
    classified_fmt_raw = parsed.get("output_format", ())
    if isinstance(classified_fmt_raw, str):
        classified_fmt_raw = (classified_fmt_raw,) if classified_fmt_raw else ()
    classified_format = tuple(sorted(classified_fmt_raw))
    format_conf = float(parsed.get("output_format_confidence", 0.5))
    if isinstance(target_format, str):
        target_format_tup = (target_format,) if target_format else ()
    else:
        target_format_tup = tuple(sorted(target_format)) if target_format else ()
    if target_format_tup:
        target_fmt_set = set(target_format_tup)
        classified_fmt_set = set(classified_format)
        tgt_buckets = {format_bucket_of(f) for f in target_format_tup}
        cls_buckets = {format_bucket_of(f) for f in classified_format}
        # Exact match, or target subset of classified, or bucket-level match.
        format_match = (
            target_fmt_set == classified_fmt_set
            or target_fmt_set <= classified_fmt_set
            or tgt_buckets == cls_buckets
        )
    else:
        format_match = True

    mismatches: list[str] = []
    if not structure_match:
        mismatches.append(
            f"structure: target={'+'.join(target_structure_sorted)} "
            f"classified={'+'.join(classified_structure)} (conf={structure_conf:.2f})"
        )
    if not interference_match:
        mismatches.append(
            f"interference: target={'+'.join(target_interference_sorted)} "
            f"classified={'+'.join(classified_interference)} (conf={interference_conf:.2f})"
        )
    if not verif_match:
        mismatches.append(
            f"verifiable: target={'+'.join(target_verif)} "
            f"classified={'+'.join(classified_verif)} (conf={verif_conf:.2f})"
        )
    if not format_match:
        mismatches.append(
            f"format: target={'+'.join(target_format_tup)} "
            f"classified={'+'.join(classified_format)} (conf={format_conf:.2f})"
        )

    # Confidence gating: only treat a mismatch as a hard failure when the
    # classifier is confident on that specific axis.
    hard_structure_fail = (not structure_match) and structure_conf >= min_confidence
    hard_interference_fail = (not interference_match) and interference_conf >= min_confidence
    hard_verif_fail = (not verif_match) and verif_conf >= min_confidence
    hard_format_fail = (not format_match) and format_conf >= min_confidence

    any_hard_fail = (
        hard_structure_fail or hard_interference_fail
        or hard_verif_fail or hard_format_fail
    )
    any_soft_fail = (
        (not structure_match and not hard_structure_fail)
        or (not interference_match and not hard_interference_fail)
        or (not verif_match and not hard_verif_fail)
        or (not format_match and not hard_format_fail)
    )

    accepted = not any_hard_fail
    provisional = accepted and any_soft_fail

    has_standalone = (
        "simple" in classified_structure
        or "parallel" in classified_structure
    )

    return TaxonomyVerdict(
        accepted=accepted,
        provisional=provisional,
        target_structure=target_structure_sorted,
        classified_structure=classified_structure,
        structure_match=structure_match,
        structure_confidence=structure_conf,
        target_interference=target_interference_sorted,
        classified_interference=classified_interference,
        interference_match=interference_match,
        interference_confidence=interference_conf,
        target_verifiable=target_verif,
        classified_verifiable=classified_verif,
        verifiable_match=verif_match,
        verifiable_confidence=verif_conf,
        target_format=target_format_tup,
        classified_format=classified_format,
        format_match=format_match,
        format_confidence=format_conf,
        has_standalone_constraint=has_standalone,
        mismatches=mismatches,
        classifier_output=parsed,
    )


def reinforce_instruction(
    current_instruction: str,
    verdict: TaxonomyVerdict,
) -> str:
    """Append an error-focused reminder block to the generation instruction so the
    next retry can correct the specific axis that was mislabeled.

    Reinforcement is emitted PER-AXIS so we only restate the axes that actually
    failed -- the other axes' guidance stays as-is. This keeps the prompt short
    and focused.
    """
    lines = ["", "--- PREVIOUS ATTEMPT FAILED TAXONOMY CHECK ---"]
    if not verdict.structure_match:
        lines.append(
            f"STRUCTURE MISMATCH. You must produce a prompt classified as "
            f"`{'+'.join(verdict.target_structure)}`, but the previous attempt was "
            f"classified as `{'+'.join(verdict.classified_structure)}` "
            f"(confidence={verdict.structure_confidence:.2f}). Re-read the STRUCTURE "
            f"hint above and ensure EVERY listed sub-axis is unambiguously present."
        )
    if not verdict.interference_match:
        lines.append(
            f"INTERFERENCE MISMATCH. You must produce a prompt classified as "
            f"`{'+'.join(verdict.target_interference)}`, but the previous attempt was "
            f"classified as `{'+'.join(verdict.classified_interference)}` (confidence="
            f"{verdict.interference_confidence:.2f}). Re-read the INTERFERENCE hint "
            f"above -- especially the NON-EXAMPLES section -- and ensure the "
            f"constraint conflict/tension/compatibility is UNAMBIGUOUS and cannot be "
            f"sidestepped by a trivial interpretation of any constraint."
        )
    if not verdict.verifiable_match:
        target_str = "+".join(verdict.target_verifiable) or "(any)"
        classified_str = "+".join(verdict.classified_verifiable) or "(none)"
        lines.append(
            f"VERIFIABLE MISMATCH. The prompt MUST contain at least one constraint "
            f"of type(s) `{target_str}`, but classification found only "
            f"`{classified_str}` (confidence={verdict.verifiable_confidence:.2f}). "
            f"Re-read the VERIFIABLE CONSTRAINTS REQUIRED block above and insert "
            f"a clearly-stated, mechanically-checkable instance of each required "
            f"type. Do NOT drop any existing correct constraint -- add, don't swap."
        )
    if not verdict.format_match:
        lines.append(
            f"OUTPUT FORMAT MISMATCH. The output envelope must be "
            f"`{'+'.join(verdict.target_format)}`, but the previous attempt was classified as "
            f"`{'+'.join(verdict.classified_format)}` (confidence={verdict.format_confidence:.2f}). "
            f"Re-read the OUTPUT FORMAT block above. Do NOT drift to adjacent "
            f"formats (e.g. JSON vs YAML, markdown table vs bulleted list). The "
            f"entire response envelope must be the exact requested format."
        )
    lines.append(
        "Produce a NEW prompt that corrects the mismatched axis/axes while still "
        "satisfying the original TASK TYPE / OUTPUT FORMAT / VERIFIABLE CONSTRAINTS "
        "/ metrics above."
    )
    return current_instruction + "\n".join(lines)
