"""
Multi-modal amplification for the prompt generation pipeline.

4 amplification modes:
- tighten: Add constraints, narrow tolerances (v1.0 behavior)
- restructure: Change rhetorical framing, preserve constraints
- contextualize: Wrap bare constraints in realistic scenario
- implicitify: Convert explicit constraints to implicit ones

After amplification, re-extract features and verify Mahalanobis distance.
Revert to pre-amplification if the amplified version exits the acceptance ellipsoid.
"""

import logging
import random
from dataclasses import dataclass

import numpy as np

from stage1_specification.spec_decoder import GenerationSpec
from stage2_generation.meta_prompt_builder import build_amplification_prompt
from config.feature_space import (
    CategoricalLabels,
    extract_features,
    FeatureTransformConfig,
)
from config.gmm_model import GMMModel

logger = logging.getLogger(__name__)

AMPLIFICATION_MODES = ["tighten", "restructure", "contextualize", "implicitify"]


@dataclass
class AmplificationResult:
    original_prompt: str
    amplified_prompt: str
    mode_used: str
    original_features: np.ndarray
    amplified_features: np.ndarray
    original_mahal: float
    amplified_mahal: float
    reverted: bool
    kept_amplified: bool


def select_amplification_mode(
    spec: GenerationSpec,
    current_features: np.ndarray,
    gmm: GMMModel,
) -> str:
    """
    Select amplification mode based on prompt features vs target.

    Logic:
    - If constraint density is low relative to target → tighten
    - If framing is imperative and presentation is explicit_list → restructure
    - If scenario depth is bare_topic → contextualize
    - If presentation is explicit_list and density is adequate → implicitify
    - Default fallback → tighten
    """
    if spec.presentation_style == "explicit_list" and spec.constraint_count_target >= 3:
        if random.random() < 0.5:
            return "implicitify"
        return "restructure"

    if spec.scenario_depth == "bare_topic":
        return "contextualize"

    if spec.framing_style == "imperative" and spec.presentation_style == "explicit_list":
        return "restructure"

    return "tighten"


async def amplify_prompt(
    prompt_text: str,
    spec: GenerationSpec,
    labels: CategoricalLabels,
    transform_config: FeatureTransformConfig,
    gmm: GMMModel,
    client,
    mode: str | None = None,
) -> AmplificationResult:
    """
    Amplify a prompt and verify it stays within the acceptance ellipsoid.
    Reverts if amplification pushes outside.
    """
    original_features = extract_features(prompt_text, labels, transform_config)
    original_mahal = gmm.mahalanobis_distance(original_features, spec.component_k)

    if mode is None:
        mode = select_amplification_mode(spec, original_features, gmm)

    system, user = build_amplification_prompt(prompt_text, spec, mode)
    resp = await client.generate(user, system=system, temperature=0.9, max_tokens=1024)
    amplified_text = _clean_output(resp.text)

    amplified_features = extract_features(amplified_text, labels, transform_config)
    amplified_mahal = gmm.mahalanobis_distance(amplified_features, spec.component_k)

    threshold = gmm.acceptance_threshold(alpha=0.95)
    reverted = amplified_mahal > threshold
    kept_amplified = not reverted

    if reverted:
        logger.debug(
            f"Amplification reverted: mode={mode}, "
            f"d_M {original_mahal:.2f} -> {amplified_mahal:.2f} (threshold={threshold:.2f})"
        )

    return AmplificationResult(
        original_prompt=prompt_text,
        amplified_prompt=amplified_text if kept_amplified else prompt_text,
        mode_used=mode,
        original_features=original_features,
        amplified_features=amplified_features if kept_amplified else original_features,
        original_mahal=original_mahal,
        amplified_mahal=amplified_mahal,
        reverted=reverted,
        kept_amplified=kept_amplified,
    )


def _clean_output(text: str) -> str:
    text = text.strip()
    prefixes = [
        "Here is", "Here's", "Sure,", "Sure!", "Certainly",
        "Here is the evaluation prompt:", "Here is the prompt:",
        "Here is the amplified prompt:", "Here is the modified prompt:",
    ]
    for prefix in prefixes:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].lstrip(" :,\n")
    text = text.strip('"')
    return text.strip()
