"""
Per-prompt GMM-driven generation for the prompt generation pipeline.

Replaces batch generation with individual prompt loop:
1. Receive GenerationSpec + nearest exemplars + strategy
2. Generate via LLM
3. Extract features φ(candidate)
4. Return candidate with features for Mahalanobis testing
"""

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from stage1_specification.spec_decoder import GenerationSpec
from stage2_generation.strategies import Strategy
from stage2_generation.meta_prompt_builder import build_generation_prompt, build_contradiction_check_prompt
from stage2_generation.amplification import amplify_prompt, AmplificationResult
from config.feature_space import (
    CategoricalLabels,
    extract_features,
    FeatureTransformConfig,
)
from config.gmm_model import GMMModel
from config.human_exemplars import HumanExemplar

logger = logging.getLogger(__name__)


@dataclass
class CandidatePrompt:
    """A generated candidate prompt with its full provenance."""
    prompt_text: str
    spec: GenerationSpec
    strategy: Strategy
    exemplar_indices: list[int]
    exemplar_texts: list[str]
    features: np.ndarray | None = None
    mahalanobis_distance: float = 0.0
    component_k: int = 0
    x_target: np.ndarray | None = None
    difficulty_score: float = 0.0
    difficulty_model: str = ""
    model_agreement: bool | None = None
    amplification: AmplificationResult | None = None
    is_satisfiable: bool | None = None
    contradiction_note: str = ""
    generation_tokens: int = 0
    amplification_tokens: int = 0
    calibration_tokens: int = 0
    generation_latency_ms: float = 0.0
    prompt_id: str = ""
    retry_count: int = 0

    def final_prompt(self) -> str:
        if self.amplification and self.amplification.kept_amplified:
            return self.amplification.amplified_prompt
        return self.prompt_text

    def to_dict(self) -> dict:
        d = {
            "prompt_id": self.prompt_id,
            "prompt_text": self.final_prompt(),
            "original_prompt": self.prompt_text,
            "target_block": self.spec.target_block,
            "target_subcategory": self.spec.target_subcategory,
            "target_format": self.spec.target_format,
            "subcategory_description": self.spec.subcategory_description,
            "strategy_id": self.strategy.id,
            "strategy_name": self.strategy.name,
            "framing_style": self.spec.framing_style,
            "presentation_style": self.spec.presentation_style,
            "scenario_depth": self.spec.scenario_depth,
            "component_k": self.component_k,
            "mahalanobis_distance": self.mahalanobis_distance,
            "difficulty_score": self.difficulty_score,
            "difficulty_model": self.difficulty_model,
            "model_agreement": self.model_agreement,
            "is_satisfiable": self.is_satisfiable,
            "contradiction_note": self.contradiction_note,
            "amplification_mode": self.amplification.mode_used if self.amplification else None,
            "amplification_reverted": self.amplification.reverted if self.amplification else None,
            "generation_tokens": self.generation_tokens,
            "amplification_tokens": self.amplification_tokens,
            "calibration_tokens": self.calibration_tokens,
            "generation_latency_ms": self.generation_latency_ms,
            "retry_count": self.retry_count,
            "exemplar_count": len(self.exemplar_indices),
        }
        if self.x_target is not None:
            d["x_target"] = self.x_target.tolist()
        if self.features is not None:
            d["features"] = self.features.tolist()
        return d


async def generate_single_prompt(
    spec: GenerationSpec,
    strategy: Strategy,
    exemplars: list[HumanExemplar],
    exemplar_indices: list[int],
    client,
    transform_config: FeatureTransformConfig,
    gmm: GMMModel,
    amplify: bool = True,
) -> CandidatePrompt:
    """Generate a single candidate prompt from spec + strategy + exemplars."""
    temperature = (strategy.temperature_range[0] + strategy.temperature_range[1]) / 2
    if spec.temperature != 1.0:
        temperature = spec.temperature

    system, user = build_generation_prompt(spec, strategy, exemplars)

    start_time = time.monotonic()
    resp = await client.generate(user, system=system, temperature=temperature, max_tokens=1024)
    latency_ms = (time.monotonic() - start_time) * 1000

    prompt_text = _clean_output(resp.text)

    labels = CategoricalLabels(
        rhetorical_framing=spec.framing_style,
        constraint_presentation=spec.presentation_style,
        scenario_complexity=spec.scenario_depth,
        block=spec.target_block,
        subcategory=spec.target_subcategory,
    )
    features = extract_features(prompt_text, labels, transform_config)
    mahal_dist = gmm.mahalanobis_distance(features, spec.component_k)

    candidate = CandidatePrompt(
        prompt_text=prompt_text,
        spec=spec,
        strategy=strategy,
        exemplar_indices=exemplar_indices,
        exemplar_texts=[ex.prompt_text[:200] for ex in exemplars],
        features=features,
        mahalanobis_distance=mahal_dist,
        component_k=spec.component_k,
        x_target=spec.raw_x_target,
        generation_tokens=resp.input_tokens + resp.output_tokens,
        generation_latency_ms=latency_ms,
    )

    if amplify:
        amp_result = await amplify_prompt(
            prompt_text=prompt_text,
            spec=spec,
            labels=labels,
            transform_config=transform_config,
            gmm=gmm,
            client=client,
        )
        candidate.amplification = amp_result
        candidate.amplification_tokens = resp.input_tokens + resp.output_tokens
        if amp_result.kept_amplified:
            candidate.features = amp_result.amplified_features
            candidate.mahalanobis_distance = amp_result.amplified_mahal
        else:
            candidate.features = amp_result.original_features
            candidate.mahalanobis_distance = amp_result.original_mahal

    return candidate


def _clean_output(text: str) -> str:
    text = text.strip()
    prefixes = [
        "Here is", "Here's", "Sure,", "Sure!", "Certainly",
        "Here is the evaluation prompt:", "Here is the prompt:",
    ]
    for prefix in prefixes:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].lstrip(" :,\n")
    text = text.strip('"')
    return text.strip()
