"""
Mahalanobis Acceptance Gate for the prompt generation pipeline.

Replaces structural_validator.py + dedup_diversity.py with a single
mathematically grounded acceptance test.

Retry logic on rejection:
- Retry 1: clamp top-3 deviating features to 1.5σ, add corrective hints
- Retry 2: clamp top-5 features, reduce temperature by 0.2
- Retry 3: clamp all features outside 1σ, temp=0.5, switch to S7 fallback
"""

import logging
from dataclasses import dataclass, field

import numpy as np

from config.feature_space import CONTINUOUS_FEATURE_NAMES, FeatureTransformConfig
from config.gmm_model import GMMModel
from stage1_specification.spec_decoder import GenerationSpec, decode_specification

logger = logging.getLogger(__name__)

MAX_RETRIES = 3


@dataclass
class RejectionDiagnosis:
    """Diagnosis of why a candidate was rejected."""
    mahalanobis_distance: float
    threshold: float
    per_feature_z_scores: np.ndarray
    top_deviating_features: list[tuple[str, float]]
    retry_number: int


@dataclass
class AcceptanceResult:
    accepted: bool
    mahalanobis_distance: float
    threshold: float                       # effective (adaptive) threshold used
    base_threshold: float = 0.0            # chi2-based base threshold
    adaptive_threshold: float = 0.0        # base * widen(k)
    widen_factor: float = 1.0              # widen(k) applied
    diagnosis: RejectionDiagnosis | None = None


def test_acceptance(
    candidate_features: np.ndarray,
    component_k: int,
    gmm: GMMModel,
    alpha: float = 0.95,
) -> AcceptanceResult:
    """Test whether a candidate falls within the adaptive Mahalanobis ellipsoid.

    We compute both the base chi-squared threshold and a component-adaptive
    threshold widened by sqrt(median_N / N_k) (clipped to ADAPTIVE_WIDEN_MAX).
    Acceptance is decided on the adaptive threshold; callers still receive the
    base threshold for diagnostics.
    """
    d_M = gmm.mahalanobis_distance(candidate_features, component_k)
    base_threshold = gmm.acceptance_threshold(alpha=alpha)
    widen = gmm.component_widen_factor(component_k)
    adaptive_threshold = base_threshold * widen
    threshold = adaptive_threshold
    accepted = d_M <= threshold

    diagnosis = None
    if not accepted:
        z_scores = gmm.mahalanobis_per_feature(candidate_features, component_k)
        all_names = list(CONTINUOUS_FEATURE_NAMES) + _get_cat_names(gmm.n_features)
        feature_deviations = sorted(
            [(all_names[i] if i < len(all_names) else f"dim_{i}", float(abs(z_scores[i])))
             for i in range(len(z_scores))],
            key=lambda x: x[1],
            reverse=True,
        )
        diagnosis = RejectionDiagnosis(
            mahalanobis_distance=d_M,
            threshold=threshold,
            per_feature_z_scores=z_scores,
            top_deviating_features=feature_deviations[:10],
            retry_number=0,
        )

    return AcceptanceResult(
        accepted=accepted,
        mahalanobis_distance=d_M,
        threshold=threshold,
        base_threshold=base_threshold,
        adaptive_threshold=adaptive_threshold,
        widen_factor=widen,
        diagnosis=diagnosis,
    )


def adjust_spec_for_retry(
    spec: GenerationSpec,
    diagnosis: RejectionDiagnosis,
    retry_number: int,
    gmm: GMMModel,
    transform_config: FeatureTransformConfig,
) -> GenerationSpec:
    """
    Adjust a GenerationSpec based on rejection diagnosis for retry.
    
    Escalation:
    - Retry 1: clamp top-3, add hints, keep temperature
    - Retry 2: clamp top-5, add hints, reduce temperature by 0.2
    - Retry 3: clamp all outside 1σ, set temp=0.5, switch to S7
    """
    x_target = spec.raw_x_target
    if x_target is None:
        logger.warning("No x_target on spec, cannot adjust")
        return spec

    z_scores = diagnosis.per_feature_z_scores
    component_k = spec.component_k

    covs = gmm._get_covariance_matrices()[component_k]
    feature_stds = np.sqrt(np.diag(covs))
    feature_stds[feature_stds < 1e-8] = 1.0
    means = gmm.means_[component_k]

    n_cont = transform_config.continuous_dim
    adjusted_target = x_target.copy()

    if retry_number == 1:
        top_n = 3
        sigma_clamp = 1.5
    elif retry_number == 2:
        top_n = 5
        sigma_clamp = 1.5
    else:
        top_n = len(z_scores)
        sigma_clamp = 1.0

    sorted_indices = np.argsort(np.abs(z_scores))[::-1]
    clamped_features = []

    for rank, idx in enumerate(sorted_indices):
        if rank >= top_n:
            break
        if abs(z_scores[idx]) > sigma_clamp:
            lo = means[idx] - sigma_clamp * feature_stds[idx]
            hi = means[idx] + sigma_clamp * feature_stds[idx]
            adjusted_target[idx] = np.clip(adjusted_target[idx], lo, hi)
            if idx < len(CONTINUOUS_FEATURE_NAMES):
                clamped_features.append(CONTINUOUS_FEATURE_NAMES[idx])

    # Preserve the original block/subcategory through retries. Without this
    # override decode_specification would fall back to
    # _component_dominant_block, which may flip the block assignment if the
    # exemplar corpus is imbalanced. That would silently change the target block.
    new_spec = decode_specification(
        adjusted_target, component_k, transform_config,
        target_block=spec.target_block,
        target_subcategory=spec.target_subcategory,
        constraint_structure=spec.constraint_structure,
        interference_level=spec.interference_level,
        required_verifiable_subcats=spec.required_verifiable_subcats,
        output_format=spec.output_format,
        gmm=gmm,
    )
    new_spec.raw_x_target = adjusted_target
    new_spec.component_k = component_k
    new_spec.target_format = spec.target_format
    new_spec.subcategory_description = spec.subcategory_description

    hints = _generate_corrective_hints(clamped_features, z_scores, means, feature_stds, n_cont)
    new_spec.correction_hints = hints

    if retry_number == 2:
        new_spec.temperature = max(0.5, spec.temperature - 0.2)
    elif retry_number >= 3:
        new_spec.temperature = 0.5

    return new_spec


def _generate_corrective_hints(
    clamped_features: list[str],
    z_scores: np.ndarray,
    means: np.ndarray,
    feature_stds: np.ndarray,
    n_cont: int,
) -> list[str]:
    """Generate human-readable hints for the LLM based on clamped features."""
    hints = []

    feature_hint_map = {
        "sentence_count": lambda mu: f"Limit yourself to approximately {max(2, int(round(mu)))} sentences.",
        "constraint_count": lambda mu: f"Include approximately {max(1, int(round(mu)))} distinct verifiable constraints.",
        "constraint_density": lambda mu: f"Aim for about {mu:.1f} constraints per sentence.",
        "prompt_length_words": lambda mu: f"Keep the prompt to approximately {max(20, int(round(mu)))} words.",
        "avg_sentence_length": lambda mu: f"Write sentences averaging about {max(5, int(round(mu)))} words each.",
        "question_ratio": lambda mu: (
            "Include some questions in the prompt." if mu > 0.3
            else "Use mostly declarative/imperative sentences."
        ),
        "imperative_ratio": lambda mu: (
            "Use direct imperative commands (Write..., Create..., etc.)." if mu > 0.5
            else "Avoid overusing imperative commands."
        ),
    }

    for name in clamped_features:
        idx = list(CONTINUOUS_FEATURE_NAMES).index(name) if name in CONTINUOUS_FEATURE_NAMES else -1
        if idx >= 0 and name in feature_hint_map:
            hints.append(feature_hint_map[name](means[idx]))

    return hints


def _get_cat_names(total_features: int) -> list[str]:
    from config.feature_space import get_categorical_feature_names
    return get_categorical_feature_names()
