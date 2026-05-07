"""
Feature space for the GMM-sampled generation pipeline.

Implements φ(p): prompt -> R^d feature vector with:
- Continuous features (auto-extracted from text)
- Categorical features (LLM-classified, one-hot encoded)
- Pre-GMM transforms for skewed features (log1p / Yeo-Johnson)
- Standardization fitted on human set, frozen for inference
"""

import re
import logging
from dataclasses import dataclass, field

import numpy as np
from scipy import stats as scipy_stats

from utils.constraint_parser import parse_constraints

logger = logging.getLogger(__name__)

RHETORICAL_FRAMINGS = [
    "imperative", "conversational", "contextual", "narrative", "question_based"
]
CONSTRAINT_PRESENTATIONS = ["explicit_list", "embedded", "implicit", "mixed"]
SCENARIO_COMPLEXITIES = ["bare_topic", "light_context", "rich_scenario"]

ALL_BLOCKS = ["A", "B", "C", "D", "E", "G", "H"]

# Taxonomy labels that are quota-routed, not GMM-encoded, so they do NOT appear in
# encode_categorical() / get_categorical_feature_names(). They live on CategoricalLabels
# to keep the bookkeeping on one struct.
CONSTRAINT_STRUCTURES = ["simple", "parallel", "chain", "conditional"]
INTERFERENCE_LEVELS = ["compatible", "tension", "contradictory"]
# Verifiable constraint type (multi-label over 17 subcats) and output format
# (multi-label over 14 values). Canonical lists live in config.classifier_rubrics
# to avoid duplication; re-export for callers.
from config.classifier_rubrics import (  # noqa: E402
    VERIFIABLE_SUBCATEGORIES,
    OUTPUT_FORMATS,
)

# Bumps whenever the pipeline's categorical schema changes enough that cached
# GMM / exemplar / classification artifacts should be invalidated.
SCHEMA_VERSION = 9

CONTINUOUS_FEATURE_NAMES = [
    "avg_sentence_length",
    "sentence_count",
    "type_token_ratio",
    "constraint_count",
    "constraint_density",
    "prompt_length_chars",
    "prompt_length_words",
    "question_ratio",
    "imperative_ratio",
]


@dataclass
class FeatureTransformConfig:
    """Stores transform decisions and standardization params fitted on human set."""
    skew_transforms: dict[str, str] = field(default_factory=dict)
    yj_lambdas: dict[str, float] = field(default_factory=dict)
    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    continuous_dim: int = 0
    categorical_dim: int = 0
    total_dim: int = 0
    feature_names: list[str] = field(default_factory=list)

    def save(self, path: str):
        import json
        data = {
            "skew_transforms": self.skew_transforms,
            "yj_lambdas": self.yj_lambdas,
            "means": self.means.tolist() if self.means is not None else None,
            "stds": self.stds.tolist() if self.stds is not None else None,
            "continuous_dim": self.continuous_dim,
            "categorical_dim": self.categorical_dim,
            "total_dim": self.total_dim,
            "feature_names": self.feature_names,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "FeatureTransformConfig":
        import json
        with open(path) as f:
            data = json.load(f)
        cfg = cls()
        cfg.skew_transforms = data["skew_transforms"]
        cfg.yj_lambdas = data.get("yj_lambdas", {})
        cfg.means = np.array(data["means"]) if data["means"] else None
        cfg.stds = np.array(data["stds"]) if data["stds"] else None
        cfg.continuous_dim = data["continuous_dim"]
        cfg.categorical_dim = data["categorical_dim"]
        cfg.total_dim = data["total_dim"]
        cfg.feature_names = data["feature_names"]
        return cfg


@dataclass
class CategoricalLabels:
    """LLM-classified categorical features for a prompt.

    Note on GMM encoding: only the first five fields are currently included in
    encode_categorical() (rhetorical_framing, constraint_presentation, scenario_complexity,
    block, subcategory). The taxonomy fields below are **quota-routed**, not
    GMM-encoded -- they drive spec selection and post-generation validation but are not
    part of phi(p). See config/classifier_rubrics.py for the active schema tiers.

    Multi-label note: constraint_structure is a SET (canonicalised as a sorted tuple).
    Always contains exactly one of {"simple", "parallel"}, optionally plus any subset of
    {"chain", "conditional"}.
    """
    rhetorical_framing: str = "imperative"
    constraint_presentation: str = "explicit_list"
    scenario_complexity: str = "bare_topic"
    block: str = "A"
    subcategory: str = "A1_json_schema"

    # Quota-routed taxonomy labels.
    constraint_structure: tuple[str, ...] = ("simple",)  # multi-label; canonicalised tuple
    interference_level: tuple[str, ...] = ("compatible",)  # multi-label; canonicalised tuple
    verifiable_subcats: tuple[str, ...] = ("word_count",)  # multi-label; canonicalised tuple
    output_format: tuple[str, ...] = ("prose",)  # multi-label; canonicalised tuple

    # Classifier confidence for each taxonomy label, in [0, 1]. Default 0.5 means
    # "unknown / no classifier signal"; the taxonomy gate treats low-confidence
    # mismatches leniently.
    constraint_structure_confidence: float = 0.5
    interference_level_confidence: float = 0.5
    verifiable_subcats_confidence: float = 0.5
    output_format_confidence: float = 0.5


def extract_continuous_features(prompt_text: str) -> dict[str, float]:
    """Extract continuous features from raw prompt text."""
    words = prompt_text.split()
    word_count = len(words)
    char_count = len(prompt_text)

    sentences = re.split(r'[.!?]+', prompt_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_count = max(len(sentences), 1)

    avg_sentence_length = word_count / sentence_count

    unique_words = set(w.lower() for w in words)
    type_token_ratio = len(unique_words) / max(word_count, 1)

    parsed = parse_constraints(prompt_text)
    constraint_count = parsed.total_verifiable
    constraint_density = constraint_count / max(sentence_count, 1)

    question_sentences = sum(1 for s in sentences if s.strip().endswith("?"))
    question_ratio = question_sentences / max(sentence_count, 1)

    imperative_starters = {
        "write", "create", "generate", "make", "list", "describe", "explain",
        "provide", "return", "build", "design", "compose", "draft", "produce",
        "output", "format", "include", "use", "do", "ensure", "keep", "avoid",
    }
    imperative_count = sum(
        1 for s in sentences
        if s.split() and s.split()[0].lower() in imperative_starters
    )
    imperative_ratio = imperative_count / max(sentence_count, 1)

    return {
        "avg_sentence_length": avg_sentence_length,
        "sentence_count": float(sentence_count),
        "type_token_ratio": type_token_ratio,
        "constraint_count": float(constraint_count),
        "constraint_density": constraint_density,
        "prompt_length_chars": float(char_count),
        "prompt_length_words": float(word_count),
        "question_ratio": question_ratio,
        "imperative_ratio": imperative_ratio,
    }


def encode_categorical(labels: CategoricalLabels) -> np.ndarray:
    """One-hot encode categorical features for the GMM.

    The `block` one-hot was REMOVED from this encoding. Block is an assigned
    taxonomy label, not a statistical style feature, and the block one-hot was
    producing pathological Mahalanobis distances for imbalanced block distributions,
    leaving near-zero variance on minority block dimensions. Block is now quota-routed
    via QuotaTracker + component_block_fractions, outside of the GMM feature space.

    subcategory, constraint_structure, interference_level are likewise taxonomy labels
    and are not encoded here either.
    """
    parts = []

    vec = [0.0] * len(RHETORICAL_FRAMINGS)
    if labels.rhetorical_framing in RHETORICAL_FRAMINGS:
        vec[RHETORICAL_FRAMINGS.index(labels.rhetorical_framing)] = 1.0
    parts.extend(vec)

    vec = [0.0] * len(CONSTRAINT_PRESENTATIONS)
    if labels.constraint_presentation in CONSTRAINT_PRESENTATIONS:
        vec[CONSTRAINT_PRESENTATIONS.index(labels.constraint_presentation)] = 1.0
    parts.extend(vec)

    complexity_map = {"bare_topic": 0.0, "light_context": 0.5, "rich_scenario": 1.0}
    parts.append(complexity_map.get(labels.scenario_complexity, 0.0))

    return np.array(parts, dtype=np.float64)


def get_categorical_feature_names() -> list[str]:
    """Return ordered names for all GMM-encoded categorical feature dimensions.

    Block is intentionally excluded (see encode_categorical docstring).
    """
    names = []
    names.extend([f"rf_{f}" for f in RHETORICAL_FRAMINGS])
    names.extend([f"cp_{p}" for p in CONSTRAINT_PRESENTATIONS])
    names.append("scenario_complexity")
    return names


def fit_transform_config(
    raw_continuous: np.ndarray,
    skew_threshold_strong: float = 1.0,
    skew_threshold_moderate: float = 0.5,
) -> FeatureTransformConfig:
    """
    Fit transforms + standardization on the human prompt feature matrix.
    
    For each continuous feature:
    - |skewness| > 1.0: apply log1p transform
    - 0.5 < |skewness| <= 1.0: apply Yeo-Johnson transform
    - |skewness| <= 0.5: no transform
    
    Then standardize (zero-mean, unit-variance).
    """
    n_samples, n_cont = raw_continuous.shape
    config = FeatureTransformConfig()
    config.continuous_dim = n_cont
    config.categorical_dim = len(get_categorical_feature_names())
    config.total_dim = n_cont + config.categorical_dim

    transformed = raw_continuous.copy()

    for i, name in enumerate(CONTINUOUS_FEATURE_NAMES):
        col = raw_continuous[:, i]
        skewness = scipy_stats.skew(col)

        if abs(skewness) > skew_threshold_strong:
            transformed[:, i] = np.log1p(np.abs(col)) * np.sign(col)
            config.skew_transforms[name] = "log1p"
            logger.info(f"Feature '{name}': skewness={skewness:.2f} -> log1p transform")
        elif abs(skewness) > skew_threshold_moderate:
            transformed_col, lmbda = scipy_stats.yeojohnson(col)
            transformed[:, i] = transformed_col
            config.skew_transforms[name] = "yeojohnson"
            config.yj_lambdas[name] = float(lmbda)
            logger.info(f"Feature '{name}': skewness={skewness:.2f} -> Yeo-Johnson (λ={lmbda:.3f})")
        else:
            config.skew_transforms[name] = "none"

    config.means = transformed.mean(axis=0)
    config.stds = transformed.std(axis=0)
    config.stds[config.stds < 1e-8] = 1.0

    config.feature_names = list(CONTINUOUS_FEATURE_NAMES) + get_categorical_feature_names()

    return config


def apply_transforms(
    raw_continuous: np.ndarray,
    config: FeatureTransformConfig,
) -> np.ndarray:
    """Apply fitted transforms + standardization to continuous features."""
    transformed = raw_continuous.copy()
    for i, name in enumerate(CONTINUOUS_FEATURE_NAMES):
        t = config.skew_transforms.get(name, "none")
        if t == "log1p":
            transformed[:, i] = np.log1p(np.abs(raw_continuous[:, i])) * np.sign(raw_continuous[:, i])
        elif t == "yeojohnson":
            lmbda = config.yj_lambdas[name]
            transformed[:, i] = scipy_stats.yeojohnson(raw_continuous[:, i], lmbda=lmbda)

    standardized = (transformed - config.means) / config.stds
    return standardized


def extract_features(
    prompt_text: str,
    labels: CategoricalLabels,
    config: FeatureTransformConfig,
) -> np.ndarray:
    """
    Full feature extraction: continuous + categorical, transformed + standardized.
    Returns a single feature vector of dimension config.total_dim.
    """
    cont_dict = extract_continuous_features(prompt_text)
    raw_cont = np.array([cont_dict[name] for name in CONTINUOUS_FEATURE_NAMES]).reshape(1, -1)
    std_cont = apply_transforms(raw_cont, config).flatten()
    cat = encode_categorical(labels)
    return np.concatenate([std_cont, cat])


def extract_features_batch(
    prompt_texts: list[str],
    labels_list: list[CategoricalLabels],
    config: FeatureTransformConfig,
) -> np.ndarray:
    """Batch feature extraction. Returns (N, D) matrix."""
    raw_conts = []
    cats = []
    for text, labels in zip(prompt_texts, labels_list):
        cont_dict = extract_continuous_features(text)
        raw_conts.append([cont_dict[name] for name in CONTINUOUS_FEATURE_NAMES])
        cats.append(encode_categorical(labels))

    raw_cont_matrix = np.array(raw_conts)
    std_cont_matrix = apply_transforms(raw_cont_matrix, config)
    cat_matrix = np.array(cats)
    return np.hstack([std_cont_matrix, cat_matrix])
