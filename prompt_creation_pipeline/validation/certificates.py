"""
Validation certificates for the prompt generation pipeline.

Produces a statistical validation report comparing the synthetic prompt
distribution to the human distribution:
- MMD (Maximum Mean Discrepancy) with bootstrap CI and p-value
- Per-feature KS tests (continuous) and chi-squared tests (categorical)
- Mahalanobis acceptance rate (first-attempt and overall)
- Feature-variance monitor log
- Taxonomic distribution: actual vs. target
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from config.feature_space import CONTINUOUS_FEATURE_NAMES, get_categorical_feature_names
from config.gmm_model import compute_mmd

logger = logging.getLogger(__name__)


@dataclass
class FeatureTestResult:
    feature_name: str
    test_type: str
    statistic: float
    p_value: float
    passed: bool


@dataclass
class ValidationCertificate:
    mmd_value: float
    mmd_threshold: float
    mmd_passed: bool
    mmd_p_value: float
    per_feature_tests: list[FeatureTestResult]
    features_passing: int
    features_total: int
    acceptance_rate_first: float
    acceptance_rate_overall: float
    total_generated: int
    total_accepted: int
    total_retries: int
    distribution_comparison: dict
    spot_check_stats: dict
    variance_monitor_results: list[dict]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["per_feature_tests"] = [asdict(t) for t in self.per_feature_tests]
        return d

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Validation certificate saved to {path}")

    @property
    def overall_passed(self) -> bool:
        feature_pass_rate = self.features_passing / max(self.features_total, 1)
        return self.mmd_passed and feature_pass_rate >= 0.8


def generate_certificate(
    human_features: np.ndarray,
    synthetic_features: np.ndarray,
    mmd_threshold: float,
    first_attempt_accepts: int,
    total_attempts: int,
    total_retries: int,
    distribution_comparison: dict,
    spot_check_stats: dict,
    variance_results: list[dict],
    alpha: float = 0.05,
    n_bootstrap: int = 200,
) -> ValidationCertificate:
    """Generate a full validation certificate."""
    mmd_value = compute_mmd(human_features, synthetic_features)
    mmd_passed = mmd_value < mmd_threshold

    mmd_p_value = _bootstrap_mmd_pvalue(
        human_features, synthetic_features, mmd_value, n_bootstrap
    )

    n_cont = len(CONTINUOUS_FEATURE_NAMES)
    n_cont_actual = min(n_cont, human_features.shape[1], synthetic_features.shape[1])
    cat_names = get_categorical_feature_names()
    n_cat = len(cat_names)

    feature_tests = []

    for i in range(n_cont_actual):
        name = CONTINUOUS_FEATURE_NAMES[i] if i < len(CONTINUOUS_FEATURE_NAMES) else f"cont_{i}"
        stat, p = scipy_stats.ks_2samp(human_features[:, i], synthetic_features[:, i])
        feature_tests.append(FeatureTestResult(
            feature_name=name,
            test_type="KS",
            statistic=float(stat),
            p_value=float(p),
            passed=p > alpha,
        ))

    cat_start = n_cont_actual
    for j in range(n_cat):
        col_idx = cat_start + j
        if col_idx >= human_features.shape[1] or col_idx >= synthetic_features.shape[1]:
            break
        name = cat_names[j] if j < len(cat_names) else f"cat_{j}"

        h_col = human_features[:, col_idx]
        s_col = synthetic_features[:, col_idx]

        h_vals = np.unique(h_col)
        s_vals = np.unique(s_col)
        all_vals = np.union1d(h_vals, s_vals)

        if len(all_vals) <= 1:
            feature_tests.append(FeatureTestResult(
                feature_name=name, test_type="chi2",
                statistic=0.0, p_value=1.0, passed=True,
            ))
            continue

        h_counts = np.array([np.sum(h_col == v) for v in all_vals], dtype=float)
        s_counts = np.array([np.sum(s_col == v) for v in all_vals], dtype=float)

        h_counts = h_counts / h_counts.sum() * len(s_col)
        s_counts_raw = np.array([np.sum(s_col == v) for v in all_vals], dtype=float)

        mask = h_counts > 0
        if mask.sum() > 1:
            stat, p = scipy_stats.chisquare(s_counts_raw[mask], f_exp=h_counts[mask])
        else:
            stat, p = 0.0, 1.0

        feature_tests.append(FeatureTestResult(
            feature_name=name,
            test_type="chi2",
            statistic=float(stat),
            p_value=float(p),
            passed=p > alpha,
        ))

    features_passing = sum(1 for t in feature_tests if t.passed)
    features_total = len(feature_tests)

    acceptance_first = first_attempt_accepts / max(total_attempts, 1)
    acceptance_overall = (total_attempts - total_retries + first_attempt_accepts) / max(total_attempts, 1)

    cert = ValidationCertificate(
        mmd_value=float(mmd_value),
        mmd_threshold=float(mmd_threshold),
        mmd_passed=mmd_passed,
        mmd_p_value=float(mmd_p_value),
        per_feature_tests=feature_tests,
        features_passing=features_passing,
        features_total=features_total,
        acceptance_rate_first=float(acceptance_first),
        acceptance_rate_overall=float(acceptance_overall),
        total_generated=total_attempts,
        total_accepted=first_attempt_accepts,
        total_retries=total_retries,
        distribution_comparison=distribution_comparison,
        spot_check_stats=spot_check_stats,
        variance_monitor_results=variance_results,
    )

    logger.info(
        f"Validation certificate: MMD={'PASS' if mmd_passed else 'FAIL'} "
        f"({mmd_value:.6f} vs {mmd_threshold:.6f}), "
        f"features={features_passing}/{features_total} passing, "
        f"acceptance_rate_first={acceptance_first:.1%}"
    )

    return cert


def _bootstrap_mmd_pvalue(
    human_features: np.ndarray,
    synthetic_features: np.ndarray,
    observed_mmd: float,
    n_bootstrap: int,
) -> float:
    """Compute p-value via permutation test."""
    combined = np.vstack([human_features, synthetic_features])
    n_h = len(human_features)
    count_ge = 0

    for _ in range(n_bootstrap):
        perm = np.random.permutation(len(combined))
        X = combined[perm[:n_h]]
        Y = combined[perm[n_h:]]
        mmd_perm = compute_mmd(X, Y)
        if mmd_perm >= observed_mmd:
            count_ge += 1

    return (count_ge + 1) / (n_bootstrap + 1)
