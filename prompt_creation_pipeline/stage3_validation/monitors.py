"""
Monitoring tools for the prompt generation pipeline.

QuotaTracker: per-block/subcategory counters with quota gating.
FeatureVarianceMonitor: detects mode collapse by comparing actual feature
variance to expected GMM variance every N accepted prompts.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from config.distribution import (
    DISTRIBUTION,
    STRUCTURE_TARGETS,
    INTERFERENCE_TARGETS,
    FORMAT_TARGETS,
    FORMAT_COMBO_TARGETS,
    FORMAT_BUCKET_MAP,
    VERIFIABLE_MARGINAL_TARGETS,
    canonical_structure_key,
    canonical_interference_key,
    canonical_format_key,
    canonical_verifiable_set,
    structure_quotas,
    interference_quotas,
    format_combo_quotas,
    format_bucket_quotas,
    verifiable_marginal_quotas,
    format_bucket_of,
    get_block_for_subcategory,
)
from config.gmm_model import GMMModel

logger = logging.getLogger(__name__)


class QuotaTracker:
    """Tracks accepted prompt counts per block and subcategory."""

    def __init__(self, total_override: int | None = None):
        self._block_counts: dict[str, int] = defaultdict(int)
        self._subcat_counts: dict[str, int] = defaultdict(int)
        self._block_targets: dict[str, int] = {}
        self._subcat_targets: dict[str, int] = {}

        for block_key, block in DISTRIBUTION.items():
            self._block_targets[block_key] = block["total"]
            for subcat_key, subcat in block["subcategories"].items():
                self._subcat_targets[subcat_key] = subcat["count"]

        # Phase 3: structure set + interference counters with global targets.
        # total_override lets small runs (e.g. 10 samples) scale targets down so
        # the minimax picker produces the requested proportions at batch size.
        self._total_target_override = total_override
        total = total_override if total_override is not None else self.total_target()
        self._structure_targets: dict[tuple[str, ...], int] = structure_quotas(total)
        self._interference_targets: dict[tuple[str, ...], int] = interference_quotas(total)
        self._structure_counts: dict[tuple[str, ...], int] = defaultdict(int)
        self._interference_counts: dict[tuple[str, ...], int] = defaultdict(int)
        # Joint (structure x interference) counter for independence diagnostics.
        self._joint_counts: dict[tuple[tuple[str, ...], tuple[str, ...]], int] = defaultdict(int)

        # Phase 4: output_format combos (like structure/interference) + verifiable marginals.
        self._format_combo_targets: dict[tuple[str, ...], int] = format_combo_quotas(total)
        self._format_combo_counts: dict[tuple[str, ...], int] = defaultdict(int)
        # Legacy bucket tracking for summary display.
        self._format_targets: dict[str, int] = format_bucket_quotas(total)
        self._format_counts: dict[str, int] = defaultdict(int)
        self._verif_targets: dict[str, int] = verifiable_marginal_quotas(total)
        self._verif_counts: dict[str, int] = defaultdict(int)
        # total prompts recorded -- used as the denominator for verifiable marginal
        # observed share (since each prompt independently tallies each of its
        # verifiable subcats).
        self._prompts_recorded: int = 0

    def record(
        self,
        block: str,
        subcategory: str,
        structure_set: tuple[str, ...] | None = None,
        interference: tuple[str, ...] | None = None,
        format_bucket: str | None = None,
        verifiable_subcats: tuple[str, ...] | None = None,
    ):
        self._block_counts[block] += 1
        self._subcat_counts[subcategory] += 1
        self._prompts_recorded += 1
        if structure_set is not None:
            key = canonical_structure_key(structure_set)
            self._structure_counts[key] += 1
            if interference is not None:
                i_key = canonical_interference_key(interference)
                self._joint_counts[(key, i_key)] += 1
        if interference is not None:
            i_key = canonical_interference_key(interference)
            self._interference_counts[i_key] += 1
        if format_bucket is not None:
            # Track combo (format_bucket may be a tuple or a bucket string).
            if isinstance(format_bucket, (tuple, list)):
                combo_key = canonical_format_key(format_bucket)
            elif "+" in str(format_bucket):
                combo_key = canonical_format_key(str(format_bucket).split("+"))
            else:
                combo_key = canonical_format_key(format_bucket)
            self._format_combo_counts[combo_key] += 1
            # Legacy bucket tracking.
            bucket_str = format_bucket_of(combo_key)
            self._format_counts[bucket_str] += 1
        if verifiable_subcats:
            for sc in verifiable_subcats:
                if sc in self._verif_targets:
                    self._verif_counts[sc] += 1

    def count(self, block: str) -> int:
        return self._block_counts.get(block, 0)

    def target(self, block: str) -> int:
        return self._block_targets.get(block, 0)

    def subcat_count(self, subcategory: str) -> int:
        return self._subcat_counts.get(subcategory, 0)

    def subcat_target(self, subcategory: str) -> int:
        return self._subcat_targets.get(subcategory, 0)

    def is_block_full(self, block: str) -> bool:
        return self.count(block) >= self.target(block)

    def is_subcat_full(self, subcategory: str) -> bool:
        return self.subcat_count(subcategory) >= self.subcat_target(subcategory)

    def total_accepted(self) -> int:
        return sum(self._block_counts.values())

    def total_target(self) -> int:
        return sum(self._block_targets.values())

    def all_quotas_met(self) -> bool:
        for block in self._block_targets:
            if not self.is_block_full(block):
                return False
        return True

    def get_deficit_summary(self) -> dict[str, dict[str, int]]:
        gaps = {}
        for block_key in self._block_targets:
            have = self.count(block_key)
            target = self.target(block_key)
            if have < target:
                gaps[block_key] = {"have": have, "target": target, "deficit": target - have}
        return gaps

    def pick_most_underserved_block(self) -> str:
        """Return the block with the largest normalized deficit (quota deficit /
        quota target). Used by the sampling path where the GMM no longer encodes
        block, so the sampler must explicitly choose a block before decoding."""
        best_block: str | None = None
        best_ratio = -1.0
        for block_key, target in self._block_targets.items():
            if target <= 0:
                continue
            have = self._block_counts.get(block_key, 0)
            if have >= target:
                continue
            ratio = (target - have) / target
            if ratio > best_ratio:
                best_ratio = ratio
                best_block = block_key
        if best_block is None:
            # Every block is at or above quota; fall back to the block that is
            # currently furthest below 1.0x its target in absolute terms.
            best_block = max(
                self._block_targets.keys(),
                key=lambda b: (
                    self._block_targets[b] - self._block_counts.get(b, 0)
                ),
            )
        return best_block

    def pick_most_underserved_structure(self) -> tuple[str, ...]:
        """Return the canonical structure-set tuple with the largest normalized
        deficit. Falls back to the least-covered structure if all are at quota."""
        best_key: tuple[str, ...] | None = None
        best_ratio = -1.0
        for key, target in self._structure_targets.items():
            if target <= 0:
                continue
            have = self._structure_counts.get(key, 0)
            if have >= target:
                continue
            ratio = (target - have) / target
            if ratio > best_ratio:
                best_ratio = ratio
                best_key = key
        if best_key is None:
            # All saturated against integer quota -- pick the smallest count
            # weighted by target ratio (so STRUCTURE_TARGETS proportions still drive).
            best_key = min(
                STRUCTURE_TARGETS.keys(),
                key=lambda k: self._structure_counts.get(k, 0) / max(STRUCTURE_TARGETS[k], 1e-9),
            )
        return best_key

    def pick_most_underserved_interference(self) -> tuple[str, ...]:
        """Return the interference combo with the largest normalized deficit."""
        best_key: tuple[str, ...] | None = None
        best_ratio = -1.0
        for key, target in self._interference_targets.items():
            if target <= 0:
                continue
            have = self._interference_counts.get(key, 0)
            if have >= target:
                continue
            ratio = (target - have) / target
            if ratio > best_ratio:
                best_ratio = ratio
                best_key = key
        if best_key is None:
            best_key = min(
                INTERFERENCE_TARGETS.keys(),
                key=lambda k: self._interference_counts.get(k, 0) / max(INTERFERENCE_TARGETS[k], 1e-9),
            )
        return best_key

    def pick_most_underserved_format_combo(self) -> tuple[str, ...]:
        """Return the format combo with the largest normalized deficit."""
        best_key: tuple[str, ...] | None = None
        best_ratio = -1.0
        for key, target in self._format_combo_targets.items():
            if target <= 0:
                continue
            have = self._format_combo_counts.get(key, 0)
            if have >= target:
                continue
            ratio = (target - have) / target
            if ratio > best_ratio:
                best_ratio = ratio
                best_key = key
        if best_key is None:
            best_key = min(
                FORMAT_COMBO_TARGETS.keys(),
                key=lambda k: self._format_combo_counts.get(k, 0) / max(FORMAT_COMBO_TARGETS[k], 1e-9),
            )
        return best_key

    def structure_distribution_summary(self) -> dict[str, dict]:
        """Return {structure_key_str: {have, target, share}} for reporting."""
        summary = {}
        total = max(1, sum(self._structure_counts.values()))
        for key, tgt in self._structure_targets.items():
            have = self._structure_counts.get(key, 0)
            summary["+".join(key)] = {
                "have": have,
                "target": tgt,
                "observed_share": round(have / total, 3),
                "target_share": round(STRUCTURE_TARGETS[key], 3),
            }
        return summary

    def interference_distribution_summary(self) -> dict[str, dict]:
        summary = {}
        total = max(1, sum(self._interference_counts.values()))
        for key, tgt in self._interference_targets.items():
            have = self._interference_counts.get(key, 0)
            display_key = "+".join(key)
            summary[display_key] = {
                "have": have,
                "target": tgt,
                "observed_share": round(have / total, 3),
                "target_share": round(INTERFERENCE_TARGETS[key], 3),
            }
        return summary

    # ------------------------------------------------------------------
    # Phase 4: format-bucket + verifiable-subcat pickers
    # ------------------------------------------------------------------

    def pick_most_underserved_format(self) -> str:
        """Return the format BUCKET with the largest normalized deficit."""
        best_key: str | None = None
        best_ratio = -1.0
        for key, target in self._format_targets.items():
            if target <= 0:
                continue
            have = self._format_counts.get(key, 0)
            if have >= target:
                continue
            ratio = (target - have) / target
            if ratio > best_ratio:
                best_ratio = ratio
                best_key = key
        if best_key is None:
            best_key = min(
                FORMAT_TARGETS.keys(),
                key=lambda k: self._format_counts.get(k, 0) / max(FORMAT_TARGETS[k], 1e-9),
            )
        return best_key

    def pick_verifiable_set_to_add(self, k: int = 2) -> tuple[str, ...]:
        """Return the top-`k` verifiable subcats with the largest normalized deficit.

        The generator is then told "your prompt MUST include at least one constraint of
        type X and one of type Y". 1 <= k <= 3 is the expected range.
        """
        k = max(1, min(3, int(k)))
        scored: list[tuple[float, str]] = []
        for subcat, target in self._verif_targets.items():
            if target <= 0:
                continue
            have = self._verif_counts.get(subcat, 0)
            deficit = max(0, target - have)
            scored.append((deficit / max(target, 1), subcat))
        if not scored:
            return ("word_count",)
        scored.sort(key=lambda x: (-x[0], x[1]))
        picked = [sc for _, sc in scored[:k]]
        # Always include at least one; canonicalise ordering
        return canonical_verifiable_set(picked)

    def format_distribution_summary(self) -> dict[str, dict]:
        summary = {}
        total = max(1, sum(self._format_counts.values()))
        for key, tgt in self._format_targets.items():
            have = self._format_counts.get(key, 0)
            summary[key] = {
                "have": have,
                "target": tgt,
                "observed_share": round(have / total, 3),
                "target_share": round(FORMAT_TARGETS.get(key, 0.0), 3),
            }
        return summary

    def format_combo_distribution_summary(self) -> dict[str, dict]:
        summary = {}
        total = max(1, sum(self._format_combo_counts.values()))
        for key, tgt in self._format_combo_targets.items():
            label = "+".join(key)
            have = self._format_combo_counts.get(key, 0)
            summary[label] = {
                "have": have,
                "target": tgt,
                "observed_share": round(have / total, 3),
                "target_share": round(FORMAT_COMBO_TARGETS.get(key, 0.0), 3),
            }
        return summary

    def verifiable_distribution_summary(self) -> dict[str, dict]:
        """Per-subcat marginal summary. `observed_share` is the fraction of prompts
        that carry this subcat (values can exceed 1.0 if a single subcat were to
        exceed the number of prompts, which is impossible by construction). Each
        marginal is computed independently (prompts carry multiple subcats)."""
        summary = {}
        denom = max(1, self._prompts_recorded)
        for subcat, tgt in self._verif_targets.items():
            have = self._verif_counts.get(subcat, 0)
            summary[subcat] = {
                "have": have,
                "target": tgt,
                "observed_share": round(have / denom, 3),
                "target_share": round(VERIFIABLE_MARGINAL_TARGETS.get(subcat, 0.0), 3),
            }
        return summary

    # ------------------------------------------------------------------
    # 4-axis joint-deficit picker (block, subcat, structure, interference, format)
    # ------------------------------------------------------------------

    def _normalized_deficit(self, have: int, target: int) -> float:
        if target <= 0:
            return 0.0
        if have >= target:
            return 0.0
        return (target - have) / target

    def assign_next_spec(self) -> dict:
        """Pick the next (block, subcategory, structure_set, interference_level,
        verifiable_subcats, output_format_bucket) by MAXIMIZING the MIN normalized
        deficit across axes (minimax over the 4+ independent axes).

        Returns a dict with keys:
            block, subcategory, structure_set (tuple), interference, format_bucket,
            verifiable_subcats (tuple).

        Strategy:
          - For each block->subcategory pair that still has a positive deficit (or
            the least-saturated if none do), score by the MIN of:
              norm_deficit(block), norm_deficit(subcat), norm_deficit(format_bucket_of(subcat)).
            Pick argmax -- this is minimax, giving priority to the most-starved
            axis while not letting the other axes starve.
          - Then independently pick structure and interference via their own
            most-underserved pickers (these axes are orthogonal to the subcat
            choice in this design).
          - Then pick verifiable subcats via pick_verifiable_set_to_add.
        """
        best_block: str | None = None
        best_sub: str | None = None
        best_min = -1.0
        best_sum = -1.0
        for block_key, block_cfg in DISTRIBUTION.items():
            block_target = int(block_cfg.get("total", 0))
            block_have = self._block_counts.get(block_key, 0)
            block_def = self._normalized_deficit(block_have, block_target)
            for sub_key, sub_cfg in block_cfg.get("subcategories", {}).items():
                sub_target = int(sub_cfg.get("count", 0))
                sub_have = self._subcat_counts.get(sub_key, 0)
                sub_def = self._normalized_deficit(sub_have, sub_target)
                bucket = format_bucket_of(sub_cfg.get("format", "prose"))
                fmt_target = self._format_targets.get(bucket, 0)
                fmt_have = self._format_counts.get(bucket, 0)
                fmt_def = self._normalized_deficit(fmt_have, fmt_target)
                score_min = min(block_def, sub_def, fmt_def)
                score_sum = block_def + sub_def + fmt_def
                if (score_min > best_min) or (
                    score_min == best_min and score_sum > best_sum
                ):
                    best_min = score_min
                    best_sum = score_sum
                    best_block = block_key
                    best_sub = sub_key
        if best_block is None or best_sub is None:
            # Every axis saturated -- fall back to most-underserved block.
            best_block = self.pick_most_underserved_block()
            best_sub = self.pick_underserved_subcategory(best_block)

        structure = self.pick_most_underserved_structure()
        interference = self.pick_most_underserved_interference()
        format_combo = self.pick_most_underserved_format_combo()
        verif = self.pick_verifiable_set_to_add(k=2)
        sub_cfg = (
            DISTRIBUTION.get(best_block, {}).get("subcategories", {}).get(best_sub, {})
        )
        fmt_bucket = format_bucket_of(format_combo)
        return {
            "block": best_block,
            "subcategory": best_sub,
            "structure_set": structure,
            "interference": interference,
            "format_combo": format_combo,
            "format_bucket": fmt_bucket,
            "subcategory_format": sub_cfg.get("format", "prose"),
            "verifiable_subcats": verif,
        }

    def pick_underserved_subcategory(self, block: str) -> str:
        """Return the subcategory within `block` that has the largest normalized
        deficit. Falls back to any subcategory of the block if all are full."""
        block_cfg = DISTRIBUTION.get(block, {})
        subcats = block_cfg.get("subcategories", {})
        if not subcats:
            return f"{block}1_unknown"
        best_sub: str | None = None
        best_ratio = -1.0
        for sub_key, sub_cfg in subcats.items():
            target = int(sub_cfg.get("count", 0))
            if target <= 0:
                continue
            have = self._subcat_counts.get(sub_key, 0)
            if have >= target:
                continue
            ratio = (target - have) / target
            if ratio > best_ratio:
                best_ratio = ratio
                best_sub = sub_key
        if best_sub is None:
            best_sub = max(
                subcats.keys(),
                key=lambda s: (
                    int(subcats[s].get("count", 0))
                    - self._subcat_counts.get(s, 0)
                ),
            )
        return best_sub

    def compute_adjusted_weights(self, gmm: GMMModel) -> np.ndarray:
        """
        Deficit-proportional reweighting using soft component-to-block mapping.
        Components mapping to under-filled blocks get boosted proportionally.
        """
        pi = gmm.weights_.copy()
        fractions = gmm.component_block_fractions

        for k in range(len(pi)):
            block_fracs = fractions.get(k, {})
            boost = 0.0
            for block, frac in block_fracs.items():
                filled = self.count(block)
                tgt = self.target(block)
                if tgt > 0:
                    deficit_ratio = max(0, (tgt - filled) / tgt)
                    boost += frac * deficit_ratio
            pi[k] *= (1.0 + boost)

        total = pi.sum()
        if total > 0:
            pi /= total
        else:
            pi = np.ones(len(pi)) / len(pi)

        return pi

    def log_status(self):
        total = self.total_accepted()
        target = self.total_target()
        logger.info(f"Quota status: {total}/{target} total")
        for block_key in sorted(self._block_targets):
            have = self.count(block_key)
            tgt = self.target(block_key)
            status = "FULL" if have >= tgt else f"{have}/{tgt}"
            logger.info(f"  Block {block_key}: {status}")


@dataclass
class VarianceCheckResult:
    check_number: int
    features_checked: int
    low_variance_features: list[str]
    variance_ratios: dict[str, float]
    mode_collapse_detected: bool
    recommended_actions: list[str]


class FeatureVarianceMonitor:
    """
    Monitors feature variance across accepted prompts.
    Every check_interval accepted prompts, compares actual variance to
    expected GMM variance. Alerts on potential mode collapse.
    """

    def __init__(
        self,
        gmm: GMMModel,
        check_interval: int = 100,
        min_ratio: float = 0.3,
    ):
        self.gmm = gmm
        self.check_interval = check_interval
        self.min_ratio = min_ratio
        self._feature_buffer: list[np.ndarray] = []
        self._check_count = 0
        self._results: list[VarianceCheckResult] = []

    def record(self, features: np.ndarray):
        self._feature_buffer.append(features)

    def should_check(self) -> bool:
        return len(self._feature_buffer) >= self.check_interval

    def run_check(self, feature_names: list[str] | None = None) -> VarianceCheckResult:
        """Compare actual feature variance to expected GMM variance."""
        self._check_count += 1

        if len(self._feature_buffer) < 2:
            result = VarianceCheckResult(
                check_number=self._check_count,
                features_checked=0,
                low_variance_features=[],
                variance_ratios={},
                mode_collapse_detected=False,
                recommended_actions=[],
            )
            self._results.append(result)
            return result

        actual = np.array(self._feature_buffer)
        actual_var = np.var(actual, axis=0)

        expected_var = self._compute_expected_variance()

        ratios = {}
        low_variance = []
        n_features = len(actual_var)

        for i in range(n_features):
            name = feature_names[i] if feature_names and i < len(feature_names) else f"dim_{i}"
            if expected_var[i] > 1e-8:
                ratio = float(actual_var[i] / expected_var[i])
                ratios[name] = ratio
                if ratio < self.min_ratio:
                    low_variance.append(name)

        mode_collapse = len(low_variance) > n_features * 0.3
        actions = []
        if mode_collapse:
            actions.append("Increase generation temperature by 0.1")
            actions.append("Force strategy rotation (avoid repeating last strategy)")
            logger.warning(
                f"Variance check #{self._check_count}: mode collapse detected! "
                f"{len(low_variance)}/{n_features} features below threshold"
            )
        else:
            logger.info(
                f"Variance check #{self._check_count}: OK "
                f"({len(low_variance)} low-variance features)"
            )

        self._feature_buffer = []

        result = VarianceCheckResult(
            check_number=self._check_count,
            features_checked=n_features,
            low_variance_features=low_variance,
            variance_ratios=ratios,
            mode_collapse_detected=mode_collapse,
            recommended_actions=actions,
        )
        self._results.append(result)
        return result

    def _compute_expected_variance(self) -> np.ndarray:
        """Expected variance from the GMM (mixture of component variances + mean spread)."""
        weights = self.gmm.weights_
        means = self.gmm.means_
        covs = self.gmm._get_covariance_matrices()

        mixture_mean = np.average(means, axis=0, weights=weights)

        var_within = np.zeros(self.gmm.n_features)
        var_between = np.zeros(self.gmm.n_features)

        for k in range(self.gmm.n_components):
            var_within += weights[k] * np.diag(covs[k])
            diff = means[k] - mixture_mean
            var_between += weights[k] * (diff ** 2)

        return var_within + var_between

    @property
    def all_results(self) -> list[VarianceCheckResult]:
        return self._results
