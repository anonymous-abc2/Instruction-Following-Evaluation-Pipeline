"""
GMM model for the prompt generation pipeline.

Handles:
- GMM fitting with BIC model selection (K in [4, 20])
- Covariance regularization (reg_covar=1e-4, full -> tied fallback)
- Sampling with quota gating
- Per-component Mahalanobis distance
- Cholesky-transformed brute-force nearest-neighbor retrieval
- Bootstrap MMD threshold computation
- Model persistence (save/load)
"""

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import chi2
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)

DEFAULT_REG_COVAR = 1e-2
K_RANGE = range(4, 21)
CONDITION_NUMBER_THRESHOLD = 1e6

# Adaptive per-component Mahalanobis threshold widening.
# widen(k) = sqrt(median_N / max(N_k, 1)), clipped to ADAPTIVE_WIDEN_MAX.
# Sparse components (few exemplars attached) get a wider ellipsoid so that
# samples do not hit d_M ~ 100 "dead-ends"; dense components stay at base.
ADAPTIVE_WIDEN_MAX = 3.0


@dataclass
class GMMFitResult:
    best_k: int
    bic_scores: dict[int, float]
    covariance_type: str
    fell_back: bool


class GMMModel:
    """Fitted GMM with Mahalanobis distance and nearest-neighbor support."""

    def __init__(self):
        self.gmm: GaussianMixture | None = None
        self.n_components: int = 0
        self.n_features: int = 0
        self.covariance_type: str = "full"
        self._inv_covariances: list[np.ndarray] = []
        self._cholesky_factors: list[np.ndarray] = []
        self._human_features: np.ndarray | None = None
        self._human_features_transformed: dict[int, np.ndarray] = {}
        self._component_block_fractions: dict[int, dict[str, float]] = {}
        self._mmd_threshold: float | None = None
        # Phase E: per-component exemplar counts populated by set_component_sample_counts
        # (also populated implicitly by set_component_block_fractions from human_features).
        self._component_sample_counts: dict[int, int] = {}

    @property
    def weights_(self) -> np.ndarray:
        return self.gmm.weights_.copy()

    @property
    def means_(self) -> np.ndarray:
        return self.gmm.means_

    def fit(
        self,
        feature_vectors: np.ndarray,
        reg_covar: float = DEFAULT_REG_COVAR,
        max_dominant_weight: float = 0.25,
    ) -> GMMFitResult:
        """Fit GMM with BIC model selection.

        Tries covariance types in order of expressiveness: full → diag → tied.
        After fitting, rejects any result where a single component captures
        more than max_dominant_weight of the mixture (prevents collapse into
        one mega-cluster that makes sampling monotonous).
        """
        n_samples, n_features = feature_vectors.shape
        self.n_features = n_features
        logger.info(f"Fitting GMM on {n_samples} samples, {n_features} features")

        cov_types = ["full", "diag", "tied"]
        best_result = None

        for cov_type in cov_types:
            result = self._fit_with_type(feature_vectors, cov_type, reg_covar)
            max_w = float(self.gmm.weights_.max()) if self.gmm else 1.0

            if cov_type == "full" and not self._check_condition_numbers():
                logger.warning(f"{cov_type}: ill-conditioned, skipping")
                continue

            if max_w > max_dominant_weight:
                logger.warning(
                    f"{cov_type} (K={result.best_k}): dominant component has "
                    f"weight {max_w:.2f} > {max_dominant_weight}, trying next type"
                )
                if best_result is None:
                    best_result = result
                continue

            best_result = result
            logger.info(
                f"{cov_type} (K={result.best_k}): max weight {max_w:.2f}, accepted"
            )
            break

        if best_result is None:
            best_result = self._fit_with_type(feature_vectors, "tied", reg_covar)

        self.covariance_type = best_result.covariance_type
        self.n_components = best_result.best_k
        self._precompute_inverse_covariances()
        self._precompute_cholesky_factors()

        logger.info(
            f"GMM fitted: K={best_result.best_k}, type={best_result.covariance_type}, "
            f"BIC={best_result.bic_scores[best_result.best_k]:.1f}, "
            f"max_weight={float(self.gmm.weights_.max()):.3f}"
        )
        return best_result

    def _fit_with_type(
        self,
        features: np.ndarray,
        cov_type: str,
        reg_covar: float,
    ) -> GMMFitResult:
        bic_scores = {}
        best_bic = float("inf")
        best_k = K_RANGE.start
        best_gmm = None

        for k in K_RANGE:
            try:
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type=cov_type,
                    reg_covar=reg_covar,
                    max_iter=300,
                    n_init=3,
                    random_state=42,
                )
                gmm.fit(features)
                bic = gmm.bic(features)
                bic_scores[k] = bic
                if bic < best_bic:
                    best_bic = bic
                    best_k = k
                    best_gmm = gmm
            except Exception as e:
                logger.warning(f"GMM fitting failed for K={k}, type={cov_type}: {e}")
                bic_scores[k] = float("inf")

        self.gmm = best_gmm
        return GMMFitResult(
            best_k=best_k,
            bic_scores=bic_scores,
            covariance_type=cov_type,
            fell_back=False,
        )

    def _check_condition_numbers(self) -> bool:
        if self.gmm is None:
            return False
        covs = self._get_covariance_matrices()
        for k, cov in enumerate(covs):
            cond = np.linalg.cond(cov)
            if cond > CONDITION_NUMBER_THRESHOLD:
                logger.warning(f"Component {k}: condition number = {cond:.1e}")
                return False
        return True

    def _get_covariance_matrices(self) -> list[np.ndarray]:
        if self.covariance_type == "full":
            return [self.gmm.covariances_[k] for k in range(self.gmm.n_components)]
        elif self.covariance_type == "tied":
            return [self.gmm.covariances_.copy() for _ in range(self.gmm.n_components)]
        elif self.covariance_type == "diag":
            return [np.diag(self.gmm.covariances_[k]) for k in range(self.gmm.n_components)]
        else:
            return [self.gmm.covariances_[k] * np.eye(self.n_features)
                    for k in range(self.gmm.n_components)]

    def _precompute_inverse_covariances(self):
        self._inv_covariances = []
        for cov in self._get_covariance_matrices():
            try:
                inv = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                inv = np.linalg.pinv(cov)
            self._inv_covariances.append(inv)

    def _precompute_cholesky_factors(self):
        """Precompute L_k = cholesky(Sigma_k^-1) for Mahalanobis NN search."""
        self._cholesky_factors = []
        for inv_cov in self._inv_covariances:
            try:
                eigvals = np.linalg.eigvalsh(inv_cov)
                if np.any(eigvals <= 0):
                    inv_cov = inv_cov + np.eye(self.n_features) * abs(eigvals.min()) * 1.01
                L = np.linalg.cholesky(inv_cov)
            except np.linalg.LinAlgError:
                L = np.eye(self.n_features)
                logger.warning("Cholesky failed, using identity for NN search")
            self._cholesky_factors.append(L)

    def set_human_features(self, features: np.ndarray):
        """Store human feature vectors for nearest-neighbor retrieval."""
        self._human_features = features
        self._human_features_transformed = {}
        for k in range(self.n_components):
            L = self._cholesky_factors[k]
            self._human_features_transformed[k] = features @ L

    def mahalanobis_distance(self, x: np.ndarray, component_k: int) -> float:
        """Compute Mahalanobis distance of x to component k's mean."""
        diff = x - self.gmm.means_[component_k]
        return float(np.sqrt(diff @ self._inv_covariances[component_k] @ diff))

    def mahalanobis_per_feature(self, x: np.ndarray, component_k: int) -> np.ndarray:
        """Per-feature z-scores relative to component k (for rejection diagnosis)."""
        diff = x - self.gmm.means_[component_k]
        cov = self._get_covariance_matrices()[component_k]
        feature_stds = np.sqrt(np.diag(cov))
        feature_stds[feature_stds < 1e-8] = 1.0
        return diff / feature_stds

    def acceptance_threshold(self, alpha: float = 0.95) -> float:
        """Chi-squared threshold for Mahalanobis acceptance gate (base, non-adaptive)."""
        return float(np.sqrt(chi2.ppf(alpha, df=self.n_features)))

    def component_widen_factor(self, component_k: int) -> float:
        """Adaptive widening factor for component k based on its exemplar count.

        Returns sqrt(median_N / max(N_k, 1)) clipped to [1.0, ADAPTIVE_WIDEN_MAX].
        Sparse components (N_k << median) get up to 3x widening; dense components
        stay at 1.0. Falls back to 1.0 if per-component counts aren't known.
        """
        counts = self._component_sample_counts
        if not counts:
            return 1.0
        values = [max(1, int(v)) for v in counts.values()]
        if not values:
            return 1.0
        median_n = float(np.median(values))
        n_k = int(counts.get(component_k, 1))
        widen = np.sqrt(median_n / max(n_k, 1))
        return float(min(ADAPTIVE_WIDEN_MAX, max(1.0, widen)))

    def adaptive_acceptance_threshold(
        self, component_k: int, alpha: float = 0.95
    ) -> float:
        """Per-component adaptive threshold = BASE * widen(k)."""
        base = self.acceptance_threshold(alpha=alpha)
        return base * self.component_widen_factor(component_k)

    def set_component_sample_counts(self, human_features: np.ndarray) -> None:
        """Assign each human feature vector to its most-likely component and
        record per-component exemplar counts for adaptive threshold widening."""
        if self.gmm is None or human_features is None or len(human_features) == 0:
            self._component_sample_counts = {}
            return
        assignments = self.gmm.predict(human_features)
        counts: dict[int, int] = {k: 0 for k in range(self.n_components)}
        for a in assignments:
            counts[int(a)] = counts.get(int(a), 0) + 1
        self._component_sample_counts = counts
        logger.info(
            "Per-component exemplar counts: "
            + ", ".join(f"K{k}={counts[k]}" for k in range(self.n_components))
        )

    def sample(self, n: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample from the GMM.
        Returns (component_indices, feature_vectors).

        Uses numpy's global RNG (not sklearn's seeded state) so that
        successive calls produce different samples.
        """
        components = np.random.choice(
            self.n_components, size=n, p=self.gmm.weights_
        )
        samples = np.zeros((n, self.n_features))
        for i, k in enumerate(components):
            mean = self.gmm.means_[k]
            cov = self._get_covariance_matrices()[k]
            samples[i] = np.random.multivariate_normal(mean, cov)
        return components, samples

    def sample_with_weights(
        self,
        adjusted_weights: np.ndarray,
        n: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample using adjusted mixture weights (for deficit-proportional reweighting)."""
        components = np.random.choice(
            self.n_components, size=n, p=adjusted_weights
        )
        samples = np.zeros((n, self.n_features))
        for i, k in enumerate(components):
            mean = self.gmm.means_[k]
            cov = self._get_covariance_matrices()[k]
            samples[i] = np.random.multivariate_normal(mean, cov)
        return components, samples

    def get_nearest_exemplars(
        self,
        x_target: np.ndarray,
        component_k: int,
        top_k: int = 3,
    ) -> list[int]:
        """
        Find top_k nearest human exemplar indices using Mahalanobis distance.
        Uses Cholesky-transformed brute-force (Euclidean in transformed space).
        """
        if self._human_features is None:
            return []

        L = self._cholesky_factors[component_k]
        x_transformed = x_target @ L

        transformed_humans = self._human_features_transformed.get(component_k)
        if transformed_humans is None:
            transformed_humans = self._human_features @ L
            self._human_features_transformed[component_k] = transformed_humans

        dists = cdist(x_transformed.reshape(1, -1), transformed_humans, metric="euclidean").flatten()
        indices = np.argsort(dists)[:top_k]
        return indices.tolist()

    def compute_mmd_threshold(
        self,
        human_features: np.ndarray,
        n_bootstrap: int = 200,
        alpha: float = 0.05,
    ) -> float:
        """Compute bootstrap MMD threshold for convergence checking."""
        n = len(human_features)
        mmds = []
        for _ in range(n_bootstrap):
            idx = np.random.choice(n, size=n, replace=True)
            split = n // 2
            X = human_features[idx[:split]]
            Y = human_features[idx[split:]]
            mmd = _compute_mmd(X, Y)
            mmds.append(mmd)
        self._mmd_threshold = float(np.percentile(mmds, 100 * (1 - alpha)))
        logger.info(f"MMD threshold (α={alpha}): {self._mmd_threshold:.6f}")
        return self._mmd_threshold

    @property
    def mmd_threshold(self) -> float:
        if self._mmd_threshold is None:
            raise ValueError("MMD threshold not computed. Call compute_mmd_threshold first.")
        return self._mmd_threshold

    def set_component_block_fractions(
        self,
        human_features: np.ndarray,
        human_blocks: list[str],
    ):
        """Compute soft mapping from components to blocks. Also populates the
        per-component sample count as a side effect (used by Phase E adaptive gate)."""
        assignments = self.gmm.predict(human_features)
        per_k_count: dict[int, int] = {k: 0 for k in range(self.n_components)}
        for k in range(self.n_components):
            mask = assignments == k
            blocks_in_k = [b for b, m in zip(human_blocks, mask) if m]
            total = len(blocks_in_k)
            per_k_count[k] = total
            if total == 0:
                self._component_block_fractions[k] = {}
                continue
            counts: dict[str, int] = {}
            for b in blocks_in_k:
                counts[b] = counts.get(b, 0) + 1
            self._component_block_fractions[k] = {
                b: c / total for b, c in counts.items()
            }
        self._component_sample_counts = per_k_count

    @property
    def component_block_fractions(self) -> dict[int, dict[str, float]]:
        return self._component_block_fractions

    def save(self, path: str):
        data = {
            "gmm": self.gmm,
            "n_components": self.n_components,
            "n_features": self.n_features,
            "covariance_type": self.covariance_type,
            "inv_covariances": self._inv_covariances,
            "cholesky_factors": self._cholesky_factors,
            "component_block_fractions": self._component_block_fractions,
            "component_sample_counts": self._component_sample_counts,
            "mmd_threshold": self._mmd_threshold,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"GMM model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "GMMModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        model = cls()
        model.gmm = data["gmm"]
        model.n_components = data["n_components"]
        model.n_features = data["n_features"]
        model.covariance_type = data["covariance_type"]
        model._inv_covariances = data["inv_covariances"]
        model._cholesky_factors = data["cholesky_factors"]
        model._component_block_fractions = data.get("component_block_fractions", {})
        model._component_sample_counts = data.get("component_sample_counts", {})
        model._mmd_threshold = data.get("mmd_threshold")
        logger.info(f"GMM model loaded from {path} (K={model.n_components})")
        return model


def _compute_mmd(X: np.ndarray, Y: np.ndarray, gamma: float | None = None) -> float:
    """Compute MMD^2 between two sets of samples using RBF kernel."""
    if gamma is None:
        combined = np.vstack([X, Y])
        dists = cdist(combined, combined, metric="sqeuclidean")
        gamma = 1.0 / np.median(dists[dists > 0])

    def rbf(A, B):
        return np.exp(-gamma * cdist(A, B, metric="sqeuclidean"))

    Kxx = rbf(X, X)
    Kyy = rbf(Y, Y)
    Kxy = rbf(X, Y)

    n = len(X)
    m = len(Y)

    mmd2 = (Kxx.sum() / (n * n)) - (2 * Kxy.sum() / (n * m)) + (Kyy.sum() / (m * m))
    return float(max(mmd2, 0.0))


def compute_mmd(X: np.ndarray, Y: np.ndarray) -> float:
    """Public MMD computation."""
    return _compute_mmd(X, Y)
