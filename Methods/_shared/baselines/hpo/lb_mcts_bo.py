"""Algorithm-local Bayesian optimization utilities for LB-MCTS.

The classes in this module never read the global trial history.  A surrogate is
constructed for exactly one algorithm and is trained only with configurations
from that algorithm's subtree.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Iterable, Optional

import numpy as np
from ConfigSpace import Configuration, ConfigurationSpace
from ConfigSpace import (
    CategoricalHyperparameter,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


BO_RANDOM_SEARCH = "BO_RANDOM_SEARCH"
BO_LOCAL_SEARCH = "BO_LOCAL_SEARCH"


@dataclasses.dataclass
class BOCandidate:
    """A legal BO candidate together with its tree provenance."""

    config: Configuration
    source: str
    parent_id: Optional[int]
    predicted_mean: Optional[float] = None
    predicted_std: Optional[float] = None
    acquisition_value: Optional[float] = None


class AlgorithmEncoder:
    """Encode only the active hyperparameters of one algorithm.

    Every hyperparameter uses two columns: a normalized value and an activity
    mask.  The mask distinguishes an inactive conditional parameter from a
    genuine zero value.
    """

    def __init__(self, cs: ConfigurationSpace, algorithm: str):
        self.cs = cs
        self.algorithm = str(algorithm)
        prefix = self.algorithm + "__"
        self.hyperparameters = sorted(
            (hp for hp in cs.values() if hp.name.startswith(prefix)),
            key=lambda hp: hp.name,
        )
        if not self.hyperparameters:
            # Parameter-free algorithms still need a non-empty feature vector.
            self.feature_size = 1
        else:
            self.feature_size = 2 * len(self.hyperparameters)

    def transform(self, configs: Iterable[Configuration]) -> np.ndarray:
        if isinstance(configs, Configuration):
            configs = [configs]
        else:
            configs = list(configs)
        rows = [self._transform_one(config) for config in configs]
        return np.asarray(rows, dtype=float).reshape(len(rows), self.feature_size)

    def _transform_one(self, config: Configuration) -> list[float]:
        if str(config["__choice__"]) != self.algorithm:
            raise ValueError(
                f"{self.algorithm!r} encoder received "
                f"{str(config['__choice__'])!r} configuration"
            )
        if not self.hyperparameters:
            return [0.0]
        values = dict(config)
        try:
            active = set(self.cs.get_active_hyperparameters(config))
        except Exception:  # pragma: no cover - ConfigSpace compatibility guard
            active = set(values)
        row: list[float] = []
        for hp in self.hyperparameters:
            if hp.name not in active or hp.name not in values:
                row.extend([0.0, 0.0])
            else:
                row.extend([self._encode_value(hp, values[hp.name]), 1.0])
        return row

    @staticmethod
    def _encode_value(hp, value) -> float:
        if isinstance(hp, (CategoricalHyperparameter, OrdinalHyperparameter)):
            choices = list(getattr(hp, "choices", getattr(hp, "sequence", [])))
            if len(choices) <= 1:
                return 0.0
            index = next(
                (i for i, choice in enumerate(choices)
                 if choice == value or str(choice) == str(value)),
                0,
            )
            return float(index / (len(choices) - 1))
        if isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
            lower, upper = float(hp.lower), float(hp.upper)
            if upper <= lower:
                return 0.0
            numeric = float(value)
            if getattr(hp, "log", False) and lower > 0 and numeric > 0:
                encoded = ((math.log(numeric) - math.log(lower))
                           / (math.log(upper) - math.log(lower)))
            else:
                encoded = (numeric - lower) / (upper - lower)
            return float(np.clip(encoded, 0.0, 1.0))
        return 0.0


class AlgorithmSurrogate:
    """A Gaussian process owned by one algorithm node."""

    def __init__(
        self,
        cs: ConfigurationSpace,
        algorithm: str,
        seed: int,
        *,
        alpha: float = 1e-3,
        kernel_nu: float = 2.5,
        n_restarts_optimizer: int = 0,
    ):
        self.algorithm = str(algorithm)
        self.encoder = AlgorithmEncoder(cs, self.algorithm)
        self.model = GaussianProcessRegressor(
            kernel=Matern(nu=float(kernel_nu)),
            alpha=float(alpha),
            normalize_y=True,
            n_restarts_optimizer=int(n_restarts_optimizer),
            random_state=int(seed),
        )
        self.is_fitted = False

    def fit(self, configs: Iterable[Configuration], costs: Iterable[float]) -> None:
        configs = list(configs)
        costs = np.asarray(list(costs), dtype=float)
        if not configs or len(configs) != len(costs):
            raise ValueError("surrogate requires equally sized non-empty data")
        if not np.isfinite(costs).all():
            raise ValueError("surrogate costs must be finite")
        train_x = self.encoder.transform(configs)
        if not np.isfinite(train_x).all():
            raise ValueError("surrogate features must be finite")
        self.model.fit(train_x, costs)
        self.is_fitted = True

    def predict(self, configs: Iterable[Configuration]) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("surrogate must be fitted before prediction")
        candidate_x = self.encoder.transform(list(configs))
        mean, std = self.model.predict(candidate_x, return_std=True)
        return np.asarray(mean, dtype=float), np.asarray(std, dtype=float)


def expected_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    best_cost: float,
    *,
    xi: float = 0.0,
) -> np.ndarray:
    """Expected improvement for a minimization objective."""
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    if mean.shape != std.shape:
        raise ValueError("mean and std must have the same shape")
    improvement = float(best_cost) - mean - float(xi)
    safe_std = np.maximum(std, 1e-12)
    z = improvement / safe_std
    values = improvement * norm.cdf(z) + safe_std * norm.pdf(z)
    deterministic = np.maximum(improvement, 0.0)
    values = np.where(std <= 1e-12, deterministic, values)
    values = np.where(np.isfinite(values), values, 0.0)
    return np.maximum(values, 0.0)


def choose_by_expected_improvement(
    surrogate: AlgorithmSurrogate,
    candidates: list[BOCandidate],
    best_cost: float,
    *,
    xi: float = 0.0,
) -> BOCandidate:
    """Annotate candidates and return the one with maximum EI."""
    if not candidates:
        raise ValueError("at least one BO candidate is required")
    mean, std = surrogate.predict([candidate.config for candidate in candidates])
    ei = expected_improvement(mean, std, best_cost, xi=xi)
    for candidate, mu, sigma, value in zip(candidates, mean, std, ei):
        candidate.predicted_mean = float(mu)
        candidate.predicted_std = float(sigma)
        candidate.acquisition_value = float(value)
    return candidates[int(np.argmax(ei))]
