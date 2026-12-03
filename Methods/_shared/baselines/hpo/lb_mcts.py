"""LB-MCTS phase-one tree-search skeleton.

This module owns the shared MCTS state and the framework's ``ask``/``tell``
contract.  Each algorithm node has an isolated Gaussian-process surrogate.  BO
proposals combine global random candidates and one-exchange neighborhoods from
evaluated HP nodes.  LLM proposal, selective tuning memory, and dynamic proposer
selection are added in later phases without changing the public contract.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Optional

import numpy as np
from ConfigSpace import Configuration
from ConfigSpace.util import get_one_exchange_neighbourhood

from baselines.core.types import TrialInfo, TrialValue
from baselines.core.utils import derive_dataset_seed
from baselines.hpo.base import HPO
from baselines.hpo.lb_mcts_bo import (
    AlgorithmSurrogate,
    BOCandidate,
    BO_LOCAL_SEARCH,
    BO_RANDOM_SEARCH,
    choose_by_expected_improvement,
)


def _configuration_key(config: Configuration) -> str:
    """Return a stable key for duplicate and pending-trial detection."""
    return json.dumps(dict(config), sort_keys=True, default=str)


@dataclasses.dataclass
class HPNode:
    """One evaluated (or pending) hyperparameter configuration in the tree."""

    node_id: int
    algorithm: str
    config: Configuration
    parent_id: Optional[int]
    action: str
    visits: int = 0
    reward_sum: float = 0.0
    cost: float = math.inf
    subtree_best_cost: float = math.inf
    status: str = "PENDING"
    predicted_mean: Optional[float] = None
    predicted_std: Optional[float] = None
    acquisition_value: Optional[float] = None

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / self.visits if self.visits else 0.0


@dataclasses.dataclass
class AlgorithmNode:
    """The root child corresponding to one model family."""

    name: str
    prior: float
    visits: int = 0
    reward_sum: float = 0.0
    best_cost: float = math.inf
    hp_node_ids: list[int] = dataclasses.field(default_factory=list)
    observed_configs: list[Configuration] = dataclasses.field(default_factory=list)
    observed_costs: list[float] = dataclasses.field(default_factory=list)
    surrogate: Optional[AlgorithmSurrogate] = None
    gp_fit_count: int = 0

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / self.visits if self.visits else 0.0


@dataclasses.dataclass
class LBMCTS(HPO):
    """LB-MCTS optimizer with a tree and algorithm-local BO proposers.

    The shared trainer minimizes ``TrialValue.cost``.  Rewards therefore measure
    relative *loss reduction*, the minimization equivalent of the improvement
    reward in the paper.
    """

    c_puct: float = math.sqrt(2.0)
    warmup_per_algorithm: int = 3
    candidate_batch_size: int = 128
    max_sampling_rounds: int = 16
    bo_min_observations: int = 3
    bo_random_candidates: int = 256
    bo_local_candidates_per_node: int = 8
    bo_local_max_candidates: int = 256
    bo_local_stdev: float = 0.2
    bo_xi: float = 0.0
    gp_alpha: float = 1e-3
    gp_kernel_nu: float = 2.5
    gp_n_restarts_optimizer: int = 0

    _rng: np.random.Generator = dataclasses.field(init=False, repr=False)
    _algorithms: dict[str, AlgorithmNode] = dataclasses.field(init=False, repr=False)
    _hp_nodes: dict[int, HPNode] = dataclasses.field(default_factory=dict, init=False, repr=False)
    _pending: dict[str, int] = dataclasses.field(default_factory=dict, init=False, repr=False)
    _seen: set[str] = dataclasses.field(default_factory=set, init=False, repr=False)
    _root_visits: int = dataclasses.field(default=0, init=False)
    _next_node_id: int = dataclasses.field(default=0, init=False)

    def __post_init__(self) -> None:
        if "__choice__" not in self.cs:
            raise ValueError("LB-MCTS requires the shared '__choice__' CASH space")
        choices = [str(item) for item in self.cs["__choice__"].choices]
        if not choices:
            raise ValueError("LB-MCTS requires at least one algorithm")
        if self.c_puct < 0:
            raise ValueError("c_puct must be non-negative")
        if self.warmup_per_algorithm < 1:
            raise ValueError("warmup_per_algorithm must be at least one")
        if self.candidate_batch_size < 1 or self.max_sampling_rounds < 1:
            raise ValueError("sampling limits must be positive")
        if self.bo_min_observations < 1:
            raise ValueError("bo_min_observations must be at least one")
        if self.bo_random_candidates < 1:
            raise ValueError("bo_random_candidates must be positive")
        if self.bo_local_candidates_per_node < 0 or self.bo_local_max_candidates < 0:
            raise ValueError("local candidate limits must be non-negative")
        if self.bo_local_stdev <= 0:
            raise ValueError("bo_local_stdev must be positive")
        if self.gp_alpha <= 0 or self.gp_n_restarts_optimizer < 0:
            raise ValueError("invalid Gaussian-process settings")

        seed = derive_dataset_seed(self.exp_config.random_state,
                                   self.exp_config.dataset or "dataset")
        self._rng = np.random.default_rng(seed)
        prior = 1.0 / len(choices)
        self._algorithms = {
            name: AlgorithmNode(name=name, prior=prior) for name in choices
        }

    @property
    def algorithm_nodes(self) -> dict[str, AlgorithmNode]:
        """Read-only-by-convention tree view used by diagnostics and tests."""
        return self._algorithms

    @property
    def hp_nodes(self) -> dict[int, HPNode]:
        return self._hp_nodes

    def _finite_algorithm_costs(self) -> list[float]:
        return [node.best_cost for node in self._algorithms.values()
                if math.isfinite(node.best_cost)]

    def _quality(self, node: AlgorithmNode) -> float:
        """Normalize best observed loss to [0, 1], with larger being better."""
        if not math.isfinite(node.best_cost):
            return 0.0
        costs = self._finite_algorithm_costs()
        if len(costs) < 2 or max(costs) <= min(costs):
            return 0.5
        return (max(costs) - node.best_cost) / (max(costs) - min(costs))

    def _algorithm_score(self, node: AlgorithmNode) -> float:
        # Visit every algorithm once before exploiting observed performance.
        if node.visits == 0:
            return math.inf
        exploitation = self._quality(node) * (1.0 + node.mean_reward)
        exploration = (
            self.c_puct * node.prior
            * math.sqrt(max(1, self._root_visits)) / (1 + node.visits)
        )
        return exploitation + exploration

    def _select_algorithm(self) -> AlgorithmNode:
        scores = {name: self._algorithm_score(node)
                  for name, node in self._algorithms.items()}
        best = max(scores.values())
        tied = sorted(name for name, score in scores.items() if score == best)
        return self._algorithms[str(self._rng.choice(tied))]

    def _select_parent(self, algorithm: AlgorithmNode) -> Optional[HPNode]:
        evaluated = [self._hp_nodes[node_id] for node_id in algorithm.hp_node_ids
                     if self._hp_nodes[node_id].status != "PENDING"]
        if len(evaluated) < self.warmup_per_algorithm:
            return None

        log_visits = math.log1p(max(1, algorithm.visits))
        subtree_costs = [node.subtree_best_cost for node in evaluated
                         if math.isfinite(node.subtree_best_cost)]
        low = min(subtree_costs)
        high = max(subtree_costs)

        def score(node: HPNode) -> float:
            if not math.isfinite(node.subtree_best_cost):
                quality = 0.0
            elif high <= low:
                quality = 0.5
            else:
                quality = (high - node.subtree_best_cost) / (high - low)
            exploration = self.c_puct * math.sqrt(log_visits / (1 + node.visits))
            return quality + node.mean_reward + exploration

        values = [score(node) for node in evaluated]
        best = max(values)
        tied = [node for node, value in zip(evaluated, values) if value == best]
        return tied[int(self._rng.integers(len(tied)))]

    def _sample_candidates_for_algorithm(
        self, algorithm: str, count: int,
    ) -> list[Configuration]:
        selected: list[Configuration] = []
        selected_keys: set[str] = set()
        batch_size = max(self.candidate_batch_size, len(self._algorithms) * 2)
        for _ in range(self.max_sampling_rounds):
            sampled = self.cs.sample_configuration(size=batch_size)
            candidates = sampled if isinstance(sampled, list) else [sampled]
            for candidate in candidates:
                key = _configuration_key(candidate)
                if (str(candidate["__choice__"]) == algorithm
                        and key not in self._seen and key not in self._pending
                        and key not in selected_keys):
                    selected.append(candidate)
                    selected_keys.add(key)
                    if len(selected) >= count:
                        return selected
        if selected:
            return selected
        raise RuntimeError(
            f"Unable to sample a new legal configuration for {algorithm!r}; "
            "increase candidate_batch_size or max_sampling_rounds"
        )

    def _sample_for_algorithm(self, algorithm: str) -> Configuration:
        return self._sample_candidates_for_algorithm(algorithm, 1)[0]

    def _fit_surrogate(self, algorithm: AlgorithmNode) -> AlgorithmSurrogate:
        if len(algorithm.observed_configs) != len(algorithm.observed_costs):
            raise RuntimeError("algorithm-local BO history is inconsistent")
        if any(str(config["__choice__"]) != algorithm.name
               for config in algorithm.observed_configs):
            raise RuntimeError("cross-algorithm observations reached a local GP")
        if algorithm.surrogate is None:
            seed = int(self._rng.integers(0, np.iinfo(np.int32).max))
            algorithm.surrogate = AlgorithmSurrogate(
                self.cs,
                algorithm.name,
                seed,
                alpha=self.gp_alpha,
                kernel_nu=self.gp_kernel_nu,
                n_restarts_optimizer=self.gp_n_restarts_optimizer,
            )
        algorithm.surrogate.fit(
            algorithm.observed_configs, algorithm.observed_costs,
        )
        algorithm.gp_fit_count += 1
        return algorithm.surrogate

    def _random_candidate_pool(self, algorithm: AlgorithmNode) -> list[BOCandidate]:
        configs = self._sample_candidates_for_algorithm(
            algorithm.name, self.bo_random_candidates,
        )
        return [BOCandidate(config=config, source=BO_RANDOM_SEARCH, parent_id=None)
                for config in configs]

    def _local_candidate_pool(self, algorithm: AlgorithmNode) -> list[BOCandidate]:
        if (self.bo_local_candidates_per_node == 0
                or self.bo_local_max_candidates == 0):
            return []
        result: list[BOCandidate] = []
        keys: set[str] = set()
        for node_id in algorithm.hp_node_ids:
            parent = self._hp_nodes[node_id]
            if parent.status != "SUCCESS":
                continue
            seed = int(self._rng.integers(0, np.iinfo(np.int32).max))
            try:
                neighborhood = get_one_exchange_neighbourhood(
                    parent.config,
                    seed=seed,
                    num_neighbors=self.bo_local_candidates_per_node,
                    stdev=self.bo_local_stdev,
                )
                accepted = 0
                for config in neighborhood:
                    key = _configuration_key(config)
                    if (str(config["__choice__"]) != algorithm.name
                            or key in self._seen or key in self._pending
                            or key in keys):
                        continue
                    result.append(BOCandidate(
                        config=config,
                        source=BO_LOCAL_SEARCH,
                        parent_id=parent.node_id,
                    ))
                    keys.add(key)
                    accepted += 1
                    if (accepted >= self.bo_local_candidates_per_node
                            or len(result) >= self.bo_local_max_candidates):
                        break
            except (ValueError, TypeError, KeyError):
                # A legal random pool remains available if a ConfigSpace edge
                # case cannot construct a neighborhood for this parent.
                continue
            if len(result) >= self.bo_local_max_candidates:
                break
        return result

    def _bo_candidate(self, algorithm: AlgorithmNode) -> BOCandidate:
        surrogate = self._fit_surrogate(algorithm)
        random_pool = self._random_candidate_pool(algorithm)
        local_pool = self._local_candidate_pool(algorithm)
        pool: list[BOCandidate] = []
        seen: set[str] = set()
        # Prefer local provenance when the same legal configuration appears in
        # both pools; it preserves a meaningful optimization trajectory.
        for candidate in local_pool + random_pool:
            key = _configuration_key(candidate.config)
            if key not in seen:
                pool.append(candidate)
                seen.add(key)
        return choose_by_expected_improvement(
            surrogate, pool, algorithm.best_cost, xi=self.bo_xi,
        )

    def ask(self) -> TrialInfo:
        algorithm = self._select_algorithm()
        required = max(self.warmup_per_algorithm, self.bo_min_observations)
        if len(algorithm.observed_costs) < required:
            candidate = BOCandidate(
                config=self._sample_for_algorithm(algorithm.name),
                source="WARMUP",
                parent_id=None,
            )
        else:
            candidate = self._bo_candidate(algorithm)
        node = HPNode(
            node_id=self._next_node_id,
            algorithm=algorithm.name,
            config=candidate.config,
            parent_id=candidate.parent_id,
            action=candidate.source,
            predicted_mean=candidate.predicted_mean,
            predicted_std=candidate.predicted_std,
            acquisition_value=candidate.acquisition_value,
        )
        self._next_node_id += 1
        self._hp_nodes[node.node_id] = node
        algorithm.hp_node_ids.append(node.node_id)
        self._pending[_configuration_key(candidate.config)] = node.node_id
        return TrialInfo(config=candidate.config, seed=self.exp_config.random_state)

    def _ancestors(self, node: HPNode):
        current: Optional[HPNode] = node
        visited: set[int] = set()
        while current is not None:
            if current.node_id in visited:
                raise RuntimeError("LB-MCTS tree contains a parent cycle")
            visited.add(current.node_id)
            yield current
            current = (self._hp_nodes.get(current.parent_id)
                       if current.parent_id is not None else None)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        del save  # History persistence belongs to the shared runner.
        key = _configuration_key(info.config)
        node_id = self._pending.pop(key, None)
        if node_id is None:
            raise ValueError("tell() received a configuration that is not pending")

        node = self._hp_nodes[node_id]
        algorithm = self._algorithms[node.algorithm]
        previous_best = algorithm.best_cost
        success = value.status == "SUCCESS" and math.isfinite(value.cost)
        cost = float(value.cost) if success else math.inf
        if success and math.isfinite(previous_best):
            reward = max(0.0, (previous_best - cost) / max(abs(previous_best), 1e-12))
        else:
            reward = 0.0

        node.cost = cost
        node.status = "SUCCESS" if success else value.status
        for ancestor in self._ancestors(node):
            ancestor.visits += 1
            ancestor.reward_sum += reward
            ancestor.subtree_best_cost = min(ancestor.subtree_best_cost, cost)

        algorithm.visits += 1
        algorithm.reward_sum += reward
        algorithm.best_cost = min(algorithm.best_cost, cost)
        if success:
            if str(info.config["__choice__"]) != algorithm.name:
                raise RuntimeError("trial result was routed to the wrong algorithm")
            algorithm.observed_configs.append(info.config)
            algorithm.observed_costs.append(cost)
        self._root_visits += 1
        self._seen.add(key)

    def stats(self) -> dict:
        """Return JSON-safe diagnostics for tests and later audit output."""
        return {
            "phase": "mcts_bo_proposer",
            "root_visits": self._root_visits,
            "hp_nodes": len(self._hp_nodes),
            "pending": len(self._pending),
            "actions": {
                action: sum(node.action == action for node in self._hp_nodes.values())
                for action in ("WARMUP", BO_RANDOM_SEARCH, BO_LOCAL_SEARCH)
            },
            "algorithms": {
                name: {
                    "visits": node.visits,
                    "observations": len(node.observed_costs),
                    "gp_fit_count": node.gp_fit_count,
                    "best_cost": node.best_cost if math.isfinite(node.best_cost) else None,
                    "mean_reward": node.mean_reward,
                }
                for name, node in sorted(self._algorithms.items())
            },
        }
