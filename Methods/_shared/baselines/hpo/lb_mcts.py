"""LB-MCTS phase-one tree-search skeleton.

This module deliberately implements only the shared MCTS state and the framework's
``ask``/``tell`` contract.  Proposals are sampled from the repository-wide
``ConfigurationSpace``.  Algorithm-local BO, the LLM proposer, selective tuning
memory, and dynamic proposer selection are added in later phases without changing
the public optimizer contract defined here.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Optional

import numpy as np
from ConfigSpace import Configuration

from baselines.core.types import TrialInfo, TrialValue
from baselines.core.utils import derive_dataset_seed
from baselines.hpo.base import HPO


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

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / self.visits if self.visits else 0.0


@dataclasses.dataclass
class LBMCTS(HPO):
    """Minimal LB-MCTS optimizer using a tree and random legal expansions.

    The shared trainer minimizes ``TrialValue.cost``.  Rewards therefore measure
    relative *loss reduction*, the minimization equivalent of the improvement
    reward in the paper.
    """

    c_puct: float = math.sqrt(2.0)
    warmup_per_algorithm: int = 3
    candidate_batch_size: int = 128
    max_sampling_rounds: int = 16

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

    def _sample_for_algorithm(self, algorithm: str) -> Configuration:
        batch_size = max(self.candidate_batch_size, len(self._algorithms) * 2)
        for _ in range(self.max_sampling_rounds):
            sampled = self.cs.sample_configuration(size=batch_size)
            candidates = sampled if isinstance(sampled, list) else [sampled]
            for candidate in candidates:
                key = _configuration_key(candidate)
                if (str(candidate["__choice__"]) == algorithm
                        and key not in self._seen and key not in self._pending):
                    return candidate
        raise RuntimeError(
            f"Unable to sample a new legal configuration for {algorithm!r}; "
            "increase candidate_batch_size or max_sampling_rounds"
        )

    def ask(self) -> TrialInfo:
        algorithm = self._select_algorithm()
        parent = self._select_parent(algorithm)
        config = self._sample_for_algorithm(algorithm.name)
        action = "WARMUP" if parent is None else "RANDOM_EXPANSION"
        node = HPNode(
            node_id=self._next_node_id,
            algorithm=algorithm.name,
            config=config,
            parent_id=parent.node_id if parent else None,
            action=action,
        )
        self._next_node_id += 1
        self._hp_nodes[node.node_id] = node
        algorithm.hp_node_ids.append(node.node_id)
        self._pending[_configuration_key(config)] = node.node_id
        return TrialInfo(config=config, seed=self.exp_config.random_state)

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
        self._root_visits += 1
        self._seen.add(key)

    def stats(self) -> dict:
        """Return JSON-safe diagnostics for tests and later audit output."""
        return {
            "phase": "mcts_random_proposer",
            "root_visits": self._root_visits,
            "hp_nodes": len(self._hp_nodes),
            "pending": len(self._pending),
            "algorithms": {
                name: {
                    "visits": node.visits,
                    "best_cost": node.best_cost if math.isfinite(node.best_cost) else None,
                    "mean_reward": node.mean_reward,
                }
                for name, node in sorted(self._algorithms.items())
            },
        }
