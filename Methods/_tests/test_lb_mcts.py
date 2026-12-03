from __future__ import annotations

import math

from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    UniformIntegerHyperparameter,
)
from ConfigSpace.conditions import EqualsCondition

from baselines.core.history import TrialHistory
from baselines.core.types import ExperimentConfig, StopWatch, TrialValue
from baselines.hpo import load_hpo_method
from baselines.hpo.lb_mcts import LBMCTS


def _space() -> ConfigurationSpace:
    cs = ConfigurationSpace(seed=7)
    choice = CategoricalHyperparameter("__choice__", ["a", "b"])
    a_depth = UniformIntegerHyperparameter("a__depth", 1, 20)
    b_depth = UniformIntegerHyperparameter("b__depth", 1, 20)
    cs.add_hyperparameters([choice, a_depth, b_depth])
    cs.add_conditions([
        EqualsCondition(a_depth, choice, "a"),
        EqualsCondition(b_depth, choice, "b"),
    ])
    return cs


def _optimizer(**options) -> LBMCTS:
    cs = _space()
    exp = ExperimentConfig(dataset="unit", hpo_method="LBMCTS", random_state=11,
                           method_options=options)
    history = TrialHistory(cs=cs, seed=11, stop_watch=StopWatch(), exp_config=exp)
    optimizer = load_hpo_method("lb-mcts", history, cs, exp)
    assert isinstance(optimizer, LBMCTS)
    return optimizer


def test_factory_uses_shared_space_and_visits_each_algorithm_before_revisit():
    optimizer = _optimizer(candidate_batch_size=8)
    first = optimizer.ask()
    optimizer.tell(first, TrialValue(cost=0.4))
    second = optimizer.ask()
    optimizer.tell(second, TrialValue(cost=0.3))

    assert first.config.config_space is optimizer.cs
    assert second.config.config_space is optimizer.cs
    assert first.config["__choice__"] != second.config["__choice__"]
    assert optimizer.stats()["root_visits"] == 2
    assert sum(node.visits for node in optimizer.algorithm_nodes.values()) == 2


def test_relative_loss_improvement_backpropagates_through_trajectory():
    optimizer = _optimizer(
        warmup_per_algorithm=1,
        bo_min_observations=1,
        bo_random_candidates=4,
        bo_local_candidates_per_node=2,
        bo_local_max_candidates=4,
        candidate_batch_size=8,
    )
    first = optimizer.ask()
    optimizer.tell(first, TrialValue(cost=0.5))

    # Complete the other algorithm's mandatory first visit.
    other = optimizer.ask()
    optimizer.tell(other, TrialValue(cost=0.8))

    third = optimizer.ask()
    algorithm = str(third.config["__choice__"])
    previous = optimizer.algorithm_nodes[algorithm].best_cost
    optimizer.tell(third, TrialValue(cost=previous / 2.0))

    node = optimizer.hp_nodes[2]
    assert node.action in {"BO_RANDOM_SEARCH", "BO_LOCAL_SEARCH"}
    assert math.isclose(node.reward_sum, 0.5)
    if node.parent_id is not None:
        assert optimizer.hp_nodes[node.parent_id].subtree_best_cost <= previous / 2.0


def test_failed_trial_is_recorded_without_corrupting_best_cost():
    optimizer = _optimizer(candidate_batch_size=8)
    trial = optimizer.ask()
    optimizer.tell(trial, TrialValue(cost=math.inf, status="CRASHED"))
    algorithm = optimizer.algorithm_nodes[str(trial.config["__choice__"])]

    assert algorithm.visits == 1
    assert math.isinf(algorithm.best_cost)
    assert optimizer.stats()["pending"] == 0


def test_tell_rejects_non_pending_configuration():
    optimizer = _optimizer(candidate_batch_size=8)
    trial = optimizer.ask()
    optimizer.tell(trial, TrialValue(cost=0.2))

    try:
        optimizer.tell(trial, TrialValue(cost=0.1))
    except ValueError as exc:
        assert "not pending" in str(exc)
    else:
        raise AssertionError("duplicate tell must fail")
