from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from ConfigSpace.conditions import EqualsCondition

from baselines.core.history import TrialHistory
from baselines.core.types import ExperimentConfig, RunValue, StopWatch, TrialValue
from baselines.evaluation import runner
from baselines.hpo.lb_mcts import LBMCTS
from baselines.hpo.lb_mcts_bo import (
    AlgorithmEncoder,
    BOCandidate,
    BO_LOCAL_SEARCH,
    BO_RANDOM_SEARCH,
    expected_improvement,
)


def _space() -> ConfigurationSpace:
    cs = ConfigurationSpace(seed=19)
    choice = CategoricalHyperparameter("__choice__", ["a", "b"])
    a_depth = UniformIntegerHyperparameter("a__depth", 1, 20)
    a_rate = UniformFloatHyperparameter("a__rate", 1e-3, 1.0, log=True)
    b_depth = UniformIntegerHyperparameter("b__depth", 1, 20)
    cs.add_hyperparameters([choice, a_depth, a_rate, b_depth])
    cs.add_conditions([
        EqualsCondition(a_depth, choice, "a"),
        EqualsCondition(a_rate, choice, "a"),
        EqualsCondition(b_depth, choice, "b"),
    ])
    return cs


def _optimizer(**overrides) -> LBMCTS:
    cs = _space()
    options = {
        "warmup_per_algorithm": 1,
        "bo_min_observations": 1,
        "bo_random_candidates": 6,
        "bo_local_candidates_per_node": 3,
        "bo_local_max_candidates": 8,
        "candidate_batch_size": 12,
        "max_sampling_rounds": 8,
        "gp_n_restarts_optimizer": 0,
    }
    options.update(overrides)
    exp = ExperimentConfig(dataset="bo-unit", hpo_method="LBMCTS",
                           random_state=23, method_options=options)
    history = TrialHistory(cs, 23, StopWatch(), exp)
    return LBMCTS(history=history, cs=cs, exp_config=exp, **options)


def _observe(optimizer: LBMCTS, cost: float = 0.5):
    trial = optimizer.ask()
    optimizer.tell(trial, TrialValue(cost=cost))
    return trial


def test_expected_improvement_is_for_minimization_and_handles_zero_std():
    values = expected_improvement(
        np.asarray([0.2, 0.6, 0.3]),
        np.asarray([0.0, 0.0, 0.1]),
        best_cost=0.4,
    )
    assert math.isclose(values[0], 0.2)
    assert values[1] == 0.0
    assert values[2] > 0.0
    assert np.isfinite(values).all()


def test_algorithm_encoder_rejects_cross_algorithm_configuration():
    optimizer = _optimizer()
    configs = optimizer._sample_candidates_for_algorithm("b", 1)
    encoder = AlgorithmEncoder(optimizer.cs, "a")
    try:
        encoder.transform(configs)
    except ValueError as exc:
        assert "encoder received" in str(exc)
    else:
        raise AssertionError("cross-algorithm encoding must fail")


def test_successful_observations_are_isolated_and_failures_are_excluded():
    optimizer = _optimizer()
    first = _observe(optimizer, 0.5)
    second = _observe(optimizer, 0.4)
    failed = optimizer.ask()
    failed_algorithm = str(failed.config["__choice__"])
    before = len(optimizer.algorithm_nodes[failed_algorithm].observed_costs)
    optimizer.tell(failed, TrialValue(cost=math.inf, status="CRASHED"))

    assert str(first.config["__choice__"]) != str(second.config["__choice__"])
    assert len(optimizer.algorithm_nodes[failed_algorithm].observed_costs) == before
    for name, node in optimizer.algorithm_nodes.items():
        assert all(str(config["__choice__"]) == name
                   for config in node.observed_configs)
        assert len(node.observed_configs) == len(node.observed_costs)


def test_random_and_local_pools_keep_algorithm_and_parent_provenance():
    optimizer = _optimizer()
    first = _observe(optimizer, 0.5)
    name = str(first.config["__choice__"])
    algorithm = optimizer.algorithm_nodes[name]

    random_pool = optimizer._random_candidate_pool(algorithm)
    assert random_pool
    assert all(candidate.source == BO_RANDOM_SEARCH for candidate in random_pool)
    assert all(candidate.parent_id is None for candidate in random_pool)
    assert all(str(candidate.config["__choice__"]) == name
               for candidate in random_pool)

    local_pool = optimizer._local_candidate_pool(algorithm)
    assert local_pool
    assert all(candidate.source == BO_LOCAL_SEARCH for candidate in local_pool)
    assert all(candidate.parent_id == 0 for candidate in local_pool)
    assert all(str(candidate.config["__choice__"]) == name
               for candidate in local_pool)


def test_ask_records_bo_source_and_prediction_metadata():
    optimizer = _optimizer()
    first = _observe(optimizer, 0.5)
    algorithm = optimizer.algorithm_nodes[str(first.config["__choice__"])]
    config = optimizer._sample_candidates_for_algorithm(algorithm.name, 1)[0]
    candidate = BOCandidate(
        config=config,
        source=BO_LOCAL_SEARCH,
        parent_id=0,
        predicted_mean=0.3,
        predicted_std=0.1,
        acquisition_value=0.2,
    )
    with patch.object(optimizer, "_select_algorithm", return_value=algorithm), \
         patch.object(optimizer, "_bo_candidate", return_value=candidate):
        trial = optimizer.ask()
    node = optimizer.hp_nodes[1]
    assert trial.config is config
    assert node.action == BO_LOCAL_SEARCH
    assert node.parent_id == 0
    assert node.predicted_mean == 0.3
    assert node.predicted_std == 0.1
    assert node.acquisition_value == 0.2


def test_runner_writes_bo_tree_audit_end_to_end():
    cs = _space()
    calls = []

    def train(job):
        calls.append(job)
        # Smooth deterministic cost creates a usable local GP signal.
        cost = 0.2 + 0.01 * len(calls)
        return RunValue(default=cost, accuracy=1.0 - cost)

    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "data.csv"
        pd.DataFrame({
            "x": np.arange(100),
            "target": np.tile([0, 1], 50),
        }).to_csv(csv, index=False)
        exp = ExperimentConfig(
            dataset="bo-e2e",
            csv_path=str(csv),
            csv_target_col="target",
            hpo_method="LBMCTS",
            metric="accuracy",
            max_iterations=6,
            method_options={
                "warmup_per_algorithm": 1,
                "bo_min_observations": 1,
                "bo_random_candidates": 4,
                "bo_local_candidates_per_node": 2,
                "bo_local_max_candidates": 4,
                "candidate_batch_size": 8,
                "gp_n_restarts_optimizer": 0,
            },
        )
        with patch.object(runner, "build_search_space", return_value=cs), \
             patch.object(runner, "train_model", side_effect=train):
            output = runner.run_experiment(exp, output_dir=tmp)
        audit = json.loads(Path(
            output.removesuffix(".csv.gz") + ".tree.json"
        ).read_text(encoding="utf-8"))

    assert audit["phase"] == "mcts_bo_proposer"
    assert audit["root_visits"] == 6
    assert audit["pending"] == 0
    assert sum(audit["actions"].values()) == 6
    assert sum(item["gp_fit_count"] for item in audit["algorithms"].values()) > 0
    assert len(calls) == 7  # Six validation trials and one final refit.
