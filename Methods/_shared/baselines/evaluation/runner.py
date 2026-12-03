"""Run validation-only HPO, then evaluate the selected configuration on test once."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from typing import Optional

import numpy as np
import pandas as pd

from baselines.core.data import load_csv_raw_dataset, preprocess_train_test, split_train_test
from baselines.core.history import TrialHistory
from baselines.core.search_space import build_search_space
from baselines.core.trainer import train_model
from baselines.core.types import ExperimentConfig, RunJob, StopWatch, Steps, TrialValue
from baselines.core.utils import derive_dataset_seed, enable_numpy_reproduce, get_logger
from baselines.hpo import load_hpo_method

log = get_logger()


def run_experiment(
    exp_config: ExperimentConfig, output_dir: Optional[str] = None,
    *, llm_cash_options: Optional[dict] = None,
    cash_crs_options: Optional[dict] = None,
) -> str:
    """Return validation history path; write held-out results to *.final.csv.gz."""
    enable_numpy_reproduce(exp_config.random_state)
    watch = StopWatch()
    watch.start(Steps.DATA_PROCESSING)
    split_seed = exp_config.random_state + exp_config.fold_index
    X_dev, X_test_raw, y_dev, y_test_raw, task_type = load_csv_raw_dataset(
        csv_path=exp_config.csv_path, seed=split_seed, test_size=exp_config.test_size,
        target_col=exp_config.csv_target_col, drop_cols=exp_config.csv_drop_cols,
        task_type=exp_config.task_type,
    )
    X_train_raw, X_val_raw, y_train_raw, y_val_raw = split_train_test(
        X_dev, y_dev, test_size=exp_config.validation_size,
        random_state=split_seed, task_type=task_type,
        context="inner validation split",
    )
    log.info("Raw split (test=%.2f, validation=%.2f): train=%d validation=%d test=%d | task=%s",
             exp_config.test_size, exp_config.validation_size,
             len(X_train_raw), len(X_val_raw), len(X_test_raw), task_type)
    X_train, y_train, X_val, y_val = preprocess_train_test(
        X_train_raw, y_train_raw, X_val_raw, y_val_raw, task_type,
    )
    exp_config = replace(exp_config, task_type=task_type)
    watch.stop(Steps.DATA_PROCESSING)
    # Seed the proposal stream per dataset.  A shared ConfigurationSpace seed
    # makes RS (and the warm-up phase of every other sampler) propose the same
    # configurations on all datasets, so the 20 datasets are not independent.
    search_space_seed = derive_dataset_seed(exp_config.random_state, exp_config.dataset)
    log.info("Proposal stream seed: base=%d dataset=%s -> %d",
             exp_config.random_state, exp_config.dataset, search_space_seed)
    cs = build_search_space(
        include=exp_config.search_space_include or None,
        exclude=exp_config.search_space_exclude or None,
        seed=search_space_seed, task_type=task_type,
    )
    history = TrialHistory(cs=cs, seed=search_space_seed,
                           stop_watch=watch, exp_config=exp_config)
    optimizer = load_hpo_method(
        exp_config.hpo_method, history=history, cs=cs, exp_config=exp_config,
        training_data=(X_train, y_train),
        raw_training_data=(X_train_raw, y_train_raw),
        **({"llm_cash_options": llm_cash_options} if llm_cash_options is not None else {}),
        **({"cash_crs_options": cash_crs_options} if cash_crs_options is not None else {}),
    )
    watch.start(Steps.OPTIMIZATION)
    for iteration in range(exp_config.max_iterations):
        try:
            info = optimizer.ask()
        except StopIteration:
            from baselines.hpo.ac import AutoCASH
            is_crs = exp_config.hpo_method.lower() in {"cash-crs", "cash_crs", "cashcrs"}
            if not isinstance(optimizer, AutoCASH) and not is_crs:
                raise
            log.info("%s search stopped: budget or candidate exhaustion", exp_config.hpo_method)
            break
        run_value = train_model(RunJob(
            X_train=X_train, y_train=y_train, X_test=X_val, y_test=y_val,
            metric=exp_config.metric, config=info.config, cs=cs,
            seed=exp_config.random_state, exp_config=exp_config, task_type=task_type,
        ))
        history.add(info.config, run_value)
        optimizer.tell(info, TrialValue(
            cost=run_value.default, time=run_value.elapsed_seconds,
            status=run_value.status, additional_info={"error_msg": run_value.error_msg},
        ))
        if (iteration + 1) % 10 == 0:
            log.info("Iter %d/%d | best loss=%s", iteration + 1,
                     exp_config.max_iterations, min(t.default for t in history.targets))
    watch.stop(Steps.OPTIMIZATION)
    if exp_config.hpo_method.upper() == 'AC':
        log.info('AC diagnostics: %s', json.dumps(optimizer.diagnostics, ensure_ascii=False))
        log.info('AC actual validation attempts: %d', len(history.targets))
    out_path = history.save(exp_config, output_dir=output_dir)
    if exp_config.hpo_method.lower() in {"cash-crs", "cash_crs", "cashcrs"}:
        audit_path = out_path.removesuffix(".csv.gz") + ".recommendation.json"
        with open(audit_path, "w", encoding="utf-8") as stream:
            json.dump({"recommendation": optimizer.recommendation,
                       "diagnostics": optimizer.diagnostics}, stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        log.info("CASH-CRS recommendation audit saved: %s", audit_path)
    if exp_config.hpo_method.lower() in {"lbmcts", "lb-mcts", "lb_mcts"}:
        audit_path = out_path.removesuffix(".csv.gz") + ".tree.json"
        with open(audit_path, "w", encoding="utf-8") as stream:
            json.dump(optimizer.stats(), stream, ensure_ascii=False, indent=2,
                      allow_nan=False)
        log.info("LB-MCTS tree audit saved: %s", audit_path)

    successful = [(cfg, value) for cfg, value in zip(history.configs, history.targets)
                  if value.status == "SUCCESS" and np.isfinite(value.default)]
    n_unique = len({json.dumps(dict(cfg), sort_keys=True, default=str)
                   for cfg in history.configs})
    log.info("Search audit: trials=%d unique_configs=%d successful=%d budget=%d",
             len(history.targets), n_unique, len(successful), exp_config.max_iterations)
    if successful:
        # Accuracy/MSE are discrete on small validation splits and produce many
        # exact ties.  Selecting the first minimum makes the result depend on
        # proposal order, not on model quality.  Break ties with a smooth
        # secondary metric computed on the same validation predictions.
        def _selection_key(item):
            value = item[1]
            if task_type == "classification":
                secondary = float(value.log_loss)
            else:
                secondary = float(value.mae)
            if not np.isfinite(secondary):
                secondary = float("inf")
            return (float(value.default), secondary)

        best_config, best_value = min(successful, key=_selection_key)
        # Refit from raw train+validation rows, never from search-transformed arrays.
        X_full, y_full, X_test, y_test = preprocess_train_test(
            X_dev, y_dev, X_test_raw, y_test_raw, task_type,
        )
        final_value = train_model(RunJob(
            X_train=X_full, y_train=y_full, X_test=X_test, y_test=y_test,
            metric=exp_config.metric, config=best_config, cs=cs,
            seed=exp_config.random_state, exp_config=exp_config, task_type=task_type,
        ))
        unique_configs = {
            json.dumps(dict(cfg), sort_keys=True, default=str)
            for cfg in history.configs
        }
        final_row = {
            **asdict(final_value), "score": final_value.default,
            "dataset": exp_config.dataset, "fold_index": exp_config.fold_index,
            "seed": exp_config.random_state, "metric": exp_config.metric,
            "task_type": task_type, "hpo_method": exp_config.hpo_method,
            "algorithm": best_config.get("__choice__", "unknown"),
            "config": json.dumps(dict(best_config), sort_keys=True, default=str),
            "validation_score": best_value.default, "validation": False,
            "split": "test",
            # Audit fields: how much of the budget was actually consumed and
            # whether the sampler proposed distinct configurations.
            "n_evals": len(history.targets),
            "n_unique_configs": len(unique_configs),
            "n_successful": len(successful),
            "search_space_seed": search_space_seed,
        }
        final_path = out_path.removesuffix(".csv.gz") + ".final.csv.gz"
        pd.DataFrame([final_row]).to_csv(final_path, index=False, compression="gzip")
        log.info("Final test result saved: %s", final_path)
    else:
        log.warning("No successful finite validation trial; skipping final training")
    return out_path
