"""
HPO 工厂 - 根据名称动态加载 HPO 方法。
"""

from __future__ import annotations

import dataclasses

from ConfigSpace import ConfigurationSpace

from baselines.core.history import TrialHistory
from baselines.core.types import ExperimentConfig
from baselines.hpo.base import HPO

_ALIASES = {
    "random": "RS",
    "bayesianoptimization": "BO",
    "hyperband": "HB",
    "autocash": "AC",
    "automhs_gpt": "AMG",
    "actr": "ACTR",
    "autoctr": "ACTR",
    "llm_cash": "LLMCASH",
    "llm-cash": "LLMCASH",
    "llmcash": "LLMCASH",
    "lb-mcts": "LBMCTS",
    "lb_mcts": "LBMCTS",
    "lbmcts": "LBMCTS",
    "cash-crs": "CASH-CRS",
    "cash_crs": "CASH-CRS",
    "cashcrs": "CASH-CRS",
}


def _constructor_options(cls, options: dict | None) -> dict:
    """只保留目标 dataclass 的 init 字段，忽略配置层专用键。

    测试中可能把目标类替换成 mock；此时无法枚举 dataclass 字段，原样转发，
    避免静默丢弃调用方显式传入的参数。
    """
    options = dict(options or {})
    if not dataclasses.is_dataclass(cls):
        return options
    allowed = {
        field.name for field in dataclasses.fields(cls) if field.init
    }
    return {key: value for key, value in options.items() if key in allowed}


def load_hpo_method(
    method_name: str,
    history: TrialHistory,
    cs: ConfigurationSpace,
    exp_config: ExperimentConfig,
    training_data: tuple | None = None,
    *,
    llm_cash_options: dict | None = None,
    cash_crs_options: dict | None = None,
    raw_training_data: tuple | None = None,
) -> HPO:
    """工厂函数：根据名称实例化 HPO 方法。

    支持别名:
        "random" / "RS"           → 随机搜索 (Random Search)
        "bo" / "bayesianoptimization" / "BO"  → 贝叶斯优化 (Bayesian Optimization)
        "hb" / "hyperband" / "HB"            → Hyperband
        "ac" / "autocash" / "AC"             → AutoCASH（元学习算法选择 + 空间剪枝）
        "amg" / "automhs_gpt" / "AMG"        → AutoMHS-GPT（GPT 推荐）
        "actr" / "autoctr" / "ACTR"          → AutoCTR（元学习 CASH）
        "llm_cash" / "llmcash" / "LLMCASH"   → LLM-CASH（LLM 上下文内元学习）
        "lb_mcts" / "lb-mcts" / "LBMCTS"     → LB-MCTS（树结构 CASH 搜索）

    ``llm_cash_options`` 将历史池、只读知识库参数及模式显式传给 LLMCASH。
    未指定的选项沿用该类及模块默认值；其他方法不接受此参数。
    """
    resolved = _ALIASES.get(method_name, method_name)
    if llm_cash_options is not None and resolved != "LLMCASH":
        raise ValueError("llm_cash_options 仅适用于 LLMCASH")

    if cash_crs_options is not None and resolved != "CASH-CRS":
        raise ValueError("cash_crs_options 仅适用于 CASH-CRS")
    method_options = dict(getattr(exp_config, "method_options", None) or {})

    if resolved == "CASH-CRS":
        from importlib import import_module
        options = dict(method_options)
        options.update(cash_crs_options or {})
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        cls = import_module("baselines.hpo.CASH-CRS").CASHCRS
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "RS":
        from baselines.hpo.rs import RandomSearch
        return RandomSearch(history=history, cs=cs, exp_config=exp_config)
    elif resolved == "BO":
        from baselines.hpo.bo import BayesianOptimization
        options = {
            "backend": "gp",
            "n_warmup": exp_config.bo_n_warmup,
            "kappa": exp_config.bo_kappa,
            "n_candidate_samples": 2000,
            "gp_kernel_nu": 2.5,
            "gp_alpha": 1e-3,
            "gp_n_restarts_optimizer": 2,
        }
        options.update({
            key: value for key, value in method_options.items() if key in options
        })
        return BayesianOptimization(
            history=history, cs=cs, exp_config=exp_config, **options,
        )
    elif resolved == "HB":
        from baselines.hpo.hb import Hyperband
        return Hyperband(history=history, cs=cs, exp_config=exp_config,
                         **_constructor_options(Hyperband, method_options))
    elif resolved == "AC":
        from baselines.hpo.ac import AutoCASH
        return AutoCASH(history=history, cs=cs, exp_config=exp_config,
                        raw_training_data=raw_training_data,
                        **_constructor_options(AutoCASH, method_options))
    elif resolved == "AMG":
        from baselines.hpo import amg
        return amg.AutoMHSGPT(
            history=history, cs=cs, exp_config=exp_config,
            training_data=training_data,
            temperature=method_options.get("temperature", amg.LLM_TEMPERATURE),
            gpt_version=(method_options.get("gpt_version")
                         or method_options.get("model")
                         or amg.LLM_MODEL_NAME),
            one_shot=bool(method_options.get("one_shot", False)),
            use_feedback=bool(method_options.get("use_feedback", False)),
        )
    elif resolved in ("ACTR",):
        from baselines.hpo.aCTR import AutoCTR
        return AutoCTR(history=history, cs=cs, exp_config=exp_config)
    elif resolved == "LLMCASH":
        from baselines.hpo.llm_cash import LLMCASH
        options = dict(method_options)
        # 兼容用户在 --set 中直接写 method_options.model=...
        if "model" in options and "llm_model" not in options:
            options["llm_model"] = options.pop("model")
        options.update(llm_cash_options or {})
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入，不能放入 llm_cash_options")
        return LLMCASH(history=history, cs=cs, exp_config=exp_config,
                       raw_training_data=raw_training_data,
                       **_constructor_options(LLMCASH, options))
    elif resolved == "LBMCTS":
        from baselines.hpo.lb_mcts import LBMCTS
        return LBMCTS(history=history, cs=cs, exp_config=exp_config,
                      **_constructor_options(LBMCTS, method_options))
    else:
        raise ValueError(
            f"Unknown HPO method '{method_name}'. "
            f"Available: RS, BO, HB, AC, AMG, ACTR, LLMCASH, LBMCTS "
            f"(aliases: {list(_ALIASES.keys())})"
        )
