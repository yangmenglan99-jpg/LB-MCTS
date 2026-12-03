"""
配置加载与统一 CLI - Methods 下所有入口共用的配置层。

职责
----
1. 读取 ``Config/methods/*.yaml``，支持 ``extends`` 继承与深度合并。
2. 读取 ``Config/datasets.yaml``，把数据集名称解析为 CSV 路径/目标列/指标。
3. 组合 CASH-CRS 检索配置档（``Config/cash_crs/profiles/*.yaml``）。
4. 把配置转换成 :class:`ExperimentConfig` 与各方法构造函数参数。
5. 提供一个统一的 ``run_method_cli``：所有 ``Methods/*/run.py`` 只保留一行调用。

路径约定
--------
* YAML 中所有相对路径都以**项目根目录**为基准。
* ``extends`` 的相对路径以**当前 YAML 文件所在目录**为基准。
* 环境变量占位符 ``${VAR}`` 在加载时替换；未设置时保留原样。

敏感信息
--------
API key 只从环境变量读取（见各方法 YAML 的 ``llm.api_key_env``），
不会写入配置快照或实验记录。
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = PROJECT_ROOT / "Config"
METHOD_CONFIG_DIR = CONFIG_DIR / "methods"
DATASET_CATALOG_PATH = CONFIG_DIR / "datasets.yaml"
DEFAULT_METHOD_CONFIG_DIR = METHOD_CONFIG_DIR
DEFAULT_PROFILES_DIR = CONFIG_DIR / "cash_crs" / "profiles"

_ENV_RE = re.compile(r"\$\{(\w+)\}")

_METHOD_ALIASES = {
    "rs": "RS", "random": "RS", "randomsearch": "RS", "random_search": "RS",
    "bo": "BO", "bayesianoptimization": "BO", "bayesian_optimization": "BO",
    "hb": "HB", "hyperband": "HB",
    "ac": "AC", "autocash": "AC",
    "amg": "AMG", "automhs_gpt": "AMG", "automhs-gpt": "AMG", "automhsgpt": "AMG",
    "actr": "ACTR", "autoctr": "ACTR",
    "llm_cash": "LLMCASH", "llm-cash": "LLMCASH", "llmcash": "LLMCASH",
    "lb_mcts": "LBMCTS", "lb-mcts": "LBMCTS", "lbmcts": "LBMCTS",
    "cash-crs": "CASH-CRS", "cash_crs": "CASH-CRS", "cashcrs": "CASH-CRS",
}

_CONFIG_SLUGS = {
    "RS": "rs", "BO": "bo", "HB": "hb", "AC": "ac", "AMG": "amg",
    "ACTR": "actr", "LLMCASH": "llm_cash", "LBMCTS": "lb_mcts",
    "CASH-CRS": "cash_crs",
}

# CASH-CRS 的 --set 前缀：这些配置属于检索/YAML 层，而不是方法参数层。
CASH_CRS_CONFIG_ROOTS = frozenset({
    "retrieval", "meta_features", "feature_selection", "normalization", "paths",
})


# ══════════════════════════════════════════════════════════════════════════
#  YAML 加载
# ══════════════════════════════════════════════════════════════════════════

def project_root() -> Path:
    return PROJECT_ROOT


def canonical_method_name(name: str) -> str:
    """把 ``rs`` / ``random`` / ``LLM-CASH`` 等统一为规范名。"""
    key = str(name).strip()
    return _METHOD_ALIASES.get(key.lower(), key.upper())


def method_config_slug(method: str) -> str:
    canonical = canonical_method_name(method)
    if canonical in _CONFIG_SLUGS:
        return _CONFIG_SLUGS[canonical]
    return canonical.lower().replace("-", "_")


def _resolve_input_path(path: str | os.PathLike, base: Path = PROJECT_ROOT) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    if candidate.is_file():
        return candidate.resolve()
    return (base / candidate).resolve()


def _resolve_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(
            lambda match: os.environ.get(match.group(1), match.group(0)), value,
        )
    if isinstance(value, dict):
        return {key: _resolve_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env(item) for item in value]
    return value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """深度合并两个映射；override 的标量/列表整体替换 base。"""
    merged: Dict[str, Any] = copy.deepcopy(dict(base or {}))
    for key, value in (override or {}).items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config_file(path: str | os.PathLike, _stack: Optional[tuple] = None) -> Dict[str, Any]:
    """加载 YAML，递归处理 ``extends``，替换环境变量。

    ``extends`` 可以是单个路径或路径列表；列表按顺序合并，后面的覆盖前面的。
    """
    config_path = _resolve_input_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    stack = tuple(_stack or ())
    if config_path in stack:
        chain = " -> ".join(str(item) for item in stack + (config_path,))
        raise ValueError(f"配置 extends 出现循环: {chain}")
    stack = stack + (config_path,)

    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"配置根节点必须是映射: {config_path}")

    raw = dict(raw)
    parents = raw.pop("extends", None)
    if parents is None:
        merged: Dict[str, Any] = {}
    else:
        if isinstance(parents, (str, os.PathLike)):
            parents = [parents]
        if not isinstance(parents, list):
            raise ValueError(f"extends 必须是路径或路径列表: {config_path}")
        merged = {}
        for parent in parents:
            parent_path = Path(str(parent)).expanduser()
            if not parent_path.is_absolute():
                parent_path = config_path.parent / parent_path
            merged = deep_merge(merged, load_config_file(parent_path, stack))

    merged = deep_merge(merged, raw)
    merged["__config_path__"] = str(config_path)
    return _resolve_env(merged)


def load_method_config(
    method_or_path: str,
    config_dir: str | os.PathLike | None = None,
) -> tuple[Dict[str, Any], Path]:
    """按方法名或显式路径加载配置。

    返回 ``(配置字典, 实际文件路径)``；``__config_path__`` 已写入字典。
    """
    candidate = Path(str(method_or_path)).expanduser()
    if candidate.suffix.lower() in {".yaml", ".yml"} or candidate.is_file():
        path = _resolve_input_path(candidate)
    else:
        directory = Path(config_dir) if config_dir else DEFAULT_METHOD_CONFIG_DIR
        if not directory.is_absolute():
            directory = PROJECT_ROOT / directory
        path = directory / f"{method_config_slug(method_or_path)}.yaml"
    config = load_config_file(path)
    return config, path


def _set_nested(config: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = [key for key in str(dotted_key).split(".") if key]
    if not keys:
        raise ValueError("--set 的键不能为空")
    current = config
    for key in keys[:-1]:
        child = current.get(key)
        if child is None:
            child = {}
            current[key] = child
        if not isinstance(child, dict):
            raise ValueError(f"--set {dotted_key}: {key!r} 不是映射，无法继续写入")
        current = child
    current[keys[-1]] = value


def apply_overrides(config: Dict[str, Any], assignments: Iterable[str]) -> Dict[str, Any]:
    """应用 ``key=value`` 形式的覆盖；value 用 YAML 规则解析类型。"""
    result = copy.deepcopy(config)
    for assignment in assignments or []:
        if "=" not in assignment:
            raise ValueError(f"--set 需要 key=value 形式，得到: {assignment!r}")
        key, raw_value = assignment.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--set 的键不能为空: {assignment!r}")
        _set_nested(result, key, yaml.safe_load(raw_value))
    return result


# ══════════════════════════════════════════════════════════════════════════
#  数据集目录
# ══════════════════════════════════════════════════════════════════════════

def load_dataset_catalog(path: str | os.PathLike | None = None) -> Dict[str, Dict[str, Any]]:
    catalog_path = _resolve_input_path(path or DATASET_CATALOG_PATH)
    config = load_config_file(catalog_path)
    datasets = config.get("datasets")
    if not isinstance(datasets, Mapping) or not datasets:
        raise ValueError(f"数据集目录为空或格式错误: {catalog_path}")
    normalized: Dict[str, Dict[str, Any]] = {}
    for name, entry in datasets.items():
        if not isinstance(entry, Mapping) or not entry.get("path"):
            raise ValueError(f"数据集 {name!r} 缺少 path 字段")
        row = dict(entry)
        row["path"] = str(_resolve_path(row["path"]))
        row.setdefault("target", None)
        row.setdefault("drop_columns", [])
        row.setdefault("metric", None)
        row.setdefault("task_type", "auto")
        if row["drop_columns"] is None:
            row["drop_columns"] = []
        normalized[str(name)] = row
    return normalized


def resolve_dataset(
    name: str,
    catalog: Optional[Mapping[str, Mapping[str, Any]]] = None,
    *,
    catalog_path: str | os.PathLike | None = None,
) -> Dict[str, Any]:
    """按名称取数据集条目。

    ``catalog`` 允许调用方传入已经加载好的目录（避免重复读盘）；
    未传入时按 ``catalog_path`` 加载，缺省仍是 ``Config/datasets.yaml``。
    """
    if catalog is None:
        catalog = load_dataset_catalog(catalog_path)
    if name not in catalog:
        available = ", ".join(sorted(catalog))
        source = _resolve_input_path(catalog_path or DATASET_CATALOG_PATH)
        raise KeyError(f"未知数据集 {name!r}；{source} 中可用: {available}")
    entry = dict(catalog[name])
    entry["name"] = name
    return entry


def _resolve_path(value: Any, base: Path = PROJECT_ROOT) -> Any:
    if not isinstance(value, str) or not value:
        return value
    if value.startswith("${") or value.startswith("/"):
        return value
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def resolve_paths_section(config: Dict[str, Any]) -> Dict[str, Any]:
    """返回 ``paths`` 的绝对路径副本（不修改原配置）。"""
    paths = config.get("paths") or {}
    resolved = {}
    for key, value in paths.items():
        resolved[key] = str(_resolve_path(value)) if isinstance(value, str) else value
    return resolved


# ══════════════════════════════════════════════════════════════════════════
#  CASH-CRS 配置档
# ══════════════════════════════════════════════════════════════════════════

def _profiles_directory(config: Mapping[str, Any]) -> Path:
    directory = (config.get("method_options") or {}).get("profiles_dir")
    path = _resolve_input_path(directory) if directory else DEFAULT_PROFILES_DIR
    return path


def list_cash_crs_profiles(config: Mapping[str, Any]) -> list[dict]:
    directory = _profiles_directory(config)
    if not directory.is_dir():
        return []
    rows = []
    for path in sorted(directory.glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        try:
            loaded = load_config_file(path)
        except Exception as exc:  # noqa: BLE001 - 列表命令不应因单个坏文件失败
            rows.append({"name": path.stem, "path": str(path), "error": str(exc)})
            continue
        rows.append({
            "name": path.stem,
            "path": str(path),
            "description": loaded.get("description", ""),
        })
    return rows


def load_cash_crs_profile(
    config: Mapping[str, Any],
    profile: Optional[str] = None,
) -> tuple[Dict[str, Any], Optional[Path]]:
    """加载并组合 CASH-CRS profile，返回 ``(配置字典, profile 路径)``。"""
    options = config.get("method_options") or {}
    name = profile or options.get("profile") or "default"
    if str(name).endswith((".yaml", ".yml")) or Path(str(name)).is_file():
        path = _resolve_input_path(name)
    else:
        path = _profiles_directory(config) / f"{name}.yaml"
    if not path.is_file():
        available = ", ".join(row["name"] for row in list_cash_crs_profiles(config))
        raise FileNotFoundError(
            f"CASH-CRS profile 不存在: {path}"
            + (f"；可用: {available}" if available else "")
        )
    return load_config_file(path), path


# ══════════════════════════════════════════════════════════════════════════
#  ExperimentConfig / 方法参数
# ══════════════════════════════════════════════════════════════════════════

def _format_config_name(template: Optional[str], method: str, dataset: str) -> str:
    if not template:
        return f"{method_config_slug(method)}_{dataset}"
    try:
        return str(template).format(method=method_config_slug(method), dataset=dataset)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(
            f"config_file_name 模板 {template!r} 无效；可用变量: {{method}}, {{dataset}}"
        ) from exc


def build_experiment_config(
    method: str,
    config: Mapping[str, Any],
    *,
    dataset: Optional[str] = None,
    cli_overrides: Optional[Mapping[str, Any]] = None,
    dataset_catalog_path: str | os.PathLike | None = None,
) -> tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """把 YAML 配置转换为 ``ExperimentConfig``。

    ``dataset_catalog_path`` 允许使用默认目录之外的数据集清单，
    例如基准实验生成的 ``Config/datasets_benchmark.yaml``。
    返回 ``(ExperimentConfig, dataset_entry, method_options)``。
    """
    from baselines.core.types import ExperimentConfig

    method_name = canonical_method_name(method)
    experiment = dict(config.get("experiment") or {})
    overrides = dict(cli_overrides or {})
    dataset_name = overrides.get("dataset") or dataset or config.get("dataset")
    if not dataset_name:
        raise ValueError(f"{method_name}: 配置缺少 dataset，且命令行未提供 --dataset")
    entry = resolve_dataset(str(dataset_name), catalog_path=dataset_catalog_path)

    seed = overrides.get("seed", experiment.get("seed", 42))
    fold_index = overrides.get("fold_index", experiment.get("fold_index", 0))
    test_size = overrides.get("test_size", experiment.get("test_size", 0.2))
    validation_size = overrides.get(
        "validation_size", experiment.get("validation_size", 0.25),
    )
    for label, value in (("test_size", test_size), ("validation_size", validation_size)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < float(value) < 1:
            raise ValueError(f"{label} 必须在 (0, 1) 内，得到: {value!r}")

    metric = (
        overrides.get("metric")
        or experiment.get("metric")
        or entry.get("metric")
        or "roc_auc"
    )
    task_type = experiment.get("task_type") or entry.get("task_type") or "auto"
    if str(task_type).strip().lower() in {"", "none", "null"}:
        task_type = "auto"

    search_space = dict(experiment.get("search_space") or {})
    include = search_space.get("include") or None
    exclude = search_space.get("exclude") or None
    if include and exclude:
        raise ValueError("search_space.include 与 search_space.exclude 不能同时设置")

    method_options = copy.deepcopy(dict(config.get("method_options") or {}))
    allow_target_overlap = bool(method_options.pop("allow_target_overlap", False))

    ac_assets = (config.get("paths") or {}).get("assets_dir") if method_name == "AC" else None
    if method_name == "AC":
        ac_assets = method_options.pop("assets_dir", ac_assets)

    max_iterations = overrides.get("max_iterations", config.get("max_iterations", 50))
    if not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations <= 0:
        raise ValueError(f"max_iterations 必须是正整数，得到: {max_iterations!r}")

    exp_config = ExperimentConfig(
        dataset=str(dataset_name),
        fold_index=int(fold_index),
        random_state=int(seed),
        metric=str(metric),
        task_type=str(task_type),
        hpo_method=method_name,
        max_iterations=int(max_iterations),
        ac_assets_path=str(_resolve_path(ac_assets)) if ac_assets else None,
        allow_target_overlap=allow_target_overlap,
        bo_n_warmup=int(method_options.get("n_warmup", 20)),
        bo_kappa=float(method_options.get("kappa", 2.576)),
        csv_path=str(entry["path"]),
        csv_drop_cols=list(entry.get("drop_columns") or []),
        csv_target_col=entry.get("target"),
        config_file_name=_format_config_name(
            overrides.get("config_file_name") or config.get("config_file_name"),
            method_name, str(dataset_name),
        ),
        test_size=float(test_size),
        validation_size=float(validation_size),
        search_space_include=list(include) if include else None,
        search_space_exclude=list(exclude) if exclude else None,
        method_options=method_options,
    )
    return exp_config, entry, method_options


def build_constructor_options(
    method: str,
    config: Mapping[str, Any],
    method_options: Mapping[str, Any],
) -> Dict[str, Any]:
    """把通用 method_options 映射为各构造函数接受的参数。"""
    method_name = canonical_method_name(method)
    options = dict(method_options or {})

    if method_name == "BO":
        return {
            "backend": options.get("backend", "gp"),
            "n_warmup": options.get("n_warmup", 20),
            "kappa": options.get("kappa", 2.576),
            "n_candidate_samples": options.get("n_candidate_samples", 2000),
            "gp_kernel_nu": options.get("gp_kernel_nu", 2.5),
            "gp_alpha": options.get("gp_alpha", 1.0e-3),
            "gp_n_restarts_optimizer": options.get("gp_n_restarts_optimizer", 2),
        }

    if method_name == "HB":
        allowed = {
            "n_trials", "deterministic", "min_budget", "max_budget", "output_dir",
            "n_configs", "n_configs_per_hyperparameter", "max_ratio",
        }
        result = {key: value for key, value in options.items() if key in allowed}
        paths = resolve_paths_section(dict(config))
        if result.get("output_dir") is None:
            result["output_dir"] = paths.get("smac_dir")
        return result

    if method_name == "AC":
        return {
            "ga": dict(options.get("ga") or {}),
            "priority_theta_ratio": options.get("priority_theta_ratio", 0.3),
            "rf_n_estimators": options.get("rf_n_estimators", 100),
        }

    if method_name == "AMG":
        return {
            "temperature": options.get("temperature", 0.7),
            "gpt_version": options.get("model", ""),
            "one_shot": bool(options.get("one_shot", False)),
            "use_feedback": bool(options.get("use_feedback", False)),
        }

    if method_name == "LLMCASH":
        llm_paths = config.get("history") or {}
        paths = resolve_paths_section(dict(config))
        return {
            "mode": options.get("mode"),
            "n_configs_per_query": options.get("n_configs_per_query"),
            "llm_model": options.get("model"),
            "temperature": options.get("temperature"),
            "max_tokens": options.get("max_tokens"),
            "llm_seed": options.get("llm_seed"),
            "history_kb_path": (
                str(_resolve_path(llm_paths.get("kb_path")))
                if llm_paths.get("kb_path") else None
            ),
            "history_dataset_dir": (
                str(_resolve_path(llm_paths.get("dataset_dir")))
                if llm_paths.get("dataset_dir") else None
            ),
            "retrieval_k": options.get("retrieval_k"),
            "retrieval_strategy": options.get("retrieval_strategy"),
            "context_random_n": options.get("context_random_n"),
            "history_max_records": options.get("history_max_records", 10000),
            "history_max_configs_per_task": options.get("history_max_configs_per_task", 10),
            "history_max_chars": options.get("history_max_chars", 40000),
            "require_llm_candidates": bool(options.get("require_llm_candidates", False)),
            "save_prompt": options.get("save_prompt"),
            "prompt_dir": paths.get("prompts_dir"),
        }

    if method_name == "LBMCTS":
        return {
            "c_puct": options.get("c_puct", 2 ** 0.5),
            "warmup_per_algorithm": options.get("warmup_per_algorithm", 3),
            "candidate_batch_size": options.get("candidate_batch_size", 128),
            "max_sampling_rounds": options.get("max_sampling_rounds", 16),
            "bo_min_observations": options.get("bo_min_observations", 3),
            "bo_random_candidates": options.get("bo_random_candidates", 256),
            "bo_local_candidates_per_node": options.get(
                "bo_local_candidates_per_node", 8,
            ),
            "bo_local_max_candidates": options.get("bo_local_max_candidates", 256),
            "bo_local_stdev": options.get("bo_local_stdev", 0.2),
            "bo_xi": options.get("bo_xi", 0.0),
            "gp_alpha": options.get("gp_alpha", 1e-3),
            "gp_kernel_nu": options.get("gp_kernel_nu", 2.5),
            "gp_n_restarts_optimizer": options.get("gp_n_restarts_optimizer", 0),
        }

    if method_name == "CASH-CRS":
        allowed = {
            "kb_path", "index_path", "meta_cache_path", "meta_feature_source",
            "normalization_stats_path", "target_features", "top_k_sim",
            "top_k_config", "n_push", "algorithm_n_push", "similarity_decay",
            "leave_one_out", "weights", "config", "feature_selection", "normalization",
        }
        return {
            key: value for key, value in options.items()
            if key in allowed and value is not None
        }

    return {}


# ══════════════════════════════════════════════════════════════════════════
#  LLM 凭据 / 模块配置
# ══════════════════════════════════════════════════════════════════════════

def first_env(names: Iterable[str]) -> tuple[str, Optional[str]]:
    """返回第一个非空环境变量 ``(值, 变量名)``。"""
    for name in names:
        value = os.environ.get(str(name), "")
        if value:
            return value, str(name)
    return "", None


def llm_env_names(config: Mapping[str, Any], method: str) -> list[str]:
    configured = (config.get("llm") or {}).get("api_key_env")
    if configured:
        return [str(name) for name in configured]
    if canonical_method_name(method) == "AMG":
        return ["AMG_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"]
    return ["LLM_CASH_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"]


def configure_llm_module(method: str, config: Mapping[str, Any]) -> dict:
    """把配置写入 AMG / LLM-CASH 的模块级客户端设置。

    只从环境变量读取密钥；返回不含密钥的诊断信息，供日志与快照使用。
    """
    method_name = canonical_method_name(method)
    options = dict(config.get("method_options") or {})
    env_names = llm_env_names(config, method_name)
    api_key, key_source = first_env(env_names)
    api_base = options.get("api_base")
    timeout = options.get("timeout")
    max_retries = options.get("max_retries")

    if method_name == "AMG":
        from baselines.hpo import amg
        amg.LLM_API_KEY = api_key
        if api_base:
            amg.LLM_BASE_URL = str(api_base)
        if options.get("model"):
            amg.LLM_MODEL_NAME = str(options["model"])
        if options.get("temperature") is not None:
            amg.LLM_TEMPERATURE = float(options["temperature"])
        if timeout is not None:
            amg.LLM_TIMEOUT = int(timeout)
        if max_retries is not None:
            amg.LLM_MAX_RETRIES = int(max_retries)

    elif method_name == "LLMCASH":
        from baselines.hpo import llm_cash
        llm_cash.LLM_API_KEY = api_key
        if api_base:
            llm_cash.LLM_BASE_URL = str(api_base)
        if options.get("model"):
            llm_cash.LLM_MODEL_NAME = str(options["model"])
        if options.get("temperature") is not None:
            llm_cash.LLM_TEMPERATURE = float(options["temperature"])
        if options.get("max_tokens") is not None:
            llm_cash.LLM_MAX_TOKENS = int(options["max_tokens"])
        if timeout is not None:
            llm_cash.LLM_TIMEOUT = int(timeout)
        if max_retries is not None:
            llm_cash.LLM_MAX_RETRIES = int(max_retries)
        if options.get("mode"):
            llm_cash.DEFAULT_MODE = str(options["mode"])
        if options.get("n_configs_per_query") is not None:
            llm_cash.N_CONFIGS_PER_QUERY = int(options["n_configs_per_query"])
        if options.get("save_prompt") is not None:
            llm_cash.SAVE_PROMPT = bool(options["save_prompt"])

    return {"api_key_set": bool(api_key), "api_key_env": key_source, "candidates": env_names}


# ══════════════════════════════════════════════════════════════════════════
#  有效配置快照
# ══════════════════════════════════════════════════════════════════════════

def _redact(value: Any, key: str = "") -> Any:
    if isinstance(value, Mapping):
        return {k: _redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(item, key) for item in value]
    if key.lower() in {"api_key", "password", "secret", "token"} and value:
        return "***"
    return value


def _yaml_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return _yaml_safe(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_yaml_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_effective_payload(
    method: str,
    config: Mapping[str, Any],
    config_path: Path,
    exp_config: Any,
    dataset_entry: Mapping[str, Any],
    constructor_options: Mapping[str, Any],
    *,
    profile: Optional[Mapping[str, Any]] = None,
    profile_path: Optional[Path] = None,
    llm_diagnostics: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    experiment_payload = dataclasses.asdict(exp_config)
    method_options_payload = dict(config.get("method_options") or {})
    constructor_payload = dict(constructor_options)
    if profile is not None:
        # 组合后的 profile 单独放在 cash_crs_profile 中，避免在快照里重复三份。
        experiment_payload.get("method_options", {}).pop("config", None)
        method_options_payload.pop("config", None)
        constructor_payload.pop("config", None)

    # 线程预算写入快照：六种方法共用同一口径，便于事后核对公平性。
    # 用 get_model_threads() 而不是直接读 YAML，快照记录的是实际生效值
    # （环境变量 CASH_MODEL_THREADS 优先于 runtime.model_threads）。
    from baselines.core.models import get_model_threads

    payload = {
        "method": canonical_method_name(method),
        "method_config_file": str(config_path),
        "dataset": dict(dataset_entry),
        "experiment": experiment_payload,
        "runtime": {"model_threads": get_model_threads()},
        "method_options": _redact(method_options_payload),
        "constructor_options": _redact(constructor_payload),
        "llm": _redact(dict(llm_diagnostics or {})),
    }
    if profile is not None:
        payload["cash_crs_profile"] = _redact(dict(profile))
        payload["cash_crs_profile_file"] = str(profile_path) if profile_path else None
    return _yaml_safe(payload)


def write_effective_config(payload: Mapping[str, Any], output_dir: str | os.PathLike,
                           config_file_name: str) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{config_file_name}.effective-config.yaml"
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(dict(payload), stream, sort_keys=False,
                       allow_unicode=True, default_flow_style=False)
    return path


# ══════════════════════════════════════════════════════════════════════════
#  统一 CLI
# ══════════════════════════════════════════════════════════════════════════

def build_parser(method: str) -> argparse.ArgumentParser:
    method_name = canonical_method_name(method)
    parser = argparse.ArgumentParser(
        description=f"运行 {method_name}（配置来自 Config/methods/）",
    )
    parser.add_argument("--config", default=None,
                        help="方法配置文件；默认 Config/methods/<method>.yaml")
    parser.add_argument("--dataset", default=None,
                        help="数据集目录中的数据集名称")
    parser.add_argument("--dataset-catalog", default=None,
                        help="数据集目录 YAML；默认 Config/datasets.yaml，"
                             "基准实验可指向 Config/datasets_benchmark.yaml")
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fold", type=int, default=None, dest="fold_index")
    parser.add_argument("--metric", default=None)
    parser.add_argument("--test-size", type=float, default=None)
    parser.add_argument("--validation-size", type=float, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="临时覆盖任意配置项，可重复；例如 --set retrieval.top_k_sim=20")
    parser.add_argument("--print-config", action="store_true",
                        help="打印合并后的有效配置并退出，不执行实验")
    if method_name == "CASH-CRS":
        parser.add_argument("--profile", default=None,
                            help="CASH-CRS 检索配置档名称（Config/cash_crs/profiles/）")
        parser.add_argument("--list-profiles", action="store_true",
                            help="列出可用检索配置档并退出")
    return parser


def _cli_experiment_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    mapping = {
        "dataset": args.dataset,
        "max_iterations": args.max_iterations,
        "seed": args.seed,
        "fold_index": args.fold_index,
        "metric": args.metric,
        "test_size": args.test_size,
        "validation_size": args.validation_size,
    }
    return {key: value for key, value in mapping.items() if value is not None}


def prepare_run(
    method: str,
    argv: Optional[list[str]] = None,
) -> dict:
    """解析参数并组装所有运行期对象；不执行训练。"""
    method_name = canonical_method_name(method)
    args = build_parser(method_name).parse_args(argv)

    config, config_path = load_method_config(args.config or method_name)

    if method_name == "CASH-CRS" and args.profile:
        options = config.get("method_options")
        if not isinstance(options, dict):
            options = {}
            config["method_options"] = options
        options["profile"] = args.profile

    # 确定哪些 --set 覆盖落到方法配置、哪些落到 CASH-CRS profile。
    # paths 同时作用于两边：results_dir/logs_dir 属于方法配置，
    # sqlite_db/kb_index 属于 profile。
    method_overrides: list[str] = []
    profile_overrides: list[str] = []
    for assignment in args.set:
        key = assignment.split("=", 1)[0].strip()
        root = key.split(".", 1)[0]
        if method_name == "CASH-CRS" and root in CASH_CRS_CONFIG_ROOTS:
            profile_overrides.append(assignment)
            if root == "paths":
                method_overrides.append(assignment)
        else:
            method_overrides.append(assignment)
    config = apply_overrides(config, method_overrides)

    if method_name == "CASH-CRS" and getattr(args, "list_profiles", False):
        return {"list_profiles": list_cash_crs_profiles(config), "args": args}

    exp_config, dataset_entry, method_options = build_experiment_config(
        method_name, config,
        cli_overrides=_cli_experiment_overrides(args),
        dataset_catalog_path=getattr(args, "dataset_catalog", None),
    )

    profile_config = None
    profile_path = None
    if method_name == "CASH-CRS":
        profile_config, profile_path = load_cash_crs_profile(config)
        profile_config = apply_overrides(profile_config, profile_overrides)
        method_options["config"] = profile_config

    constructor_options = build_constructor_options(method_name, config, method_options)

    paths = resolve_paths_section(config)
    output_dir = args.output_dir or paths.get("results_dir") or str(
        PROJECT_ROOT / "Methods" / "_results" / "outputs"
    )
    output_dir = str(_resolve_path(output_dir))

    return {
        "method": method_name,
        "args": args,
        "config": config,
        "config_path": config_path,
        "experiment": exp_config,
        "dataset": dataset_entry,
        "method_options": method_options,
        "constructor_options": constructor_options,
        "profile": profile_config,
        "profile_path": profile_path,
        "paths": paths,
        "output_dir": output_dir,
    }


def print_effective_config(prepared: Mapping[str, Any]) -> str:
    payload = build_effective_payload(
        prepared["method"], prepared["config"], prepared["config_path"],
        prepared["experiment"], prepared["dataset"],
        prepared["constructor_options"],
        profile=prepared.get("profile"), profile_path=prepared.get("profile_path"),
        llm_diagnostics={
            "api_key_set": bool(first_env(llm_env_names(
                prepared["config"], prepared["method"]))[0]),
        },
    )
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True,
                          default_flow_style=False)


def run_method_cli(
    method: str,
    argv: Optional[list[str]] = None,
) -> Optional[str]:
    """统一入口：加载配置 → 可选打印 → 运行实验 → 保存有效配置快照。"""
    prepared = prepare_run(method, argv)

    if "list_profiles" in prepared:
        rows = prepared["list_profiles"]
        if not rows:
            print("没有可用的 CASH-CRS profile。")
        for row in rows:
            description = row.get("description") or row.get("error") or ""
            print(f"{row['name']}\t{description}")
        return None

    method_name = prepared["method"]

    # ── 统一线程预算 ──
    # 六种方法共用同一份 runtime.model_threads，保证每次 trial 的线程数一致；
    # 显式设置的环境变量优先，便于调度层按并发数收紧。
    # 放在 --print-config 之前，快照/打印里记录的就是实际生效值。
    runtime = prepared["config"].get("runtime") or {}
    configured_threads = runtime.get("model_threads")
    if configured_threads is not None:
        os.environ.setdefault("CASH_MODEL_THREADS", str(configured_threads))

    if prepared["args"].print_config:
        print(print_effective_config(prepared), end="")
        return None

    from baselines.core.utils import add_log_file, get_logger
    from baselines.evaluation import run_experiment

    log = get_logger()
    paths = prepared["paths"]
    slug = method_config_slug(method_name)
    if paths.get("logs_dir"):
        add_log_file(paths["logs_dir"], prefix=slug)

    exp_config = prepared["experiment"]
    config = prepared["config"]

    # 先写快照，失败时也能看到本次实际使用的配置。
    llm_diagnostics = None
    if method_name in {"AMG", "LLMCASH"}:
        llm_diagnostics = configure_llm_module(method_name, config)
        if method_name == "LLMCASH":
            # 提示词目录在构造 LLMCASH 时由模块读取；无论是否配置密钥都要先设置。
            if prepared["paths"].get("prompts_dir"):
                # 配置优先于外部环境变量，保证 --set paths.prompts_dir=... 生效。
                os.environ["LLM_CASH_PROMPT_DIR"] = prepared["paths"]["prompts_dir"]
            from baselines.hpo import llm_cash
            llm_cash.TEST_SIZE = float(exp_config.test_size)
        if not llm_diagnostics["api_key_set"]:
            log.warning("%s: 未检测到 LLM API key；可用环境变量: %s",
                        method_name, ", ".join(llm_diagnostics["candidates"]))

    payload = build_effective_payload(
        method_name, config, prepared["config_path"], exp_config,
        prepared["dataset"], prepared["constructor_options"],
        profile=prepared.get("profile"), profile_path=prepared.get("profile_path"),
        llm_diagnostics=llm_diagnostics,
    )
    snapshot = write_effective_config(
        payload, prepared["output_dir"], exp_config.config_file_name,
    )

    log.info("=" * 60)
    log.info("%s | dataset=%s | budget=%d | metric=%s | task=%s",
             method_name, exp_config.dataset, exp_config.max_iterations,
             exp_config.metric, exp_config.task_type)
    log.info("method config: %s", prepared["config_path"])
    if prepared.get("profile_path"):
        log.info("CASH-CRS profile: %s", prepared["profile_path"])
    log.info("effective config snapshot: %s", snapshot)
    log.info("=" * 60)

    kwargs: Dict[str, Any] = {}
    if method_name == "LLMCASH":
        options = dict(prepared["constructor_options"])
        options.pop("prompt_dir", None)
        kwargs["llm_cash_options"] = options
    elif method_name == "CASH-CRS":
        kwargs["cash_crs_options"] = dict(prepared["constructor_options"])
    elif method_name in {"BO", "HB", "AC", "AMG"}:
        # 这些方法由工厂从 exp_config.method_options 读取构造参数。
        exp_config.method_options.update(prepared["constructor_options"])
        if method_name == "HB" and prepared["constructor_options"].get("output_dir"):
            exp_config.method_options["output_dir"] = prepared["constructor_options"]["output_dir"]

    out = run_experiment(exp_config, output_dir=prepared["output_dir"], **kwargs)
    log.info("Validation history: %s", out)
    log.info("Final test result (if successful): %s",
             out.removesuffix(".csv.gz") + ".final.csv.gz")
    if method_name == "CASH-CRS":
        log.info("Recommendation audit: %s",
                 out.removesuffix(".csv.gz") + ".recommendation.json")
    if method_name == "LBMCTS":
        log.info("Tree audit: %s",
                 out.removesuffix(".csv.gz") + ".tree.json")
    return out
