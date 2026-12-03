# Methods

CASH 问题基线方法的统一实现。所有方法共用同一套搜索空间、训练器与评估流程，
因此结果可直接对比。

## 目录

```
Methods/
├── RS/              # Random Search
├── BO/              # Bayesian Optimization
├── HB/              # Hyperband（补充基线，非五基线之一）
├── AC/              # Auto-CASH（含 AC 运行资产）
├── AMG/             # AutoMHS-GPT
├── LLM-CASH/        # LLM as In-Context Meta-Learner
├── LB-MCTS/         # LLM + BO 的树结构 CASH（分阶段复现）
├── CASH-CRS/        # 本研究的 CASH-CRS 方法
├── aCTR/            # AutoCTR（补充方法，暂无独立入口）
├── _shared/         # 共享内核：core、evaluation、hpo/base 与各方法实现
├── _tests/          # 契约测试与端到端测试
├── _data/           # 示例数据集与 temp_data 下载缓存（可重建）
├── _results/        # 运行结果、日志、CatBoost 残留
├── _docs/           # 复现与适配分析文档
├── _papers/         # 基线论文与阅读报告
├── conftest.py
└── requirements.txt
```

## 运行

在 `Methods/` 目录下执行：

```bash
python RS/run.py
python BO/run.py
python HB/run.py
python AC/run.py
python AMG/run.py
python LLM-CASH/run.py
python LB-MCTS/run.py
python CASH-CRS/run.py

# 全部基线统一跑批（计划见 Config/methods/run_all.yaml）
python _shared/tools/run_all_baselines.py
```

所有设置都来自 `Config/`，入口脚本本身不再保存数据集或参数：

- 数据集：`Config/datasets.yaml`，用 `--dataset <name>` 选择
- 方法参数：`Config/methods/<method>.yaml`，继承 `common.yaml`
- CASH-CRS 检索：`Config/cash_crs/profiles/*.yaml`，用 `--profile <name>` 切换
- 完整说明：`Config/README.md`

常用覆盖方式：

```bash
python BO/run.py --dataset diabetes --max-iterations 60
python CASH-CRS/run.py --list-profiles
python CASH-CRS/run.py --profile wide_recall
python RS/run.py --set experiment.test_size=0.3
python RS/run.py --print-config          # 只打印合并后的有效配置
```

结果写入 `Config` 中 `paths.results_dir` 指定的目录（默认
`_results/outputs/`），日志写入 `paths.logs_dir`；每次正式运行还会写出
`*.effective-config.yaml` 快照。

## 测试

```bash
pytest _tests -q
```

`conftest.py` 会把 `_shared/` 加入 `sys.path`，无需再设置 `PYTHONPATH`。

## 凭据

AMG 与 LLM-CASH 需要 LLM API key，脚本只从环境变量读取：

```bash
export AMG_API_KEY=...          # AMG / AutoMHS-GPT
export LLM_CASH_API_KEY=...     # LLM-CASH
```

如果 key 曾经写入过源码或提交过，请轮换后再使用。

## 数据与资产

- `_data/temp_data/` 下的 CSV 是下载缓存，已加入 `.gitignore`，可由
  `ac_repro/build_kb.py` / `aCTR/phase1` 重新生成。
- `AC/assets_cash_kb/`、`AC/assets_iris_holdout/` 是 AC 的运行资产，属于
  可复现实验的一部分，请勿删除；重建方式见
  `_shared/baselines/hpo/ac_repro/RUN.md` 与对应的 `build_spec_*.json`。
