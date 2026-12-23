# 会话上下文归档：Baseline Calibration · Synthetic Generative · Pareto Tables

> 生成时间：2026-06-07  
> 对应计划：`baseline_cal_synthetic_pareto_e1a25477.plan.md`（未修改计划文件本身）  
> 对话 transcript：`agent-transcripts/d760ba55-5874-4391-8890-68848fbdde66/d760ba55-5874-4391-8890-68848fbdde66.jsonl`

---

## 1. 对话脉络（从更早到本次）

### 1.1 MEPS 评估与论文证据（更早轮次）

- **问题**：`final_candidates_table.md` 中 F1 / zero err 显示为 0；RMSE 出现 221xx vs 235xx 不一致。
- **根因**：`configs/meps_final_candidates.yaml` 缺少 `seed: 42`，导致与历史 eval 不可比。
- **修复后**：在 **gpu37** 上 nohup 重跑完整 MEPS generative eval；`final_candidates_eval.json` 现含 CRPS / pinball / coverage。
- **关键 generative 结果（K=200, 5 seeds）**：
  - **hybrid**：RMSE ≈ **23569**，CRPS ≈ **5781**（generative 中最佳 RMSE/MAE/CRPS）
  - **dist_ft**：Pos.W ≈ **439**（正部 / 尾部分布最佳）
  - **classical two_part_xgb**：RMSE ≈ **23853**，但 CRPS 更差（≈5990）

### 1.2 Paper Evidence P0–P4（第一轮实现，本次计划之前）

已存在的基础设施：

| 模块 | 路径 |
|------|------|
| 概率指标 | `src/metrics/probabilistic.py`（CRPS, pinball, coverage, tail CRPS, zero log loss） |
| MEPS 经典基线 | `src/baselines/meps_models.py`（two_part_gamma/lognormal, tweedie, XGB/LGBM, super_learner_cv） |
| 统一基线 eval | `scripts/eval_meps_baselines_unified.py` |
| 合成经典 benchmark | `scripts/eval_synthetic_benchmark.py`（24 cells, `zero_rate_scales: [1.0]`） |
| 降水 supplementary | `scripts/eval_unified_benchmark.py` → `runs/precip_benchmark/` |
| Pareto 表/图 | `scripts/build_meps_final_tables.py` |
| 文档 | `docs/BENCHMARK_METRICS.md`, `docs/BENCHMARK_PROTOCOL.md` |

### 1.3 本次计划（Baseline Cal · Synthetic Generative · Dataset Search · Pareto）

用户指令：**按计划实现全部 todo，不编辑 plan 文件；从第一个 todo 开始标记 in_progress，全部完成前不停止。**

计划分块：

| 阶段 | 内容 |
|------|------|
| **P0** | MEPS 经典基线 zero gate 概率校准（val-fit isotonic/temperature/platt/prevalence） |
| **P0-rebuild** | 重建 `baseline_unified_eval.json`；扩展 `build_meps_final_tables.py` |
| **P1** | 合成 benchmark 9-cell pilot + generative 训练/评估/热力图 |
| **P2** | 第二真实数据集可行性报告 `docs/SECOND_DATASET_SEARCH.md` |
| **P3** | Pareto 框架表格、`paper_results_index.md`、可选 CRPS Pareto 图 |
| **Queues** | `queue_meps_baseline_calibration.sh`、`queue_synthetic_generative_benchmark.sh`、`queue_paper_evidence_p0_p3.sh` |

---

## 2. P0 问题诊断

当前经典基线共用 `_LogisticZeroStage`，`class_weight="balanced"`（`src/baselines/meps_models.py`）。

在 MEPS test 上（校准前）：

| 量 | 值 |
|----|-----|
| `p0_true` | ≈ **0.158** |
| `p0_pred_gate` | ≈ **0.429** |
| `zero_mass_error_pooled` | ≈ **0.27** |
| ROC-AUC | ≈ **0.77**（排序尚可，校准崩坏） |

Generative 模型已在 val 上用 isotonic/temperature（`src/zifm/gate_calibration.py`）；基线需同等处理。

---

## 3. 实现摘要（代码与行为）

### 3.1 P0 — 概率校准

**新增** `src/baselines/probability_calibration.py`：

- 输入：val/test 上 raw `p0` 或 logistic `decision_function`（作为 logits）
- 方法（val-fit，选最低 Brier）：
  - **Temperature** — 复用 `gate_calibration.fit_temperature_scaling`
  - **Isotonic** — 复用 `fit_isotonic` on sigmoid(logits)
  - **Platt** — `LogisticRegression(C=1e10)` on val logits
  - **Prevalence** — 标量 intercept 使 `mean(sigmoid(logit+b)) = val zero rate`
- 序列化：`runs/meps_baselines/calibrations/{model_id}.json`

**修改** `src/baselines/meps_models.py`：

- `_LogisticZeroStage.zero_logits()` = `-decision_function`
- `BaselinePredictor.raw_zero_logits()`, `set_calibrator()`, `predict_p0(calibrated=True)`
- `sample()` 使用 **校准后** `p0` 做 Bernoulli zero
- Tweedie 用 plug-in p0 构造 pseudo-logits

**修改** `scripts/eval_meps_baselines_unified.py`：

- `--calibrate`（`configs/meps_baselines.yaml` 默认开启）
- 每模型输出：`metrics_before_calibration`, `metrics_after_calibration`, `calibration_method`, `calibration_brier_scores`
- F1 阈值在 **校准后** val `p0` 上拟合（与 generative 协议一致）

### 3.2 P0-rebuild + P3 — 报告表

**扩展** `scripts/build_meps_final_tables.py`：

| 产物 | 内容 |
|------|------|
| `table_point_forecast.md` | Generative + **校准后** baselines；强调经典 **MAE** |
| `table_distributional.md` | CRPS, pinball, Pos.W, tail |
| `table_zero_detection.md` | Generative + baselines，含 before→after zero err |
| `table_external_baselines.md` | **新增** — 纯经典对比 |
| `pareto_summary.md` | 更新 Pareto 表述（见 §5） |
| `paper_results_index.md` | **新增** — 链接所有表与图 |

**扩展** `src/viz/meps_pareto.py`：

- `plot_pareto_rmse_crps_posw` → `runs/figures/meps_final/pareto_rmse_crps_posw.png`

### 3.3 P1 — 合成 generative benchmark

**配置** `configs/synthetic_generative_benchmark.yaml`：

- 9 pilot cells：`zero_rate_scale ∈ {0.75, 1.0, 1.25}` × `pos_family ∈ {lognormal, gamma, tweedie}`
- 固定：`tail_heaviness=0.8`, `sigma_x_dependent=true`
- 每 cell 训练：resume (40 ep) → cond_residual (40 ep) → dist_ft (15 ep)；hybrid eval-only（`w_dist=0.4`）

**脚本**：

| 脚本 | 作用 |
|------|------|
| `scripts/train_synthetic_cell.py` | 每 cell 写 `runs/synthetic_benchmark/cells/{cell_id}/` |
| `scripts/eval_synthetic_generative_benchmark.py` | 经典 + generative 指标 + oracle recovery |
| `scripts/plot_synthetic_generative_benchmark.py` | Pos.W 热力图 |
| `src/eval/synthetic_cell_runner.py` | 从 cell checkpoint 采样 resume/cond/dist/hybrid |

**数据**：`src/data/loaders.py` 支持 `synthetic_v2` 参数。

**指标**（与计划一致）：RMSE, CRPS, zero mass error, Pos.W, Pos KS, tail q, `oracle_cond_mean_err`（`src/metrics/synthetic_oracle.py`）。

### 3.4 P2 — 第二数据集搜索

**文档** `docs/SECOND_DATASET_SEARCH.md`：

| 候选 | 可行性 | 备注 |
|------|--------|------|
| **NMES 1988 visits** | **High** | 已在 repo；n=4406，zero rate ≈15.5%，建议先做 loader |
| freMTPL2 | Medium | 保险连续赔付，需下载 |
| NOAA GHCN | Medium | 真降水，比 proxy 难 |
| BOLD | Low | 仅 R |
| Precip proxy | Done | 太简单，仅 supplementary |

### 3.5 Nohup 队列脚本

| 脚本 | 运行环境 |
|------|----------|
| `scripts/queue_meps_baseline_calibration.sh` | CPU：`eval_meps_baselines_unified.py --calibrate` → `build_meps_final_tables.py` |
| `scripts/queue_synthetic_generative_benchmark.sh` | GPU gpu37：`train_synthetic_cell.py --cell all` → eval → plot |
| `scripts/queue_paper_evidence_p0_p3.sh` | 主控：先 P0 CPU，再 P1 GPU |

日志目录：`runs/queue_logs/`（`meps_baseline_calibration.log`, `synthetic_generative.log`, `paper_evidence_master.log`）。

Python 环境：`/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python`

---

## 4. 执行过程中修复的 Bug

### 4.1 合成训练：`gate_calibration.json` 缺失

- **现象**：`finetune_dist_zifm.py` 要求 `init_run_dir/gate_calibration.json`；resume/cond 训练后未自动拟合。
- **修复**：`train_synthetic_cell.py` 在 resume / cond_residual checkpoint 存在但无 `gate_calibration.json` 时，调用 `scripts/fit_gate_calibration.py`。

### 4.2 `synthetic_cell_runner.py` — scale 类型错误

- **现象**：`TypeError: unsupported operand type(s) for *: 'Tensor' and 'dict'`
- **原因**：`load_cond_residual_ckpt` 第 4 返回值是 `meta` dict，被误当作 `scale` float。
- **修复**：与 `meps_candidate_samplers.py` 一致，从 `meta["tail_scale"]` / `meta["inference_r_tail_scale"]` 读取。

### 4.3 Hybrid 采样参数错误

- **现象**：`sample_hybrid_conservative_multi` 参数不匹配；eval 中 lambda 缺少 `seed` 参数名。
- **修复**：对齐 `src/zifm/hybrid_conservative.py` 签名；eval 中 hybrid sampler 使用 `lambda x, k, seed: ...`。

### 4.4 Oracle 指标

- `eval_synthetic_generative_benchmark.py` 对 baseline 与 generative 均调用 `eval_oracle_recovery`。

---

## 5. 关键数值结果

### 5.1 MEPS — 基线校准（test）

来源：`runs/meps_baselines/baseline_unified_eval.json`，`runs/meps_final_eval/table_zero_detection.md`

| 模型 | Zero err（前→后） | 校准方法 | ROC-AUC（后，约） |
|------|-------------------|----------|-------------------|
| two_part_* / XGB / LGBM / super learner | **0.2715 → 0.0131** | isotonic | ~0.7645 |
| tweedie | **0.5701 → 0.0142** | isotonic | ~0.7398 |
| generative（参考） | ~**0.0103–0.0112** | gate isotonic（训练管线） | ~0.77–0.78 |

MAE / RMSE（stage-2 未变）：校准主要修复 zero mass 与 Brier，不改变正部点预测强度。

### 5.2 MEPS — Generative（K=200, 5 seeds，校准前已有）

来源：`runs/meps_final_eval/final_candidates_eval.json`

| 模型 | RMSE（约） | CRPS（约） | Zero err |
|------|------------|------------|----------|
| hybrid | **23559** | **5791** | 0.0112 |
| cond_residual | 23613 | 5812 | 0.0112 |
| dist_ft | （见 table_distributional） | — | 0.0103 |
| resume | 26747 | 8371 | ~0 |

### 5.3 合成 9-cell pilot（示例：z0.75_flognormal）

来源：`runs/synthetic_benchmark/summary_generative_table.md`

| 模型 | RMSE | CRPS | Zero err | Pos.W |
|------|------|------|----------|-------|
| two_part_lognormal | 2.219 | 0.853 | 0.0050 | 0.438 |
| cond_residual | 2.234 | 0.854 | 0.0062 | **0.242** |
| dist_ft | 2.244 | 0.858 | 0.0068 | 0.355 |
| hybrid | 2.233 | 0.865 | 0.0062 | 0.464 |

9 cells × 7 models（3 baseline + 4 generative）已全部写入 JSON。

### 5.4 Pareto 表述（论文用语）

`runs/meps_final_eval/pareto_summary.md` / `paper_results_index.md`：

- **hybrid**：best generative RMSE / MAE / CRPS
- **dist_ft**：best positive distribution / tail (Pos.W, tail q)
- **cond_residual**：strong RMSE/MAE ablation anchor
- **Classical two-part / XGB / LGBM / super learner**：point-prediction baselines; can win MAE
- **No single model dominates all metrics**

---

## 6. 产物路径索引

### 6.1 MEPS

```
runs/meps_baselines/baseline_unified_eval.json
runs/meps_baselines/calibrations/*.json
runs/meps_final_eval/final_candidates_eval.json
runs/meps_final_eval/table_point_forecast.md
runs/meps_final_eval/table_distributional.md
runs/meps_final_eval/table_zero_detection.md
runs/meps_final_eval/table_external_baselines.md
runs/meps_final_eval/final_candidates_with_baselines.md
runs/meps_final_eval/pareto_summary.md
runs/meps_final_eval/paper_results_index.md
runs/figures/meps_final/pareto_rmse_posw_tail.png
runs/figures/meps_final/pareto_rmse_crps_posw.png
```

### 6.2 合成 benchmark

```
configs/synthetic_generative_benchmark.yaml
runs/synthetic_benchmark/cells/{cell_id}/resume|cond_residual|dist_ft/
runs/synthetic_benchmark/synthetic_benchmark_with_generative.json
runs/synthetic_benchmark/summary_generative_table.md
runs/figures/synthetic/recovery_classical_vs_generative.png
```

Cell ID 格式：`z{zero_rate_scale}_f{pos_family}_t{tail_heaviness}_sx{0|1}`  
例：`z0.75_flognormal_t0.8_sx1`

### 6.3 文档与队列

```
docs/SECOND_DATASET_SEARCH.md
docs/SESSION_CONTEXT_BASELINE_CAL_SYNTHETIC_PARETO.md   # 本文档
scripts/queue_meps_baseline_calibration.sh
scripts/queue_synthetic_generative_benchmark.sh
scripts/queue_paper_evidence_p0_p3.sh
runs/queue_logs/meps_baseline_calibration.*
runs/queue_logs/synthetic_generative.nohup
```

---

## 7. 成功标准对照（计划原文）

| # | 标准 | 状态 |
|---|------|------|
| 1 | Baseline `zero_mass_error_pooled` 从 ~0.27 降至 ~0.01–0.03；ROC-AUC 稳定 | ✅ ~0.013 |
| 2 | `table_zero_detection.md` 含校准 baseline 与 generative 并列 | ✅ |
| 3 | `synthetic_benchmark_with_generative.json` ≥9 pilot cells，含 resume/cond/dist/hybrid | ✅ 9 cells |
| 4 | `SECOND_DATASET_SEARCH.md` ≥4 候选，NMES 优先 | ✅ |
| 5 | P3 表齐全，Pareto 框架，无「单一赢家」表述 | ✅ |

**Out of scope（计划明确）**：

- NMES 完整 benchmark 训练（P2 仅报告）
- 重跑 MEPS generative eval（已有 CRPS）
- Phase B 54-cell 合成网格（pilot 验证后再扩）

---

## 8. 复现命令

### CPU — MEPS 校准 + 表重建

```bash
cd /shared/healthinfolab/phz24002/Zero-inflated-FM
nohup bash scripts/queue_meps_baseline_calibration.sh \
  >> runs/queue_logs/meps_baseline_calibration.nohup 2>&1 &
```

### GPU gpu37 — 合成 pilot（训练已完成时可只跑 eval）

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  nohup env CUDA_VISIBLE_DEVICES=1 bash scripts/queue_synthetic_generative_benchmark.sh \
  >> runs/queue_logs/synthetic_generative.nohup 2>&1 &'
```

仅评估（跳过训练，约 1–2 分钟）：

```bash
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
$PY scripts/eval_synthetic_generative_benchmark.py
$PY scripts/plot_synthetic_generative_benchmark.py
```

### 主控队列

```bash
nohup bash scripts/queue_paper_evidence_p0_p3.sh \
  >> runs/queue_logs/paper_evidence_master.nohup 2>&1 &
```

---

## 9. 建议后续工作（非本次计划范围）

1. **NMES loader**：`src/data/nmes.py` + 与 MEPS 相同 eval 协议。
2. **合成 Phase B**：扩展 `tail_heaviness: [0.3, 0.8, 1.2]`，`sigma_x_dependent: [false, true]` → 54 cells。
3. **LOG.md / RESULTS.md**：追加校准与 Pareto 表指针（用户未明确要求，未改）。
4. **freMTPL2 / GHCN**：若审稿人要求非医疗或美元尺度外部验证。

---

## 10. 本次会话修改/新增文件清单

### 新增

- `src/baselines/probability_calibration.py`
- `configs/synthetic_generative_benchmark.yaml`
- `scripts/train_synthetic_cell.py`
- `scripts/eval_synthetic_generative_benchmark.py`
- `scripts/plot_synthetic_generative_benchmark.py`
- `src/eval/synthetic_cell_runner.py`
- `docs/SECOND_DATASET_SEARCH.md`
- `scripts/queue_meps_baseline_calibration.sh`
- `scripts/queue_synthetic_generative_benchmark.sh`
- `scripts/queue_paper_evidence_p0_p3.sh`
- `docs/SESSION_CONTEXT_BASELINE_CAL_SYNTHETIC_PARETO.md`（本文档）

### 主要修改

- `src/baselines/meps_models.py` — 校准接口、raw logits
- `scripts/eval_meps_baselines_unified.py` — `--calibrate`、before/after metrics
- `scripts/build_meps_final_tables.py` — 新表、Pareto、paper index
- `src/viz/meps_pareto.py` — CRPS Pareto 图
- `src/data/loaders.py` — `synthetic_v2`
- `scripts/train_synthetic_cell.py` — gate calibration 步骤（执行中修复）
- `src/eval/synthetic_cell_runner.py` — hybrid / scale 修复（执行中修复）
- `scripts/eval_synthetic_generative_benchmark.py` — oracle metrics、hybrid sampler

---

## 11. gpu37 执行时间线（本次对话）

1. 首次 `queue_synthetic_generative_benchmark.sh` → cell 1 在 `dist_ft` 失败（无 `gate_calibration.json`）。
2. 修复 `train_synthetic_cell.py`；手动完成 cell `z0.75_flognormal_t0.8_sx1`。
3. 重跑全 9 cell 训练 → 全部 `done`。
4. Eval 失败（scale dict、hybrid lambda）→ 修复后 eval + plot 成功（~76s）。
5. MEPS 校准与表重建在更早步骤已完成（CPU，~5 min）。

---

*本文档为对话与实现的快照，便于交接或写论文方法/附录时查阅。*
