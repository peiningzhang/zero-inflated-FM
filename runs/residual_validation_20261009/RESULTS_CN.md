# 固定 CR 残差生成器验证：完成结果

日期：2026-10-09。MEPS、freMTPL2 均完成 validation seed 42 与 test 五个 sampling seeds；没有训练新 flow。

## 结论

MEPS 的 conditional flow 有额外收益，简单残差采样没有完全追平；freMTPL2 的完整分布条件评分收益大部分被简单模型追平，而且经验残差采样具有更好的 pooled 分布和 RMSE。结果支持一个 MEPS 上的有限正向发现，尚不支持凭现有 CR 主线全面重启强方法论文。

## 控制设置

三种方法共享已经训练的 gate、gate calibration、moment head、逆变换、checkpoint 的 residual scale 和 clamp(min=0) 正支持处理。Gaussian residual 参数和经验 residual 库只由训练集正样本拟合；不拟合 test，不用 validation 选择模型或参数。Flow 沿用 50-step Euler。K=200；test seeds 为 42/142/242/342/442。共用 gate uniforms 和 Gaussian source noise，经验残差通过 Phi(source) 做分位耦合。

完整协议在 `PROTOCOL.md`；运行脚本为 `run_residual_validation.py`。以下均为 test 五个采样 seeds 均值，越小越好。误差条属于固定模型的采样变化，不是训练变化。完整 mean/std 存于各数据集 `summary.json`。

## 全体条件预测：原始数值

| 数据集 | 正值生成器 | CRPS | Q90 pinball | Q95 pinball | Q99 pinball | RMSE | MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| MEPS | Flow | 5794.924 | 3906.714 | 3165.459 | 1702.298 | 23591.322 | 8796.515 |
| MEPS | Gaussian residual | 5827.080 | 3955.758 | 3256.930 | 1772.052 | 23903.637 | 9504.049 |
| MEPS | Empirical residual | 5819.314 | 3944.912 | 3222.353 | 1766.113 | 23913.294 | 9346.107 |
| freMTPL2 | Flow | 81.9464 | 73.9494 | 75.2347 | 59.4732 | 2127.254 | 148.898 |
| freMTPL2 | Gaussian residual | 82.0429 | 74.2081 | 75.6952 | 60.9857 | 2005.025 | 143.187 |
| freMTPL2 | Empirical residual | 82.0458 | 74.0754 | 75.3875 | 59.9502 | 2037.822 | 158.150 |

Flow 相对经验残差采样：

| 数据集 | CRPS 改善 | Q90 改善 | Q95 改善 | Q99 改善 | RMSE 改善 | MAE 改善 |
|---|---:|---:|---:|---:|---:|---:|
| MEPS | 0.42% | 0.97% | 1.77% | 3.61% | 1.35% | 5.88% |
| freMTPL2 | 0.12% | 0.17% | 0.20% | 0.80% | -4.39% | 5.85% |

Flow 相对 Gaussian residual 的 Q99 改善为 MEPS 3.94%、freMTPL2 2.48%。因此仅与 Gaussian 比较会把保险上的必要性看得更强；经验残差是更有区分力的对照。

## 正值分支与 pooled 分布

Positive-component score 绕过 gate，仅在真实正值 rows 上评估正值生成器。这与含零质量的全体条件分位数不同。

| 数据集 | 方法 | Positive-component CRPS | Positive-component Q99 pinball | Pooled positive W1 | Pooled tail-q error |
|---|---|---:|---:|---:|---:|
| MEPS | Flow | 6647.335 | 1871.400 | 614.936 | 1909.436 |
| MEPS | Gaussian | 6688.000 | 1955.247 | 1666.030 | 11148.702 |
| MEPS | Empirical | 6679.562 | 1953.696 | 1591.263 | 7405.887 |
| freMTPL2 | Flow | 1412.098 | 718.617 | 683.500 | 1957.600 |
| freMTPL2 | Gaussian | 1449.292 | 708.578 | 901.588 | 2277.290 |
| freMTPL2 | Empirical | 1428.210 | 716.543 | 538.799 | 692.603 |

- MEPS：flow 相对经验残差，positive-component Q99 改善 4.21%，pooled W1 改善 61.36%。收益确实超过共享 moment head 和简单 residual law。
- freMTPL2：flow 的 positive-component CRPS 改善 1.13%，但 positive-component Q99 差 0.29%。所以原先全体 Q99 的优势不能直接写成“正值极端尾部生成更好”。
- freMTPL2：经验残差的 pooled W1 538.8 优于 flow 683.5；tail error 692.6 优于 flow 1957.6。简单 train residual law 已能恢复较好的 pooled tail，不需要依赖 DFT 的解释。

## Validation 诊断

没有使用 validation 选择或调参。MEPS validation 上 flow 的 CRPS 小幅更好，但 Q95/Q99 并未一致优于经验残差，故本次 test 正向发现不能升级为稳定跨 split 优势。freMTPL2 的 validation/test 分开存档，不能比较跨 split RMSE 来推断模型好坏。

## 完成与正确性证据

- MEPS test n=3365，其中 positive n=2834；freMTPL2 test n=101702，其中 positive n=3761。
- 两数据集均有 5 个完整 test JSON、一个 validation JSON、对应的 row-score NPZ，以及完成的 summary。
- 本次 flow 与原生 CR sampler 的 16-row parity 检查：两数据集最大绝对样本差都是 0。
- 本次 flow 的 CRPS 和 Q90/Q95/Q99 五-seed 均值与历史 canonical JSON 一致。RMSE/MAE 最后几位受此次 float64 累积方式影响；不构成新模型结果。
- O(K log K) CRPS 与原 evaluator O(K squared) 公式在小样本上核对通过。
- 采样、评分和残差拟合均检查 finite；checkpoint 在完成前后 SHA256 不变。
- manifest 保存数据 split hash、checkpoint/config/calibration/source hash，结果为新目录独立产物。

## 研究决定

这次没有出现“简单 residual 全面追平”的极端负结果，但也没有得到跨两数据集、足以抵偿 flow 复杂度的强一致收益。更合适的判断是：MEPS 上存在条件高分位收益；保险数据上对 flow 的必要性证据弱。

因此建议暂不重新启动 DFT、Hybrid、TabCascade 或新数据集 campaign。若仍要争取方法论文，下一项最有决策价值的是一个强条件分布树模型对照（如 QRF），同时解释 MEPS 为什么需要 conditional residual shape。是否进行该额外工作需要新的研究决策；本次授权的验证已完成。

若目标是较强方法类主会，以此次证据仍建议降低本项目优先级；若目标是低成本实证短文，可以围绕“哪些条件下 flow 比经验残差值得用”收敛，但不要用多个局部赢家拼出总体优势。
