# Open Drawer 数据核查（用于 heatmap）

核查对象：用户提供的 `heatmap_open_drawer.png` 中 Open Drawer 行。以下数值来自本地实验结果；百分比变化均先按对应 seed 的 Clean PPO 计算，再对 3 个 seed 求均值和样本标准差（SD）。Clean PPO 的归一化指数为 100。成功率一栏列绝对成功率。

## 可从本地结果填入的数值

| 方法 | 成功率 | Actuator Load 指数 | High-Frequency Behavior 指数 | 数据口径 |
|---|---:|---:|---:|---|
| Clean PPO | 100.0 ± 0.0% | 100 | 100 | 对应方法的 Clean 基线 |
| PPO-Lag HF | 99.7 ± 0.5% | 不宜只用单一数值：Torque RMS +34.3 ± 22.5%，Power +26.7 ± 29.0% | **7.1 ± 4.2** | 旧实验的归一化在线 HF cost；指数 = 100 + 配对变化百分比 |
| Hybrid PID | 100.0 ± 0.0% | **101.5 ± 4.3** | **98.2 ± 12.1** | Load = Torque RMS 与 Power 的配对指数平均；HF = 未加接触阶段权重的物理量 Torque HF 与 Speed HF 配对指数平均 |

**关键口径问题：** PPO-Lag HF 的 7.1 使用旧实验的归一化在线 HF cost；Hybrid PID 的 98.2 使用物理量 Torque HF 与 Speed HF 的平均相对变化。它们不是同一测量量，不能在一张统一色标的 HF heatmap 中直接比较。如果需要统一 HF 列，必须为两种方法重新用相同信号、相同滤波器和相同聚合方式计算。Hybrid 自己的接触阶段加权在线 HF cost 相对其配对 Clean 为 **−16.9 ± 10.9%**，其指数为 **83.1 ± 10.9**；这个数也不能替代旧实验的 7.1。

PPO-Lag HF 的 Load 若沿用图中的“Torque RMS 指数与 Power 指数的均值”定义，均值为 **130.5**；图中标注的 SD N/A 合理，因为目前只有分别汇总的两项配对变化，不能把两项 SD 直接平均当作复合指数的 SD。若从本地逐 seed 结果重新计算，可获得该复合指数的 SD，应先统一图的计算脚本。

## Open Drawer 逐 seed 原始数据：Clean PPO 与 PPO-Lag HF

来源：`artifacts/remote_exports/manipulation-hf-matrix-v2-final-20261121/manipulation_hf_matrix_v2_20261120/results.csv`。`mean_hf_cost` 是该轮在线归一化 HF cost。

| 方法 | Seed | Success | Torque RMS | Mean absolute power | Mean HF cost |
|---|---:|---:|---:|---:|---:|
| Clean | 0 | 1.000000 | 36.558625 | 41.227235 | 0.079198 |
| Clean | 1 | 1.000000 | 27.074510 | 24.761439 | 0.033995 |
| Clean | 2 | 1.000000 | 29.074421 | 28.952614 | 0.040370 |
| PPO-Lag HF | 0 | 0.992188 | 39.642327 | 38.753214 | 0.003990 |
| PPO-Lag HF | 1 | 1.000000 | 39.358327 | 33.851413 | 0.001447 |
| PPO-Lag HF | 2 | 1.000000 | 43.377156 | 43.248728 | 0.004793 |

## Open Drawer 逐 seed 配对变化：Hybrid PID

来源：`artifacts/analysis/hybrid_pid_nine_tasks_20261214/paired_seeds.csv`。Hybrid 的 Clean 引用与上表的 Clean torque RMS / power 值一致。下表是相对各 seed Clean 的百分比变化；正值表示指标增加。

| Seed | Success Clean → Hybrid | Peak cost | Weighted HF cost | Torque RMS | Power | Physical Torque HF | Physical Speed HF |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 → 100% | −0.99% | −10.27% | −0.71% | −1.69% | −2.88% | −3.26% |
| 1 | 100 → 100% | +14.58% | −29.46% | +4.42% | +8.45% | −14.85% | −11.73% |
| 2 | 100 → 100% | −0.17% | −11.04% | −0.00% | −1.26% | +11.52% | +10.30% |

## 图中仍缺少的实验

本地 CSV 实验矩阵只列出上述方法的 Open Drawer 任务。未找到 Open Drawer 的 **TD Reward、FD Reward、TD Constraint（Load）、Action Projection** 对应三 seed 结果。图中的这些灰色 N/A 单元格应保留。HF Constraint 一列对应现有的 PPO-Lag HF 实验；Hybrid PID 另有独立实验记录。不要把缺失单元格用其他任务或其他指标补齐。

主要来源：

- `figs/manipulation_hf_v2_final/README.md`
- `figs/hybrid_pid_nine_tasks_final/README.md`
- `figs/hybrid_pid_nine_tasks_final/task_aggregate.csv`
- `artifacts/remote_exports/manipulation-hf-matrix-v2-final-20261121/manipulation_hf_matrix_v2_20261120/results.csv`
- `artifacts/analysis/hybrid_pid_nine_tasks_20261214/paired_seeds.csv`
