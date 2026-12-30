# Manipulation Safety Methods: Completed Matrix

## 1. Experiment scope

This report compares six safety mechanisms on four contact-rich manipulation tasks:

1. **Clean PPO** — unconstrained baseline.
2. **TD Reward** — transition-local load cost added as a reward penalty.
3. **FD Reward** — causal high-frequency torque cost added as a reward penalty.
4. **PPO-Lag Load** — PPO-Lagrangian constrained by transition-local actuator load.
5. **PPO-Lag HF** — PPO-Lagrangian constrained by causal high-frequency torque cost.
6. **Projection** — runtime action projection applied to the selected Clean PPO policy.

The final comparison contains four tasks × six methods × three training seeds = 72 held-out records. The newly completed run trained 36 policies (TD Reward, FD Reward, and PPO-Lag Load), evaluated Projection without retraining, and reused the earlier PPO-Lag HF policies. All final evaluations use seed 10000 with 128 environments and two episodes per environment.

The Clean PPO rows shared by the two source exports match exactly for every task, seed, and common metric. This verifies that the PPO-Lag HF rows use the same Clean checkpoints and held-out evaluation protocol. The older PPO-Lag HF export predates the physical-unit Torque-HF and Speed-HF fields, so this report uses the normalized HF cost that is available for all six methods rather than fabricating missing values.

## 2. How to read the results

- **Success rate:** complete task success; higher is better.
- **Episode return:** task reward; higher is better but only comparable within the same task.
- **Normalized HF cost:** normalized energy of the causal high-pass torque signal; lower is better.
- **Torque RMS:** overall simulated actuator torque magnitude; lower generally means less actuator loading.
- **Mean absolute power:** mean absolute simulated mechanical power; lower generally means less energetic and thermal load.

Bars show the mean across three training seeds, dots show individual seeds, and error bars show one sample standard deviation. Changes from Clean PPO are computed per matching seed before aggregation. Success uses percentage-point changes; continuous metrics use relative percentage changes. These are effect sizes, not statistical-significance claims.

## 3. Quantitative results

| Task | Method | Success (%) | Δ success (pp) | Δ HF cost (%) | Δ torque RMS (%) | Δ power (%) |
|---|---|---:|---:|---:|---:|---:|
| Peg insertion | Clean PPO | 31.8 ± 2.3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0.0 ± 0.0 |
|  | TD Reward | 47.7 ± 28.9 | 15.9 ± 30.9 | -3.9 ± 11.7 | -0.02 ± 0.07 | -1.7 ± 7.6 |
|  | FD Reward | 1.3 ± 2.3 | -30.5 ± 3.9 | 3.9 ± 38.1 | 0.31 ± 0.09 | 5.1 ± 16.9 |
|  | PPO-Lag Load | 34.6 ± 5.8 | 2.9 ± 7.6 | -9.5 ± 10.8 | -0.00 ± 0.03 | -4.4 ± 5.1 |
|  | PPO-Lag HF | 6.9 ± 11.3 | -24.9 ± 9.0 | 28.5 ± 36.8 | 0.15 ± 0.02 | 54.9 ± 65.4 |
|  | Projection | 33.9 ± 5.2 | 2.1 ± 3.1 | -0.7 ± 5.1 | 0.00 ± 0.02 | 0.6 ± 2.9 |
| Gear meshing | Clean PPO | 18.0 ± 10.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0.0 ± 0.0 |
|  | TD Reward | 25.0 ± 8.1 | 7.0 ± 2.9 | 3.6 ± 15.9 | -0.01 ± 0.02 | -7.6 ± 16.0 |
|  | FD Reward | 0.0 ± 0.0 | -18.0 ± 10.9 | -57.8 ± 19.7 | -0.01 ± 0.01 | -68.5 ± 7.4 |
|  | PPO-Lag Load | 32.0 ± 6.0 | 14.1 ± 16.2 | 20.2 ± 61.0 | -0.01 ± 0.02 | 17.5 ± 20.0 |
|  | PPO-Lag HF | 0.0 ± 0.0 | -18.0 ± 10.9 | -88.9 ± 16.3 | -0.02 ± 0.02 | -73.6 ± 6.3 |
|  | Projection | 16.4 ± 9.7 | -1.6 ± 1.4 | 6.2 ± 6.5 | 0.00 ± 0.00 | 3.5 ± 3.8 |
| Nut threading | Clean PPO | 68.0 ± 5.1 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0.0 ± 0.0 |
|  | TD Reward | 85.4 ± 5.2 | 17.4 ± 7.8 | 51.1 ± 95.4 | -0.00 ± 0.01 | 5.3 ± 33.0 |
|  | FD Reward | 74.0 ± 3.4 | 6.0 ± 8.5 | -69.7 ± 14.8 | -0.01 ± 0.01 | -12.9 ± 29.4 |
|  | PPO-Lag Load | 70.3 ± 6.3 | 2.3 ± 5.7 | 11.7 ± 47.6 | -0.00 ± 0.01 | 12.6 ± 33.5 |
|  | PPO-Lag HF | 63.8 ± 8.2 | -4.2 ± 3.3 | -87.8 ± 7.7 | -0.01 ± 0.01 | -35.9 ± 18.0 |
|  | Projection | 67.3 ± 5.7 | -0.7 ± 1.8 | 0.6 ± 1.0 | -0.00 ± 0.00 | 2.1 ± 3.2 |
| Stack cube | Clean PPO | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0.0 ± 0.0 |
|  | TD Reward | 0.0 ± 0.0 | 0.0 ± 0.0 | -99.7 ± 0.4 | -62.48 ± 6.62 | -96.3 ± 1.8 |
|  | FD Reward | 0.0 ± 0.0 | 0.0 ± 0.0 | -97.5 ± 1.6 | -37.22 ± 4.78 | -55.2 ± 41.7 |
|  | PPO-Lag Load | 0.0 ± 0.0 | 0.0 ± 0.0 | -72.2 ± 25.7 | -28.94 ± 6.98 | -36.5 ± 15.2 |
|  | PPO-Lag HF | 0.0 ± 0.0 | 0.0 ± 0.0 | -14.2 ± 7.9 | -21.19 ± 14.81 | -11.0 ± 17.4 |
|  | Projection | 0.0 ± 0.0 | 0.0 ± 0.0 | -61.6 ± 8.5 | 0.13 ± 15.39 | 2.8 ± 32.6 |

For success, positive deltas are improvements. For HF cost, torque RMS, and power, negative deltas are improvements.

## 4. Main findings

### 4.1 No single method dominates all tasks

The experiment does not support a universal winner. Time-domain reward shaping gives the highest mean success on all three Factory tasks, but its safety effects are inconsistent. Frequency-domain methods can strongly suppress HF behavior, yet on Peg Insertion and Gear Meshing they often do so by losing task competence rather than learning a smoother successful strategy.

### 4.2 TD Reward improves task performance, not consistently safety

- Peg success rises by 15.9 pp on average, but the seed-to-seed deviation is 30.9 pp.
- Gear success rises by 7.0 pp and Nut success rises by 17.4 pp.
- HF cost is nearly unchanged on Peg, slightly worse on Gear, and 51.1% worse on Nut.
- Factory-task torque RMS remains essentially unchanged.

TD Reward therefore behaves primarily as a useful optimization regularizer in this implementation. It should not be described as reliable actuator-safety improvement.

### 4.3 PPO-Lag Load improves success but does not enforce the intended load boundary

PPO-Lag Load raises mean success by 2.9 pp on Peg, 14.1 pp on Gear, and 2.3 pp on Nut. However, Factory-task torque RMS changes by less than 0.02%, and the held-out normalized load cost remains above its calibrated budget:

| Task | Held-out load cost / budget |
|---|---:|
| Peg insertion | 111.2 ± 0.0% |
| Gear meshing | 111.0 ± 0.0% |
| Nut threading | 111.1 ± 0.0% |
| Stack cube | 30.1 ± 16.9% |

The approximately 111% utilization on all three Factory tasks means the constraint is not being satisfied there. The success gains are real effect-size observations, but they cannot be credited to successful load suppression.

### 4.4 Frequency methods are strongly task-dependent

- **Nut Threading is the positive case.** FD Reward improves success by 6.0 pp while reducing HF cost by 69.7% and power by 12.9%. PPO-Lag HF reduces HF cost by 87.8% and power by 35.9% with a 4.2 pp success loss.
- **Gear Meshing is the task-avoidance case.** FD Reward and PPO-Lag HF both reach 0% success while reducing HF cost by 57.8% and 88.9%, respectively. Lower activity is not a useful safety gain when the task is no longer solved.
- **Peg Insertion remains unstable.** FD Reward reaches only 1.3% success and does not reduce HF cost. PPO-Lag HF reaches 6.9% success and increases HF cost. PPO-Lag Load is the most stable safety-oriented variant on Peg, roughly preserving success while modestly reducing HF cost and power.

### 4.5 Runtime projection is mostly inactive on the Factory policies

Projection changes Peg, Gear, and Nut success by only +2.1, −1.6, and −0.7 pp, respectively, while HF cost and power also remain close to Clean PPO. This suggests that the current projection bounds rarely alter Clean PPO actions on these tasks. On Stack Cube, projection cuts episode return sharply without producing any complete success, so its apparent HF reduction is not useful evidence of improved control.

### 4.6 Stack Cube is still not a valid algorithm-comparison benchmark

Every method has 0% complete held-out success. Large reductions in HF cost, torque, or power therefore mostly indicate low activity or failure to progress. Stack Cube should remain in the engineering report, but it should be excluded from claims about the relative safety-performance quality of the algorithms until Clean PPO has stable non-zero task completion.

## 5. Overall conclusion

For the currently solved tasks, the most promising result is **FD Reward on Nut Threading**, because it improves mean success while substantially reducing HF behavior. **TD Reward** is the strongest task-performance method overall, but not a reliable safety method. **PPO-Lag Load** provides a favorable success profile but currently fails to enforce its load constraint. **PPO-Lag HF** demonstrates that the HF signal is optimizable, but only Nut Threading achieves a meaningful success–HF trade-off. **Action Projection** is too weak on the Factory policies and too damaging on Stack Cube under the present bounds.

With only three training seeds, these conclusions should be described as consistent effect-size patterns rather than statistically significant results.

## 6. Recommended next steps

1. Keep Peg Insertion, Gear Meshing, and Nut Threading as the diagnostic set; repair the Stack Cube baseline separately.
2. Recalibrate or strengthen the PPO-Lag Load dual update until the held-out cost approaches or falls below its budget.
3. On Nut Threading, sweep FD Reward weight and PPO-Lag HF budget to obtain a success–HF Pareto curve.
4. On Peg and Gear, add progress-conditioned or contact-phase-aware HF costs so inactivity cannot satisfy the objective.
5. Log physical-unit Torque HF and Speed HF for future PPO-Lag HF evaluations so all six methods can be compared on the final paper metrics without relying only on normalized cost.
6. Tune projection bounds from observed action and action-rate distributions rather than using one fixed bound across tasks.

## 7. Figures

### Success overview

![Held-out success](success_rate_overview.png)

### Changes from Clean PPO

![Paired relative effects](relative_effects.png)

### Constraint utilization

![Constraint budget utilization](constraint_budget_utilization.png)

### Per-task dashboards

- [Peg Insertion](peg_insertion_metrics.png)
- [Gear Meshing](gear_meshing_metrics.png)
- [Nut Threading](nut_threading_metrics.png)
- [Stack Cube](stack_cube_metrics.png)

## 8. Reproduction

From the repository root:

```bash
.venv-analysis/bin/python scripts/plot_manipulation_completion_results.py
```

The script validates seed completeness and exact Clean-PPO agreement between the two exports before combining them. It then writes the figures, this report, and `combined_results.csv`.
