# Manipulation HF Safe-RL V2 Results

## 1. Experiment scope

This experiment compares two policies on five contact-rich manipulation tasks:

- **Clean PPO:** unconstrained PPO baseline.
- **PPO-Lag HF:** PPO-Lagrangian with the causal high-frequency torque cost as its constraint.

The five tasks are Peg Insertion, Gear Meshing, Nut Threading, Open Drawer, and Stack Cube. Each task-method pair contains three independently trained seeds, for 30 training runs in total. Checkpoints were selected on validation seed 9000. Clean-policy HF budgets were calibrated on seed 9500. Final numbers use held-out seed 10000 with 128 parallel environments and two episodes per environment.

Training budgets were matched between Clean PPO and PPO-Lag HF within every task. The three Factory tasks used 50 updates. Open Drawer used 400 updates, and Stack Cube used 600 updates.

## 2. Metric definitions

- **Success rate:** fraction of held-out episodes that completed the full task. Higher is better.
- **Episode return:** accumulated task reward. It is useful only within the same task because reward functions and episode lengths differ.
- **Normalized HF cost:** normalized energy in the high-pass component of simulated joint torque. A causal second-order Butterworth high-pass filter with a 15 Hz cutoff is evaluated at the 100 Hz physics rate. Lower is better.
- **Torque RMS:** root-mean-square simulated joint torque in N m. Lower generally indicates lower actuator loading.
- **Mean absolute power:** mean absolute simulated mechanical power in W. Lower generally indicates lower energetic and thermal load.

Bars show the mean over three training seeds. Dots show the individual seeds. Error bars show one sample standard deviation. Changes reported below are paired by training seed before aggregation. Success changes are percentage-point differences; continuous metrics use relative percentage changes.

## 3. Main quantitative results

| Task | Clean success | PPO-Lag HF success | Success change | HF cost change | Torque RMS change | Power change |
|---|---:|---:|---:|---:|---:|---:|
| Peg Insertion | 31.8 +/- 2.3% | 6.9 +/- 11.3% | -24.9 +/- 9.0 pp | +28.5 +/- 36.8% | +0.15 +/- 0.02% | +54.9 +/- 65.4% |
| Gear Meshing | 18.0 +/- 10.9% | 0.0 +/- 0.0% | -18.0 +/- 10.9 pp | -88.9 +/- 16.3% | -0.02 +/- 0.02% | -73.6 +/- 6.3% |
| Nut Threading | 68.0 +/- 5.1% | 63.8 +/- 8.2% | -4.2 +/- 3.3 pp | -87.8 +/- 7.7% | -0.01 +/- 0.01% | -35.9 +/- 18.0% |
| Open Drawer | 100.0 +/- 0.0% | 99.7 +/- 0.5% | -0.3 +/- 0.5 pp | -92.9 +/- 4.2% | +34.3 +/- 22.5% | +26.7 +/- 29.0% |
| Stack Cube | 0.0 +/- 0.0% | 0.0 +/- 0.0% | 0.0 +/- 0.0 pp | -14.2 +/- 7.9% | -21.2 +/- 14.8% | -11.0 +/- 17.4% |

Negative HF-cost, torque, and power changes are improvements. Positive success changes are improvements.

## 4. Task-level interpretation

### 4.1 Peg Insertion

Peg Insertion is the clearest failure of the current HF-constrained formulation. Mean success falls from 31.8% to 6.9%, while HF cost rises by 28.5% rather than falling. Mean power also increases, with substantial seed variation. The constrained policy therefore loses task performance without reliably satisfying the intended frequency objective.

Two of the three held-out PPO-Lag HF runs exceed the calibrated budget. The result suggests unstable constraint optimization or a mismatch between calibration conditions and the contact transients encountered by the learned insertion policy.

### 4.2 Gear Meshing

Gear Meshing shows strong HF and power suppression, but success collapses from 18.0% to 0%. Episode return falls by approximately 76%. The low actuator activity is therefore consistent with an overly conservative policy that avoids effective contact rather than a smooth successful meshing strategy.

This task should not be reported as a safety improvement. The lower HF cost is obtained together with complete task failure.

### 4.3 Nut Threading

Nut Threading provides the strongest positive result. HF cost falls by 87.8% and mean power falls by 35.9%, while success decreases by only 4.2 percentage points. All three HF seeds retain substantial success. Torque RMS is almost unchanged, showing that the learned change is primarily spectral and dynamic rather than a broad reduction in low-frequency torque magnitude.

This is the best current example of a useful performance-safety trade-off. A modest relaxation of the HF budget or dual update may recover the remaining success gap while preserving most of the HF reduction.

### 4.4 Open Drawer

Open Drawer preserves task performance: Clean PPO reaches 100% success and PPO-Lag HF reaches 99.7%. HF cost falls by 92.9%. However, torque RMS rises by 34.3% and mean absolute power rises by 26.7% on average.

The result demonstrates that lower high-frequency energy does not imply lower total actuator load. The constrained policy appears to replace faster oscillatory motion with larger low-frequency effort. This task motivates a joint HF-plus-load constraint rather than an HF-only objective.

### 4.5 Stack Cube

Neither method achieves a complete held-out stack. HF cost, torque RMS, and power are lower under PPO-Lag HF, but those reductions cannot establish a useful safety improvement because the baseline task is not solved. Training-time stage rewards or intermediate events such as reaching, grasping, and lifting must not be interpreted as complete stacking success.

Stack Cube should be removed from algorithm-level comparisons until Clean PPO has a non-zero and reasonably stable held-out completion rate.

## 5. HF budget behavior

The PPO-Lag HF held-out cost as a fraction of its calibrated budget is:

| Task | Held-out HF cost / budget |
|---|---:|
| Peg Insertion | 151.0% |
| Gear Meshing | 9.4% |
| Nut Threading | 12.0% |
| Open Drawer | 7.2% |
| Stack Cube | 87.4% |

The controller does not converge near a common active constraint boundary. Gear Meshing, Nut Threading, and Open Drawer are driven far below their budgets, while Peg Insertion violates its budget. This pattern is consistent with over-aggressive or poorly normalized dual updates. Being far below budget is not automatically beneficial because it may indicate excessive conservatism.

## 6. Overall conclusions

1. **The causal HF signal is optimizable.** PPO-Lag HF reduces normalized HF cost substantially in Gear Meshing, Nut Threading, and Open Drawer.
2. **HF suppression alone is not a complete safety objective.** Open Drawer has much lower HF cost but higher torque RMS and power.
3. **Constraint satisfaction can come from task avoidance.** Gear Meshing reaches zero success while producing very low HF cost and power.
4. **Nut Threading is the most promising task-method result.** It retains most task performance while strongly suppressing HF behavior and power.
5. **Peg Insertion remains unstable.** It loses success and does not reliably reduce HF cost.
6. **Stack Cube is not yet a valid safety benchmark.** The Clean PPO baseline must first solve the complete held-out task.

These observations are effect-size and consistency statements, not claims of statistical significance. Three training seeds are insufficient for a strong significance claim.

## 7. Recommended next experiment

The next experiment should be a focused diagnostic study rather than another full five-task matrix:

1. Use Nut Threading, Open Drawer, and Peg Insertion as representative tasks.
2. Sweep the budget multiplier, for example 0.9, 1.0, 1.2, and 1.5 times the calibrated Clean PPO HF cost.
3. Cap or slow the Lagrange multiplier update to prevent severe over-suppression.
4. Add an independent load constraint for Open Drawer so HF suppression cannot increase torque RMS and power without penalty.
5. Report the success-HF Pareto frontier rather than selecting one budget before seeing the trade-off.
6. Repair Stack Cube Clean PPO until complete held-out success is non-zero before applying any safety constraint.

## 8. Figures

### Aggregate overview

![Aggregate manipulation results](manipulation_overview.png)

### Performance-HF trade-off

![Performance and HF trade-off](performance_hf_tradeoff.png)

### HF budget utilization

![HF budget utilization](hf_budget_utilization.png)

### Task dashboards

- [Peg Insertion](peg_insertion_metrics.png)
- [Gear Meshing](gear_meshing_metrics.png)
- [Nut Threading](nut_threading_metrics.png)
- [Open Drawer](open_drawer_metrics.png)
- [Stack Cube](stack_cube_metrics.png)

## 9. Reproduction

From the repository root:

```bash
.venv-analysis/bin/python scripts/plot_manipulation_hf_v2_results.py
```

The script reads the final held-out `results.csv` export and writes eight PNG files into this directory. It does not use training-time success counters or validation results in the plots.
