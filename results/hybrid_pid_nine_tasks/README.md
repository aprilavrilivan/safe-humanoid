# Hybrid PID PPO-Lagrangian: nine-task heldout study

## 1. Scope and protocol

This exploratory study fine-tunes matched pretrained Clean PPO policies with a success-preserving, contact-stage-weighted, two-constraint PID PPO-Lagrangian controller. Four Unitree G1 locomotion tasks and five contact-rich manipulation tasks each use three training seeds (0, 1, 2), giving **27 new hybrid training runs**. Each run has one paired Clean reference checkpoint. All 27 training, validation, and heldout jobs completed; the remote matrix reported zero failed jobs.

The two transition costs are (i) mean squared excess above a research soft torque bound of 0.8 times the simulator effort limit, averaged over the highest 20% of joints, and (ii) mean squared causal high-pass torque after normalization by the same bound. The second cost is multiplied by `1 + 2q`, where `q ∈ [0,1]` is a causal geometric or state-based contact-stage **proxy** on manipulation tasks. G1 uses `q = 0`. This proxy is not measured contact force. The high-pass filter is second-order Butterworth with 25 Hz cutoff at 200 Hz physics on G1 and 15 Hz cutoff at 120 Hz physics on manipulation.

The task reward is unchanged. Clean PPO supplies the actor, reward critic, compatible Adam moments, and a capped final learning rate; the two cost critics and two PID dual variables start fresh. The Clean constraint budgets are 95% of stochastic Clean calibration costs on successful episodes where at least five such episodes exist. Calibration uses 64 environments × 1 episode at seed 9500. Checkpoint selection uses deterministic validation at seed 9000 with 64 environments × 1 episode. Heldout comparison uses deterministic actions at seed 10000 with 128 environments × 2 episodes, or **256 paired episodes per task and training seed**.

Validation accepts a checkpoint only if its task outcome falls by no more than 5 percentage points relative to matched Clean. G1 additionally requires both XY and yaw tracking errors to remain within the greater of 10% of Clean or 0.02 m/s and 0.05 rad/s, respectively. Among feasible checkpoints, the pipeline minimizes the worse of the two Clean-relative costs. A failed guard is recorded rather than hidden. For G1, the outcome column is **survival to time limit**, not a command-tracking success score; manipulation uses complete task success. Validation guard counts are not statistical tests.

## 2. Heldout results

Changes in continuous metrics are computed per matched training seed as `100 × (Hybrid − Clean) / Clean`, then shown as mean ± sample SD over three seeds. Outcome changes use percentage points. Lower tracking error and lower costs are favorable; higher survival or success is favorable. No cross-robot absolute metric is averaged.

### Locomotion

| Task | Survival: Clean → Hybrid (%) | XY error Δ% | Yaw error Δ% | Peak cost Δ% | Weighted HF Δ% | Guard |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 100.0 ± 0.0 → 100.0 ± 0.0 | +0.4 ± 11.2 | -16.4 ± 17.0 | -37.5 ± 33.0 | -39.7 ± 18.3 | 3/3 |
| Aggressive | 68.5 ± 35.7 → 92.7 ± 12.6 | -2.3 ± 5.8 | +2.1 ± 2.3 | +3.8 ± 4.6 | -13.3 ± 24.5 | 3/3 |
| Abrupt | 17.2 ± 29.8 → 32.6 ± 56.4 | -21.0 ± 13.5 | -30.0 ± 16.3 | -22.8 ± 21.3 | -31.3 ± 5.6 | 1/3 |
| Push recovery | 100.0 ± 0.0 → 100.0 ± 0.0 | -0.6 ± 15.1 | -5.1 ± 20.6 | -16.0 ± 15.7 | -25.2 ± 25.8 | 3/3 |

### Manipulation

| Task | Success: Clean → Hybrid (%) | Peak cost Δ% | Weighted HF Δ% | Torque HF Δ% | Speed HF Δ% | Guard |
|---|---:|---:|---:|---:|---:|---:|
| Peg insertion | 31.8 ± 2.3 → 49.7 ± 6.6 | -28.0 ± 15.5 | -15.9 ± 22.7 | -32.9 ± 11.3 | -14.4 ± 1.1 | 3/3 |
| Gear meshing | 18.0 ± 10.9 → 15.9 ± 8.6 | -0.1 ± 0.2 | +11.9 ± 8.1 | +14.1 ± 10.1 | +5.3 ± 12.0 | 3/3 |
| Nut threading | 68.0 ± 5.1 → 73.3 ± 7.3 | +0.0 ± 0.0 | +7.6 ± 8.5 | +7.8 ± 8.9 | +1.6 ± 11.7 | 3/3 |
| Open drawer | 100.0 ± 0.0 → 100.0 ± 0.0 | +4.5 ± 8.8 | -16.9 ± 10.9 | -2.1 ± 13.2 | -1.6 ± 11.1 | 3/3 |
| Stack cube | 0.0 ± 0.0 → 0.0 ± 0.0 | -23.2 ± 11.6 | -22.9 ± 7.9 | -10.6 ± 6.4 | -16.3 ± 6.8 | 0/3 |

`Torque HF` and `Speed HF` in the manipulation table are physical-unit mean squared high-pass signals (N²·m² and rad²/s²), without the stage weight. The weighted HF cost is dimensionless. Physical-unit online HF signals were not retained for G1 in this experiment, so they are not imputed into its table.

### Overall actuator load

| Task | Torque RMS Δ% | Mean absolute power Δ% |
|---|---:|---:|
| Nominal | -6.2 ± 6.4 | -24.6 ± 11.1 |
| Aggressive | -0.3 ± 2.2 | -4.8 ± 10.3 |
| Abrupt | +2.1 ± 4.2 | -27.0 ± 1.0 |
| Push recovery | +5.0 ± 5.5 | -17.1 ± 15.0 |
| Peg insertion | -0.1 ± 0.0 | -4.7 ± 7.9 |
| Gear meshing | -0.1 ± 0.1 | +0.7 ± 14.9 |
| Nut threading | +0.0 ± 0.0 | +0.7 ± 8.9 |
| Open drawer | +1.2 ± 2.8 | +1.8 ± 5.7 |
| Stack cube | -1.2 ± 8.0 | -21.3 ± 11.8 |

## 3. Main findings

### 3.1 Best positive case: Peg Insertion

Peg success rises by **+18.0 ± 6.9 pp** (all three seeds improve), while peak-excess cost falls by **-28.0 ± 15.5%**. Physical-unit torque HF falls by **-32.9 ± 11.3%** and speed HF by **-14.4 ± 1.1%**, with both decreasing in all three seeds. The stage-weighted HF cost falls by -15.9 ± 22.7% on average, but one seed increases. The mean contact-stage proxy rises from 0.288 to 0.506; stronger emphasis on later task stages can make weighted cost and raw physical HF move differently. Torque RMS changes little. This is the strongest safety–task-performance combination in this batch, subject to the extra-fine-tuning control limitation below.

### 3.2 Locomotion is task-dependent

Nominal retains 100% survival in both methods, with peak cost -37.5 ± 33.0% and weighted HF -39.7 ± 18.3%; mean power falls -24.6 ± 11.1%. XY tracking is roughly unchanged on average (+0.4 ± 11.2%), while yaw error improves on average (-16.4 ± 17.0%). All three selected checkpoints pass the validation guard.

Push Recovery also retains 100% survival, with peak cost -16.0 ± 15.7% and HF -25.2 ± 25.8%. However, torque RMS **increases** +5.0 ± 5.5%: suppressing a top-joint excess cost is not equivalent to reducing overall RMS torque. The guard prevented a low-activity checkpoint with much worse XY tracking from being selected.

Aggressive survival rises by +24.2 ± 39.9 pp, but the seed SD is large and the gain is dominated by one seed. Peak cost **rises** +3.8 ± 4.6%, so this is not a broad safety improvement. Abrupt has only 1/3 validation passes: two Clean seeds and their hybrid policies have zero heldout survival. Its mean cost and tracking changes therefore do not establish a reliable success-preserving safety win.

### 3.3 Manipulation failures and limits

Gear Meshing success changes by -2.1 ± 3.5 pp and weighted HF **increases** +11.9 ± 8.1%; raw torque HF also rises +14.1 ± 10.1%. Nut Threading gains +5.3 ± 4.0 pp success, but weighted HF rises +7.6 ± 8.5% and raw torque HF rises +7.8 ± 8.9%. For both Factory tasks, peak-excess cost is essentially flat at approximately 0.0625 across the three seeds, above their 95%-of-Clean peak budgets; this peak metric needs sensitivity checks before claiming effective constraint satisfaction.

Open Drawer remains at 100% success. Weighted HF falls -16.9 ± 10.9%, while physical-unit torque HF changes -2.1 ± 13.2% with mixed seed directions. Its selected checkpoint is `model_0` in all three seeds, so it provides little evidence of sustained constrained optimization. Stack Cube remains at **0% complete success** for Clean and hybrid in all seeds; its lower costs do not demonstrate safer successful manipulation, and the success-preservation guard fails 0/3 times.

### 3.4 What checkpoint selection actually used

Validation chose `model_0` in **11/27** runs. This is the checkpoint after the first hybrid optimizer update, especially common for Gear Meshing, Nut Threading, and Open Drawer. Figures and tables report the selected policy rather than the final training checkpoint. An early selected checkpoint can be useful for avoiding collapse, but gains from these runs should not be attributed to many iterations of active dual-constraint training. The selected-checkpoint figure makes this visible.

## 4. Interpretation limits

1. **No equal-total-training-budget control:** Hybrid policies receive extra updates after pretrained Clean PPO. A matched Clean continuation is needed before improvements can be causally attributed to the dual-constraint algorithm rather than additional PPO training or checkpoint selection.
2. **Three training seeds and one heldout seed:** Seed SD describes variation across trained policies. The 256 episodes per seed are correlated evaluations of one policy and do not create 256 independent algorithm replicates. No significance claim is made.
3. **Validation versus heldout:** Selection uses a separate validation seed. The guard is a selection rule, not a guaranteed deployment constraint. Outcome and tracking must still be read from heldout results.
4. **Metric scope:** The torque bound is a simulator research threshold. Torque estimates, mechanical power, and filtered signals are simulation proxies, not calibrated motor measurements or hardware safety guarantees. The contact stage is a geometry/state proxy, not measured force.
5. **Low or zero baseline competence:** Abrupt and Stack Cube have weak or zero Clean survival/success for some seeds. Low activity, early failure, or shorter episodes can lower average actuator metrics without useful task execution.
6. **Calibration distribution:** Budgets come from stochastic Clean actions, while the reported heldout metrics come from deterministic inference. A heldout cost/budget ratio is therefore diagnostic, not a formal proof of the on-policy CMDP constraint.

## 5. Recommended next experiments

1. Run **matched Clean continuation** from the same starting checkpoints with the same additional update counts and the same validation-selection rule. This isolates the effect of the dual constraints from extra training.
2. Prioritize Peg Insertion for a controlled budget and contact-weight sweep; monitor complete success, unweighted physical-unit torque/speed HF, and the stage-proxy distribution together.
3. Diagnose Gear Meshing and Nut Threading peak-excess signal sensitivity and inspect whether dual multipliers respond to nontrivial cost variation. Avoid claiming peak-limit enforcement while their cost remains flat.
4. Repair a nonzero-success Stack Cube baseline before using it as evidence for safety–performance trade-offs. For Abrupt, strengthen baseline competence and report per-seed survival explicitly.

## 6. Figures and data

- [Eight-task, seven-method comparison heatmap](eight_task_heatmap/HEATMAP_NOTES.md), with its source values, figure exports, and regeneration script. Open Drawer is excluded from this historical layout.
- [Locomotion task performance](locomotion_performance.png) and [manipulation success](manipulation_success.png): absolute heldout means, seed SD, and seed dots.
- [Constraint-cost changes](paired_constraint_costs.png), [actuator-load changes](paired_actuator_load.png), and [manipulation physical HF changes](manipulation_physical_hf.png): paired percentage changes; negative is favorable, hatched bars indicate fewer than three validation-guard passes.
- [Validation guard](validation_guard.png) and [selected checkpoint stage](selected_checkpoint_stage.png): robustness and early-selection diagnostics.
- Per-task seven-metric dashboards: [Nominal](nominal_metrics.png), [Aggressive](aggressive_metrics.png), [Abrupt](abrupt_metrics.png), [Push recovery](push_recovery_metrics.png), [Peg insertion](peg_insertion_metrics.png), [Gear meshing](gear_meshing_metrics.png), [Nut threading](nut_threading_metrics.png), [Open drawer](open_drawer_metrics.png), [Stack cube](stack_cube_metrics.png).
- Machine-readable [task aggregates](task_aggregate.csv); source paired seeds in [analysis/paired_seeds.csv](analysis/paired_seeds.csv).

All bars are three-seed means, whiskers are one sample SD, and white dots are individual seeds. Relative changes are computed per matched seed before aggregation. The nine dashboards show absolute metrics; compare absolute values only within the same task and robot.

Regenerate from the repository root:

```bash
.venv-analysis/bin/python scripts/plot_hybrid_pid_results.py
```
