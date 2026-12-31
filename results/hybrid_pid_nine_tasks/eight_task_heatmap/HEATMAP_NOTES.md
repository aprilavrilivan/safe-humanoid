# Safe Humanoid heatmap: Hybrid PID PPO-Lagrangian

The updated figure retains the original eight task rows, six historical methods, three panels, and displayed historical scores. The new method is the rightmost column of each panel. Open Drawer is excluded because it was absent from the original eight-task comparison.

## Calculation

Each score is calculated within a training seed relative to that seed's matched Clean PPO evaluation. The plotted entry is the arithmetic mean ± sample standard deviation (`ddof=1`) of seeds 0, 1, and 2. Lower is better. The source values and each per-seed score are saved in [`safe_humanoid_heatmap_values.csv`](safe_humanoid_heatmap_values.csv).

| Panel | G1 locomotion score per seed | Manipulation score per seed |
|---|---|---|
| A. Task Performance | `50 × (XY error ratio + yaw error ratio)` | `100 × (1 − method success) / (1 − Clean success)` |
| B. Actuator Load | `50 × (torque RMS ratio + mean absolute power ratio)` | Same formula |
| C. High-Frequency Behavior | `50 × (offline 25–100 Hz torque spectral-power ratio + speed spectral-power ratio)` | `100 × unweighted causal mean_hf_cost ratio` |

The historical G1 cells come from [`experiment_results_composite_scores.csv`](../../locomotion_baselines/experiment_results_composite_scores.csv). The historical manipulation cells are recomputed from [`combined_results.csv`](../../manipulation_baselines/completion_v1_final/combined_results.csv); their displayed values reproduce the supplied heatmap to one decimal. Hybrid G1 performance and load use [`paired_seeds.csv`](../analysis/paired_seeds.csv). Hybrid manipulation HF uses `mean_hf_cost` in each selected heldout `summary.json` under the local `artifacts/remote_exports/hybrid_pid_nine_tasks_20261214/hybrid_pid_nine_tasks_v3_manip` directory. The new contact-stage-weighted HF cost is deliberately excluded because it is not the original panel C metric. For every manipulation task and seed, the new Clean summary's unweighted HF cost exactly equals the historical Clean value.

The [PNG](safe_humanoid_heatmap_hybrid_pid.png) and [PDF](safe_humanoid_heatmap_hybrid_pid.pdf) are the archived figure exports. Run `python results/hybrid_pid_nine_tasks/eight_task_heatmap/update_heatmap.py` from the repository root to regenerate them when the local heldout summaries are available.

## Interpretation limits

- Hybrid G1 panel C is **N/A**: the original 25–100 Hz offline torque and speed spectral-power measurements were not retained in the hybrid study. Its online contact HF cost uses a different calculation and is not substituted.
- Stack Cube has **0% complete success** for both Clean and Hybrid in all seeds. Its panel A score of 100 reflects unchanged failure rate; lower load and HF values cannot establish safer successful manipulation.
- Historical G1 methods used 20 heldout episodes per seed (4 environments × 5 episodes); Hybrid used 256 paired episodes per seed (128 × 2). All G1 scores use the same formula and matched-seed normalization, but their evaluation sample sizes differ.
- The Hybrid policies received extra fine-tuning. These comparisons do not isolate the effect of the PID constraints from additional PPO training or checkpoint selection.
