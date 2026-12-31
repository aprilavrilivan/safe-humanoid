# Methods and result index

This is the entry point for the retained comparison: Clean PPO, five baseline
methods, and Hybrid PID PPO-Lagrangian. The five baselines are the methods in
the [locomotion comparison table](locomotion_baselines/experiment_results.tex).
They share implementation components; they are not seven unrelated PPO forks.

| Method ID | Role | Implementation and configuration |
| --- | --- | --- |
| `clean_ppo` | Reference | Upstream RSL-RL PPO, `scripts/train.py`, `scripts/manipulation/train_ppo.py` |
| `td_reward` | Baseline | `reward_profiles.py`, `configs/experiments/velocity_transition_time_reward.yaml` |
| `fd_reward` | Baseline | `reward_profiles.py`, `configs/experiments/velocity_reward_ppo.yaml` |
| `td_constraint` | Baseline | `algorithms/rsl_rl/ppo_lagrangian.py`, `configs/experiments/velocity_time_safe_rl.yaml` |
| `hf_constraint` | Baseline | Same PPO-Lagrangian engine, `configs/experiments/velocity_hf_safe_rl.yaml` |
| `action_projection` | Baseline | `safety/action_projection.py`, `adapters/rsl_rl_action_projection.py` |
| `hybrid_pid` | Proposed | Multi-cost PPO-Lagrangian with PID dual control; `configs/experiments/hybrid_pid_nine_tasks.yaml` and the task-specific `*_peak_contact_hf_pid.yaml` configs |

The source modules in this table live under
`source/safe_humanoid/safe_humanoid/`. Isaac Lab task interfaces live under
`tasks/manager_based/velocity/` and `manipulation/`. The active G1 scenarios
are Nominal, Aggressive, Abrupt, and Push Recovery. The Hybrid study also uses
Peg Insertion, Gear Meshing, Nut Threading, Open Drawer, and Stack Cube.

## Studies

[`studies.csv`](studies.csv) records each study's scope and local raw-data
location. Most raw exports, checkpoints, logs, and traces remain in the
ignored `artifacts/`, `logs/`, and `outputs/` directories. The compact
environment validation evidence is versioned with its audit under `results/`.
Summaries, reports, and figures are grouped here by study.

| Study | Versioned results | Reproduction source |
| --- | --- | --- |
| Four-task baseline comparison | [composite scores](locomotion_baselines/experiment_results_composite_scores.csv), [table](locomotion_baselines/experiment_results.tex), [data audit](locomotion_baselines/experiment_results_data_audit.md), [reward figures](locomotion_baselines/reward_ppo/README.md), [time constraint figures](locomotion_baselines/time_safe_v1_final/README.md), [frequency ablation figures](locomotion_baselines/frequency_safe_v1_final/README.md), [frequency diagnostics plan](locomotion_baselines/frequency_safe_v1_final/frequency_followup.md) | `scripts/build_experiment_results_table.py` reads the three local roots listed in the audit |
| Nine-task Hybrid versus matched Clean | [paired-seed data](hybrid_pid_nine_tasks/analysis/paired_seeds.csv), [task aggregates](hybrid_pid_nine_tasks/task_aggregate.csv), [report and figures](hybrid_pid_nine_tasks/README.md), [eight-task comparison heatmap](hybrid_pid_nine_tasks/eight_task_heatmap/HEATMAP_NOTES.md) | `scripts/summarize_hybrid_pid_nine_tasks.py`, `scripts/plot_hybrid_pid_results.py`, and the heatmap's `update_heatmap.py` |
| Manipulation HF and completion follow-ups | [HF report](manipulation_baselines/hf_v2_final/README.md), [completion report](manipulation_baselines/completion_v1_final/README.md) | Raw exports are indexed in `studies.csv` |
| Manipulation environment validation | [2026-11-19 audit and evidence](environment_validation/20261119/README.md) | `scripts/manipulation/*_smoke.py`; no policy training |

Task overview illustrations and their source images are in
[`illustrations/`](illustrations/). They explain the environments rather than
reporting an experimental comparison.

## Interpretation and retention

- The paper's baseline table has complete three-seed *locomotion* evaluations.
  Its manipulation cells were never filled, but the later
  [manipulation completion study](manipulation_baselines/completion_v1_final/README.md)
  separately compares Clean PPO and all five baselines on four tasks. The FD
  Reward locomotion evaluations are retained, but their local checkpoints are
  missing; see the [audit](locomotion_baselines/experiment_results_data_audit.md).
- Hybrid is a separate exploratory fine-tuning study: each matched Clean policy
  is trained first, then Hybrid receives additional updates. Do not treat it as
  an equal-total-training-budget seven-method comparison.
- Keep run metadata, the exact config snapshot/hash, training and evaluation
  seeds, selected checkpoint, heldout summaries, and per-seed CSVs for each
  retained study. Treat plots and aggregate tables as regenerable derivatives.
  Remove duplicated archives or raw traces only after checking hashes and all
  consumers. Keep only one identified authoritative raw copy per study.
- The removed reference-motion tracking pilot remains recoverable from Git
  history. It is outside this seven-method scope.
