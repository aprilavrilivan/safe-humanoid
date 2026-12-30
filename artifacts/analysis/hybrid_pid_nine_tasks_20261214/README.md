# Hybrid PID PPO-Lagrangian: paired heldout comparison

All 27 paired runs are complete. Locomotion runs selected with the earlier fall-only guard are excluded; only the revised tracking-aware selections are counted. See the [full report and figures](../../../figs/hybrid_pid_nine_tasks_final/README.md).

Positive success Δpp is better; negative cost/error Δ% is better. Values use mean ± sample SD when at least two paired seeds are available; a single seed is shown as one value. Blank cells mean the metric is unavailable. These policies receive additional fine-tuning after Clean PPO; this is not an equal-total-training-budget comparison. Three seeds alone do not establish statistical significance.

| Task | Seeds | Success Δpp | Peak Δ% | Contact HF Δ% | XY error Δ% | Yaw error Δ% | Full guard passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| nominal | 3 | +0.00 ± 0.00 | -37.51 ± 32.96 | -39.70 ± 18.32 | +0.42 ± 11.19 | -16.37 ± 17.02 | 3/3 |
| aggressive | 3 | +24.22 ± 39.94 | +3.82 ± 4.62 | -13.28 ± 24.54 | -2.30 ± 5.81 | +2.08 ± 2.26 | 3/3 |
| abrupt | 3 | +15.36 ± 26.61 | -22.77 ± 21.27 | -31.33 ± 5.64 | -21.02 ± 13.54 | -29.98 ± 16.26 | 1/3 |
| push_recovery | 3 | +0.00 ± 0.00 | -16.00 ± 15.70 | -25.22 ± 25.85 | -0.65 ± 15.06 | -5.11 ± 20.56 | 3/3 |
| peg_insertion | 3 | +17.97 ± 6.94 | -28.04 ± 15.48 | -15.90 ± 22.70 |  |  | 3/3 |
| gear_meshing | 3 | -2.08 ± 3.54 | -0.13 ± 0.22 | +11.93 ± 8.06 |  |  | 3/3 |
| nut_threading | 3 | +5.34 ± 3.99 | +0.00 ± 0.00 | +7.61 ± 8.54 |  |  | 3/3 |
| open_drawer | 3 | +0.00 ± 0.00 | +4.48 ± 8.76 | -16.92 ± 10.86 |  |  | 3/3 |
| stack_cube | 3 | +0.00 ± 0.00 | -23.19 ± 11.63 | -22.89 ± 7.93 |  |  | 0/3 |

Completed paired runs: 27/27.

Stack Cube has zero complete success for both Clean and hybrid in all three heldout seeds; its lower costs cannot demonstrate safer successful manipulation.
