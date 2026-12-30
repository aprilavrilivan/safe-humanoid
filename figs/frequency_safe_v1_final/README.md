# Frequency-safe PPO-Lagrangian ablation

This directory compares four methods within each of the four velocity tasks:

- `Clean`: unconstrained PPO.
- `PPO-Lag`: PPO-Lagrangian with the transition torque-load constraint.
- `PPO-Lag HF`: PPO-Lagrangian with only the causal high-pass torque constraint.
- `PPO-Lag Load+HF`: PPO-Lagrangian with independent load and high-frequency constraints.

Every cell contains three independently trained seeds. Each seed is evaluated on
20 held-out episodes in its matching training task. Bars show the seed mean, dots
show the individual seeds, and error bars show +/-1 sample SD. Lower is better in
all seven panels.

## Files

- `EXPERIMENT_PROGRESS.md`: self-contained project, method, protocol, result, limitation, and next-step context for external analysis.
- `*_safe_metrics.png`: one seven-metric dashboard per task.
- `safe_matrix_summary.csv`: all 48 seed-level evaluation rows.
- `safe_matrix_aggregate.csv`: task/method means, seed SD, and changes from clean PPO.

## Main observations

- The HF-only constraint is highly targeted. Averaged over per-task relative
  changes from clean PPO, torque HF falls 82.2% and speed HF falls 83.7%. Both
  frequency metrics improve in all 12 matched task/seed comparisons. However,
  torque RMS rises 22.0% on average and is worse in 9/12 comparisons. Suppressing
  oscillation is therefore not the same as suppressing total actuator load.
- The load-only constraint reduces torque RMS by 31.5%, mean power by 47.7%,
  torque HF by 59.9%, and speed HF by 45.6% on the average of task-wise relative
  changes. Its tracking effect is mixed rather than consistently harmful or helpful.
- Load+HF gives the broadest actuator improvement: torque RMS -28.2%, mean power
  -47.2%, torque HF -85.4%, and speed HF -83.0%. It also lowers yaw error in all
  four task means, but XY tracking is task-dependent.
- Load+HF is strongest overall on nominal and aggressive, but it fails the abrupt
  robustness test: all three seeds terminate in all 20 abrupt episodes. The abrupt
  termination mean is 100%, versus 83.3% for clean, 58.3% for load-only, and 33.3%
  for HF-only. Its low actuator metrics in that task must not be treated as a win.
- HF-only provides the best abrupt robustness in this batch and cuts abrupt yaw
  error and both spectral metrics substantially, despite increasing torque RMS.

## Interpretation limits

- There are only three training seeds, so the plots show effect size and seed
  variability, not definitive statistical significance.
- Early termination shortens the available trajectory. Always interpret torque,
  power, and spectral averages together with termination rate, especially for the
  abrupt Load+HF result.
- The four-way common frequency metrics are offline 25-100 Hz spectral power from
  identical 200 Hz traces (128-sample window, 64-sample hop). The older Clean and
  load-only evaluations predate the online Butterworth `torque_hf` recorder, so the
  new online constraint cost is not used as a four-way comparison metric.
- Torque, power, and frequency values are simulation proxies, not calibrated
  hardware safety guarantees.

Regenerate from the repository root with:

```bash
python scripts/plot_safe_rl_results.py \
  --evaluation-root \
    artifacts/remote_exports/time-safe-v1-final-20261009/outputs/safe_matrix/time-safe-v1 \
    artifacts/remote_exports/frequency-safe-v1-final-20261024/outputs/safe_matrix/frequency-safe-v1 \
  --manifest configs/experiments/velocity_frequency_safe_matrix.yaml \
  --output figs/frequency_safe_v1_final
```
