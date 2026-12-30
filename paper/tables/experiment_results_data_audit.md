# Experiment results table data audit

## Calculation

- Humanoid scores use three matched training seeds (`0`, `1`, `2`). Every policy uses the same held-out rollout seed (`10000`) to control evaluation randomness; the script validates the evaluation seed and the available `train_seed` metadata independently.
- Tracking score per seed: `50 * (tracking_xy / clean_tracking_xy + tracking_yaw / clean_tracking_yaw)`. Here `tracking_xy` is the retained planar velocity-error magnitude; it is one composite component and is not treated as separate vx and vy errors.
- Load score per seed: `50 * (torque_rms / clean_torque_rms + mean_power / clean_mean_power)`.
- HF score per seed: `50 * (torque_hf_25_100 / clean_torque_hf_25_100 + speed_hf_25_100 / clean_speed_hf_25_100)`.
- Final entries are the arithmetic mean and sample standard deviation (`ddof=1`) of the three per-seed scores. No cross-seed aggregate is used as a denominator.
- The HF metrics preserve the existing offline definition: 25--100 Hz spectral power from 200 Hz physics traces, using 128-sample windows and 64-sample hops.

## Data sources

- Clean PPO, TD Reward, TD Constraint, and Action Projection: `outputs/safe_matrix/time-safe-v1`.
- FD Reward: `outputs/archives/reward-ppo-v1-20260922/data/outputs/reward_matrix/reward-ppo-v1`.
- HF Constraint: `artifacts/remote_exports/frequency-safe-v1-final-20261024/outputs/safe_matrix/frequency-safe-v1`.
- The archived FD study's Clean PPO rows were checked for exact equality with the selected Clean PPO baseline for every tracking, load, and HF component.

## Missing or inconsistent data

1. **The normalized tracking score is intentionally a two-component score.** Historical evaluations retain planar XY error magnitude and yaw-rate error, but not separate vx/vy errors or actual base vx/vy values. The score therefore averages the normalized XY and yaw metrics; it must not be described as a three-axis vx/vy/wz score.
2. **The FD Reward checkpoints are not present in the local reward archive.** Its retained per-seed evaluation summaries are complete for the two-component tracking, load, and HF calculations, but a future re-evaluation would require recovering those checkpoints.
3. **Manipulation policy evaluations are not complete.** All manipulation cells are `--`; smoke tests and environment audits are intentionally excluded.
4. There are 0 unavailable humanoid per-seed composite records. Tracking, load, and HF records are complete for all 72 humanoid task-method-seed combinations.

Three seeds provide variability estimates but are not, by themselves, a claim of statistical significance.
