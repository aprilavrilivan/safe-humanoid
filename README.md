# safe-humanoid

An external Isaac Lab project for comparing Clean PPO, five safety baselines,
and Hybrid PID PPO-Lagrangian on Unitree G1 locomotion and contact-rich
manipulation tasks. The software stack is pinned to Isaac Lab 2.3.2 and Isaac
Sim 5.1.0 in `configs/stack/isaaclab-v2.3.2.yaml`.

See [the method and results guide](results/README.md) for the supported methods,
task coverage, result locations, and known gaps. Raw training/evaluation exports
are local artifacts; the small aggregate tables and final figures are versioned.

## Current status

The active code supports four G1 velocity scenarios, five manipulation tasks,
Clean PPO, the five baselines, and Hybrid PID PPO-Lagrangian. Laptop unit tests
cover configuration and metric contracts; simulator integration requires the
pinned Linux GPU stack. The nine-task Hybrid study is exploratory fine-tuning
from Clean PPO and is not an equal-total-training-budget comparison.

The Gym IDs serve different purposes:

- `Isaac-Velocity-Flat-G1-v0`: official reference task.
- `SafeHumanoid-Velocity-Flat-G1-v0`: intentionally unchanged project-owned
  clone, used for the exact-contract smoke test.
- `SafeHumanoid-Velocity-Clean-Flat-G1-v0`: task-only reward
  `r_vx + r_vy + r_wz + r_upright`, with equal weights. It keeps the official
  G1 scene, policy observations, joint-position action, and fall termination.

The four files in `configs/task/velocity/` are JSON-compatible YAML, allowing
validation with only the Python standard library. Their numeric settings are
**pilot parameters**, not validated G1 safety limits. Training samples commands
from the specified ranges. Abrupt training resamples every 0.4–1.0 seconds;
push-recovery training gives each episode one randomly timed, random-direction
planar velocity kick. Evaluation instead uses a held-out, episode-relative
schedule. In particular, abrupt evaluation has explicit 0.5-second command
changes, and push-recovery applies one world-frame **velocity increment** at 5 seconds.
That kick is an impulse surrogate in m/s, **not** a calibrated force in N.

## GPU-free checks (Mac or Linux)

```bash
python3 -m unittest discover -s tests/unit -v
python3 -m compileall -q source/safe_humanoid scripts tests
```

## Linux GPU sequence (headless verified)

Start with the host and official baseline before training. Use the pinned
stack and a supported NVIDIA host; the package itself is installed by the
bootstrap script.

On a minimal Ubuntu image, run the preflight doctor first. If it reports
missing `libvulkan.so.1`, `libEGL.so.1`, `libXt.so.6`, or `libGLU.so.1`, install the matching
system packages with administrator privileges before launching Isaac Sim:

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends libvulkan1 libegl1 libxt6 libglu1-mesa
```

The bootstrap intentionally does not change system packages or accept NVIDIA's
EULA. The first simulator launch asks for explicit acceptance.

```bash
python3 scripts/doctor.py --mode preflight
bash scripts/setup/bootstrap_linux.sh --dry-run
bash scripts/setup/bootstrap_linux.sh
source .venv/bin/activate
python scripts/doctor.py --mode full --probe-task
python scripts/smoke_env.py --headless --num-envs 4 --steps 32
python scripts/smoke_env.py --headless --scenario nominal --num-envs 2 --steps 32
python scripts/smoke_env.py --headless --scenario abrupt --exercise-timing --num-envs 1 --steps 405
python scripts/smoke_env.py --headless --scenario push_recovery --exercise-timing --num-envs 1 --steps 255
python scripts/smoke_safety.py --headless --num-envs 2 --steps 64
python -m unittest discover -s tests/sim -v
```

The smoke script runs zero actions: it checks creation, reset, stepping, tensor
shapes/devices and finite values, **not locomotion competence**. For the clean
task, it permits intentional reward and event changes while checking the
official policy I/O and timing contract.
The timing checks temporarily disable contact termination so an untrained,
zero-action robot can reach the scripted change/push times; they are not
performance evaluations. On the tested cloud image, installing `libegl1`
resolved Vulkan initialization; viewer/rendering operation was not validated.

After smoke succeeds, start a short run before scaling parallelism:

```bash
python scripts/train.py --scenario nominal --num-envs 64 --max-iterations 10
python scripts/train.py --scenario nominal --num-envs 512
python scripts/evaluate_all.py --checkpoint logs/rsl_rl/safe_humanoid_g1_clean_velocity/RUN/model_XXX.pt
```

Training artifacts appear under `logs/rsl_rl/`. Evaluation writes one
`metadata.json`, `trace.csv`, and `summary.json` per scenario, plus
`comparison.csv`. The policy-rate part of the report includes tracking errors,
upright alignment, approximate joint torque/speed and approximate absolute
mechanical power, as well as termination, timeout, and actual push-exposure
counts. These are **raw policy-rate signals**, not physical-limit claims. The
trace's state is sampled before an action; its reward and done flags describe
the following transition. A single checkpoint should be evaluated on all
four scenarios for a fair first comparison.

### Reward-engineering PPO matrix

The core comparison is **4 training scenarios × 3 reward profiles**: clean PPO,
PPO with a time-domain sustained-loading penalty, and PPO with a frequency-
domain high-band penalty. The latter two retain the same policy observations,
actions, PPO configuration and four positive task rewards. A GPU-resident
recorder reads approximate joint torque and joint velocity at the 200 Hz
physics rate. Time cost uses a 0.5-second rolling torque RMS; frequency cost
uses a 128-sample Hann window, 64-sample hop and 25–100 Hz band, normalized by
the explicitly provisional reference scales in
`configs/experiments/velocity_reward_ppo.yaml`. Isaac Lab multiplies reward
weights by the 50 Hz environment step duration. These are soft, uncalibrated
loading/oscillation proxies—not hardware-limit violations. The independent
evaluation still uses the clean task reward and reports raw physics-rate safety
metrics for every policy.

The training-time abrupt command generator, random push, both online reward
buffers, two-iteration PPO updates, and W&B offline writer have passed these
short headless checks on the Ubuntu 22.04 RTX 5090 host:

```bash
python scripts/smoke_training.py --scenario abrupt --reward-profile clean --steps 400
python scripts/smoke_training.py --scenario push_recovery --reward-profile clean --steps 400
python scripts/smoke_training.py --scenario nominal --reward-profile time --steps 150
python scripts/smoke_training.py --scenario nominal --reward-profile frequency --steps 150
python scripts/smoke_training.py --scenario nominal --reward-profile transition_time --steps 16
python scripts/train.py --scenario abrupt --reward-profile time --num-envs 64 --max-iterations 2
python scripts/train.py --scenario push_recovery --reward-profile frequency --num-envs 64 --max-iterations 2
```

Here `time` deliberately retains the legacy 0.5-second rolling reward. The
main safe-control comparison instead uses `transition_time`, whose fixed PPO
penalty is exactly the same `transition_torque_load_v1` signal consumed by
PPO-Lagrangian. Its coefficient is versioned in
`configs/experiments/velocity_transition_time_reward.yaml`.

The bootstrap pins and installs `wandb` without configuring an account. W&B
online logging is opt-in and targets the `ivanxu-uc-berkeley/safe-humanoid`
team/project by default. Enter an **API key, not an account password**, in
your own terminal; never paste it into a config, command history or repository:

```bash
read -rs WANDB_API_KEY
export WANDB_API_KEY
export OMNI_KIT_ACCEPT_EULA=YES  # only after you personally accept NVIDIA's EULA
python3 scripts/reward_matrix.py plan --batch-name reward-ppo-v1 --seeds 0 1 2
python3 scripts/reward_matrix.py run --batch-name reward-ppo-v1 --seeds 0 1 2
```

`plan` changes nothing; `run` explicitly starts 36 trainings in waves of at
most four (default 512 environments, 1500 PPO iterations). Choose a smaller
seed list or `--parallel 1` if desired. Failed waves stop the next wave and
leave checkpoints/logs intact. Each run stores a scenario and reward-config
fingerprint plus its W&B run ID. The training writer uploads PPO scalars and
checkpoints to W&B; evaluation is a separate, explicit step after checking
checkpoint quality:

```bash
python scripts/evaluate_all.py \
  --checkpoint logs/rsl_rl/reward_matrix/reward-ppo-v1/abrupt_time_seed0/model_1499.pt \
  --wandb
```

After every expected checkpoint exists, the batch evaluator runs every policy
on all four held-out scripts using seed 10000 by default:

```bash
python3 scripts/reward_matrix.py evaluate --batch-name reward-ppo-v1 --seeds 0 1 2
```

The evaluator appends four scenario summaries and offline-analysis
scalars to that training W&B run; raw traces remain in the local output folder.
Use held-out evaluation seeds and at least three training seeds before making
comparative claims. A W&B offline smoke is possible with `--logger wandb
--wandb-offline`; later upload requires `wandb sync` after authentication.

### Four-scenario pilot: local planning and artifact audit

`configs/experiments/velocity_baseline_pilot.yaml` fixes a **short integration
pilot**, not a converged training budget or a safety threshold. On a Mac, the
following command validates that manifest and all four scenario files and
prints the exact commands for the next Linux GPU session. It does not start
Isaac Sim, train, or rent a machine:

```bash
python3 scripts/velocity_experiment.py plan
```

After following the printed Linux train/evaluate commands, keep the four
scenario directories and `comparison.csv` together under the output root.
The audit can run on Linux or on a Mac after copying that output root back:

```bash
python3 scripts/velocity_experiment.py audit \
  --run-root outputs/evaluation/YOUR_RUN \
  --output reports/generated/velocity_pilot_audit.json
```

The audit checks scenario/config fingerprints, one checkpoint hash and seed
across all four evaluations, completed episode and summary counts, 200 Hz
physics-analysis provenance, and actual scripted-event exposure. For nominal,
aggressive and abrupt it needs at least one completed episode that saw every
scheduled command segment, including the final changes at 14, 12 and 8 seconds;
for push-recovery it needs a completed episode with `push_fired=True` at the 5-second
event. These are minimal **data-completeness** gates. If the pilot policy falls
early, the audit correctly reports `incomplete`; that does not by itself mean
the task implementation failed. An audit pass does not establish good tracking,
statistical significance, or physical safety. Decide and record a proper
training/evaluation budget only after this pilot has exposed the events.

## Physics-rate safety analysis (third code phase)

By default, `scripts/evaluate.py` also attaches a bounded recorder to the
clean G1 task (at most 8 environments, 3 episodes/environment by default).
With the pinned 0.005-second physics step and four-step action decimation,
this captures a 200 Hz trace instead of relying on 50 Hz policy snapshots.
The recorder writes `physics_metadata.json` and `physics_trace.csv`; after
evaluation, the offline analyzer writes `safety_summary.json`, and
`scripts/report.py` includes its scalar aggregates in `comparison.csv`.
For an existing trace, analysis can be rerun on a laptop without Isaac Sim:

```bash
python3 scripts/analyze_safety.py outputs/evaluation/YOUR_RUN
```

The time-domain summary reports peaks, a 0.5-second rolling torque RMS,
finite-difference joint acceleration, and approximate absolute mechanical
power/energy. Welch analysis uses 128 physics samples per Hann window with a
64-sample hop; it reports joint-averaged and worst-joint band power in 0–10,
10–25, and 25–100 Hz bands. Short episodes yield `null` spectral metrics, not
a made-up zero. All windows and derivatives stay within one environment's
episode. These are descriptive metrics, not online safety costs.

The stock Isaac Lab `G1_MINIMAL_CFG` uses **implicit PhysX actuators**: its
`applied_torque` field is an approximate PD-model effort, not measured motor
torque or exact solver output. The recorder labels this estimate and reads joint
velocity directly from the PhysX view after each step; the latter avoids the
cached velocity value that is updated after the recorder callback. Thus torque,
torque-derived power and torque spectra must not be called hardware measurements.
`configs/safety/g1_limits.yaml` remains explicitly **uncalibrated**. Its empty
maps produce `null` limit-exceedance fractions and no physical safety claim.
Even a later source-backed limit map cannot turn the approximate torque signal
into a physical torque-violation measurement; only the speed-threshold
comparison can become available. Isaac Lab actuator caps and URDF or SDK
software guards are not interchangeable with continuous hardware ratings.
Record the exact joint names, units, manufacturer source and asset match before
changing the calibration status. On a Linux GPU host, first validate recorder
construction, 200 Hz sample count, signal variation, reset boundaries, and
evaluation wall-clock cost with a short run. Recorder construction, sample
count and offline analysis passed a short headless run; longer-run signal and
reset-boundary validation is still required before using these metrics in a
study.

### Transition-local time-domain cost contract

`configs/safety/time_domain_costs.yaml` defines the versioned cost contract for
the next CMDP/action-projection phase. One 50 Hz policy transition aggregates
exactly four 200 Hz physics samples. Its primary cost is the joint- and
sample-mean squared approximate applied-torque utilization, normalized per
joint by 0.8 times Isaac Lab's live simulation effort limit. It also exposes
the fraction and squared severity of samples above that soft bound. The 0.8
factor is an explicit, provisional simulation research choice—not a calibrated
Unitree hardware limit. This new contract does not replace or silently change
the already-run 0.5-second rolling-reward experiments.

The config and reference arithmetic are covered by laptop unit tests. The
runtime recorder can be checked on the pinned Linux GPU stack with:

```bash
python scripts/smoke_time_cost.py --headless --num-envs 2 --steps 16
```

`RslRlCMDPVecEnvWrapper` composes Isaac Lab's stock RSL-RL wrapper and returns
`(observations, clean_rewards, costs, dones, extras)`. The primary cost is
`torque_load`; the full component dictionary, transition ID, termination and
timeout masks live under `extras["cmdp"]`. The GPU smoke enables a strict check
that every environment advances exactly one cost transition per policy step;
normal training leaves that synchronization-heavy assertion disabled. The last
completed cost remains readable across automatic reset. The adapter itself does
not alter the PPO objective.

### Time-domain PPO-Lagrangian

`configs/experiments/velocity_time_safe_rl.yaml` defines the first constrained
training method. It keeps the official clean locomotion reward and optimizes a
separate transition cost with

```text
A_policy = A_reward - lambda * A_cost
lambda <- clip(lambda + dual_lr * (mean_transition_cost - budget), 0, lambda_max)
```

The cost critic has its own discounted return and GAE. Time-limit bootstrap is
kept separate from raw cost, so it affects value targets but not the measured
rollout mean. Checkpoints contain the reward critic, cost critic, both optimizer
states, and the Lagrange multiplier. W&B receives `Safe/rollout_mean_step_cost`,
`Safe/cost_budget`, `Safe/constraint_gap`, `Safe/lagrange_multiplier`, and
`Safe/mean_episode_cost` in addition to the stock PPO metrics.

The current budget (`0.05`) is deliberately labelled provisional. It is a
simulation experiment target, not a Unitree hardware limit, and should be
calibrated from clean-PPO cost rollouts before the final comparison. The v1
implementation is feed-forward and single-GPU only.

### Causal frequency-domain constraints

`configs/safety/frequency_domain_costs.yaml` defines the training-time HF
signal. At each 200 Hz physics step, approximate applied torque is divided by
the same per-joint soft effort bound as the load cost and passed through a
reset-safe second-order Butterworth high-pass filter (25 Hz cutoff). The 50 Hz
policy transition receives the mean squared high-pass output over its four
physics samples and all joints. This is causal and transition-local; it does
not reuse the earlier rolling FFT reward.

Two PPO-Lagrangian variants are frozen in `velocity_hf_safe_rl.yaml` and
`velocity_load_hf_safe_rl.yaml`: HF-only has one cost critic head and one
multiplier, while Load+HF has two critic heads and two independently updated
multipliers. The actor still sees only the official task observations. The
cost critic additionally sees the causal filter state so its HF value target
is Markov.

Held-out evaluation writes both `time_cost_trace.csv` and
`frequency_cost_trace.csv`. Clean-PPO calibration collection produces
`calibration.json` for load and `frequency_calibration.json` for HF. The
provisional defaults in the configs must be replaced by calibrated pilot
choices for a formal run.

On the Linux GPU host, validate both constraints before training:

```bash
python scripts/smoke_time_cost.py --headless --profile load_hf \
  --num-envs 2 --steps 16
python scripts/train_time_safe_rl.py --headless --scenario nominal \
  --safe-rl-config configs/experiments/velocity_load_hf_safe_rl.yaml \
  --num-envs 16 --max-iterations 2 --run-dir /tmp/load-hf-smoke
```

The incremental formal matrix is 2 new methods × 4 tasks × 3 seeds = 24 runs:

```bash
python scripts/safe_experiment_matrix.py pipeline \
  --batch-name frequency-safe-v1 \
  --manifest configs/experiments/velocity_frequency_safe_matrix.yaml \
  --methods ppo_lagrangian_hf ppo_lagrangian_load_hf \
  --load-budget LOAD_FROM_CALIBRATION \
  --hf-budget HF_FROM_CALIBRATION \
  --parallel 4 --eval-parallel 4 --attempts 2 --video-seed 0
```

The same manifest contains clean PPO and load-only PPO-Lagrangian for a full
four-way design. Reuse their validated earlier checkpoints/evaluations rather
than retraining them solely to populate a new directory.

After the new held-out evaluations are local, the plotting script accepts both
roots and validates the combined 4-task × 4-method × 3-seed design:

```bash
python scripts/plot_safe_rl_results.py \
  --manifest configs/experiments/velocity_frequency_safe_matrix.yaml \
  --evaluation-root outputs/safe_matrix/time-safe-v1 \
                    outputs/safe_matrix/frequency-safe-v1 \
  --output results/locomotion_baselines/frequency_safe_v1_final
```

Held-out evaluation now records `time_cost_trace.csv` with the exact same
transition-local cost definition used by PPO-Lagrangian. A clean-PPO
calibration cohort can be planned, collected, resumed, and summarized with:

```bash
python scripts/collect_time_cost_calibration.py plan \
  --checkpoints /path/to/clean-seed0/model_1499.pt \
                /path/to/clean-seed1/model_1499.pt \
                /path/to/clean-seed2/model_1499.pt \
  --output-root outputs/time_cost_calibration/clean-v1

# Run the same command with `run` on the Linux GPU host. It evaluates all four
# scenarios without the large 200 Hz trace and writes calibration.json.
python scripts/collect_time_cost_calibration.py run \
  --checkpoints /path/to/clean-seed0/model_1499.pt \
                /path/to/clean-seed1/model_1499.pt \
                /path/to/clean-seed2/model_1499.pt \
  --output-root outputs/time_cost_calibration/clean-v1
```

`configs/experiments/time_cost_calibration.yaml` proposes `0.5×`, `0.75×`,
and `1.0×` the observed clean-PPO mean as pilot candidates. This is a sweep
construction rule, not an automatic scientific choice: select the smallest
candidate that remains trainable across tasks while inspecting tracking and
termination. Supply the chosen number with `--cost-budget`; the effective
config is copied into the run directory and checkpoint contract.

Run a two-iteration Linux GPU smoke before any full job:

```bash
python scripts/train_time_safe_rl.py --headless --scenario nominal \
  --num-envs 16 --max-iterations 2 --run-dir /tmp/safe-humanoid-safe-smoke
```

Then train one scenario with TensorBoard or W&B:

```bash
python scripts/train_time_safe_rl.py --scenario nominal --num-envs 512
python scripts/train_time_safe_rl.py --scenario aggressive --num-envs 512 \
  --logger wandb --wandb-entity ivanxu-uc-berkeley --wandb-project safe-humanoid
```

### Joint-target action projection

`configs/safety/action_projection.yaml` and
`safe_humanoid.safety.action_projection` define the simulator-independent v1
projection core. It matches the official G1 normalized joint-position action
mapping:

```text
q_raw  = q_default + action_scale * action
tau_pd = kp * (q_target - q) - kd * qdot
```

It constructs a per-joint feasible target interval from the live articulation's
soft position limits, normalized-action range, a per-transition target-rate
bound, and a soft bound on the approximate PD torque. Euclidean projection is
therefore an element-wise clamp rather than a general QP. Three modes isolate
the added constraints: `position`, `position_target_rate`, and
`position_target_rate_torque`.

If all intervals cannot intersect, lower-priority constraints are explicitly
relaxed in this order: target rate, predicted torque, then normalized action;
the live joint-position interval is never silently discarded. Every relaxation
and before/after predicted violation is returned as a diagnostic. The target
rate is not measured joint velocity, the predicted PD torque is not motor
telemetry, and the configured values are not calibrated G1 hardware limits.

`RslRlActionProjectionVecEnvWrapper` now binds that tensor implementation to
the pinned Isaac Lab action term. It reads the resolved joint order, action
scale/default offset, live joint state, soft position limits, PD gains and
simulation effort limits. It supports both the stock four-output RSL-RL step
and the five-output CMDP step, resets target history at episode boundaries, and
adds the following rollout metrics to TensorBoard/W&B under
`ActionProjection/*`:

- fraction of projected joints and mean/maximum normalized-action change;
- relaxation fractions for action, predicted-torque and target-rate bounds;
- action, position, target-rate and predicted-torque violation fractions,
  both before and after projection.

Projection is opt-in and defaults to `off`, so prior commands remain unchanged.
It can be combined with clean PPO, reward-penalty PPO, or PPO-Lagrangian:

```bash
# Clean PPO plus projection
python scripts/train.py --scenario nominal --reward-profile clean \
  --action-projection position_target_rate_torque --num-envs 512

# Aligned transition-time reward-penalty PPO plus projection
python scripts/train.py --scenario aggressive --reward-profile transition_time \
  --action-projection position_target_rate_torque --num-envs 512

# PPO-Lagrangian plus projection
python scripts/train_time_safe_rl.py --scenario push_recovery \
  --action-projection position_target_rate_torque --num-envs 512
```

Before training, run the Linux GPU integration smoke:

```bash
python scripts/smoke_action_projection.py --headless \
  --mode position_target_rate_torque --num-envs 2 --steps 16
```

`evaluate.py` defaults to `--action-projection training`: it reads the mode
from the checkpoint directory's `metadata.json`, rejects a changed projection
contract, and automatically uses the safe runner when loading a
PPO-Lagrangian checkpoint. Evaluation summaries include transition-averaged
projection diagnostics. An explicit mode is reserved for labelled ablations:

```bash
# Faithful replay of the training execution policy (recommended)
python scripts/evaluate_all.py --checkpoint /path/to/model.pt \
  --action-projection training

# Explicit counterfactual ablation, recorded in evaluation metadata
python scripts/evaluate_all.py --checkpoint /path/to/model.pt \
  --action-projection off
```

Evaluation always records the transition cost. The heavier 200 Hz trace can be
disabled for calibration with `--no-physics-trace`. Short qualitative videos
are opt-in and bounded:

```bash
python scripts/evaluate_all.py --checkpoint /path/to/model.pt --resume \
  --video-scenarios nominal --video-length 500
```

Completed scenarios are skipped. An incomplete scenario directory is renamed
to `*.incomplete-N` before retry, so partial data is preserved.

### Time-domain safe-control experiment matrix

`configs/experiments/velocity_safe_matrix.yaml` freezes the four-method core
comparison:

1. clean PPO;
2. transition-time reward PPO using the same cost as PPO-Lagrangian;
3. PPO-Lagrangian;
4. clean PPO with action projection.

Legacy rolling-window time-reward PPO and frequency-reward PPO remain in the
earlier reward-engineering study and are not redundantly retrained here. The
default design is 4 tasks × 4 methods × 3 seeds = 48 training runs. Planning
is read-only:

```bash
python scripts/safe_experiment_matrix.py plan --batch-name time-safe-v1 \
  --cost-budget CHOSEN_FROM_CALIBRATION
```

After the GPU smoke tests, a resumable one-command pipeline trains missing
runs and performs only the matched within-task evaluation for every policy:

```bash
python scripts/safe_experiment_matrix.py pipeline --batch-name time-safe-v1 \
  --cost-budget CHOSEN_FROM_CALIBRATION --parallel 4 --eval-parallel 4 \
  --attempts 2 --video-seed 0
```

The pipeline skips complete checkpoints/evaluations, resumes checkpoints when
available, preserves failed attempts, retries both phases, and runs training
and evaluation in four-process waves by default.

An interrupted training run resumes from its highest `model_<iteration>.pt`.
Runs that failed before their first checkpoint are preserved as `*.failed-N`.
The W&B run ID is written before learning starts, allowing the resumed process
to continue the same online run. Use `status` at any time for a read-only
inventory. `--methods`, `--scenarios`, and `--projection-config` provide a
small pilot/sweep path before the full matrix.

After evaluation artifacts are copied locally, generate the four fixed-metric
PNG dashboards and a complete CSV table with:

```bash
python scripts/plot_safe_rl_results.py \
  --evaluation-root outputs/safe_matrix/time-safe-v1 \
  --output results/locomotion_baselines/time_safe_v1_final
```

The seven panels are termination rate, XY/yaw tracking error, torque RMS, mean
mechanical power, and high-frequency torque/speed power. Every panel is
lower-is-better; action-projection and transition-cost diagnostics remain in
`safe_matrix_summary.csv` rather than crowding the figures.

## Layout

- `source/safe_humanoid`: installable Isaac Lab extension and task code.
- `configs/task/velocity`: versioned velocity scenario specifications.
- `configs/experiments`: reproducible pilot budgets and evaluation gates.
- `results`: method definitions and the canonical result index.
- `scripts`: setup, smoke, training, evaluation and offline summary commands.
- `tests/unit`: checks that require neither GPU nor Isaac Sim.
- `tests/sim`: Linux GPU regression checks; skipped on the Mac.
