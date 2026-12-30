# Nine-task peak + contact-HF PID PPO-Lagrangian pilot

This exploratory method keeps the original task reward. It uses two independent transition costs, two cost critics and two PID-updated Lagrange multipliers:

\[
c_{\mathrm{peak},t}=\frac{1}{D}\sum_{s=1}^D\operatorname{Top20\%Mean}_j\left[\max\left(0,\frac{|\tau_{s,j}|}{0.8\tau^{\max}_j}-1\right)^2\right],
\]

\[
c_{\mathrm{HF},t}=\frac{1}{D}\sum_{s=1}^D\left(1+2q_s\right)\operatorname{Mean}_j\left[\operatorname{HPF}\left(\frac{\tau_{s,j}}{0.8\tau^{\max}_j}\right)^2\right].
\]

The filter is the same causal second-order Butterworth filter as the earlier HF study. `q_s` is a causal geometry/state proxy: Factory held-object insertion alignment, Drawer opening displacement, or Stack grasp stage. It is **not** a measured contact force. G1 locomotion has `q_s=0`; it tests the same dual-constraint controller without manipulation phase weighting. The 0.8 torque bound is a simulation research bound, not a hardware rating.

Each seed warm-starts the actor, reward critic, shared Adam moments, and final learning rate from the matching Clean PPO checkpoint. Cost critics and PID state start fresh. Clean calibration uses **stochastic policy actions**, matching PPO rollout sampling, with seed 9500. Validation and heldout testing use deterministic policy actions with seeds 9000 and 10000. Budgets equal 95% of the Clean mean on successful calibration episodes when at least five such episodes exist. Otherwise all episodes provide a clearly recorded fallback. Validation accepts checkpoints no more than five percentage points below the Clean success rate. For locomotion, both XY and yaw tracking error must also remain within the greater of 10% of Clean or 0.02 m/s and 0.05 rad/s, respectively. Among feasible checkpoints, selection minimizes the worse Clean-relative cost. A failed guard is reported rather than hidden. This extra tracking guard prevents a standing-still policy from appearing safe merely because it avoids effort and falls.

The nine tasks and fine-tuning budgets are defined in `hybrid_pid_nine_tasks.yaml`. These policies receive **additional** training after Clean PPO. The experiment tests whether the proposed method can improve a pretrained policy; it is not an equal-total-training-budget comparison. Stack Cube's Clean baseline has zero full success, so its results are diagnostic only. Three seeds permit effect-size estimates, not significance claims.

Run `scripts/run_hybrid_pid_nine_tasks.py --help` for the server command. The pipeline writes per-job calibration, validation, heldout summaries, selected checkpoints, logs, and a recoverable `matrix_status.json`.
