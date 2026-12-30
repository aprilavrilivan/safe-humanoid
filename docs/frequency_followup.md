# Frequency-safety follow-up: checkpoint-only diagnostics

This is the next diagnostic step after `artifacts/analysis/frequency_safe_diagnostics_20261104/README.md`. It does **not** retrain PPO or change task rewards/constraints. The base task configs stay unchanged.

## What the local code prepares

- Abrupt: a 2×2 schedule intervention on `vx=-0.5` at 4.5 s (OOD vs `vx=0` in-range) and the 5.5 s lateral/yaw reversal (present vs omitted). The 5.0 s lateral/yaw change stays in all four core profiles. Optional `id_large_full` is a sensitivity test, **not** a clean control: it changes the pre-4.5 state and jump direction as well.
- Push Recovery: the existing physics recorder captures each joint's approximate/clipped applied torque and velocity at 200 Hz. The diagnostic evaluation also saves per-joint *simulation asset* effort caps and initial states. Offline analysis computes per-joint RMS, P95/P99, 25–100 Hz Welch power, utilization, cap occupancy, and absolute mechanical power for full/pre/recovery/post phases.
- Every run records each episode's initial root/joint state. The offline paired Push delta table includes only identical eval seed/env/episode pairs whose initial states agree within `1e-5`, whose sample counts agree, and whose simulation effort caps agree.

`vx=0` also changes the 4.5 s jump amplitude; the intervention cannot by itself prove that command-range OOD is causal. Termination time is recorded at the **pre-step** timestamp, just before the transition causing the termination. Early termination shortens tracking/torque traces. Three training seeds, not the repeated episodes, determine policy-level uncertainty.

## On a Linux GPU host

The default checkpoint roots point to the two local remote-export trees. On another host, pass `--time-root` and `--frequency-root` pointing to the corresponding training run directories. Each run directory must include `model_1499.pt`, `metadata.json`, and its configuration snapshots. Use the bootstrapped `.venv` and accepted Isaac Sim runtime as for existing evaluations.

First inspect a small pilot plan:

```bash
.venv/bin/python scripts/run_frequency_followup.py plan \
  --methods ppo_lagrangian_hf ppo_lagrangian_load_hf \
  --seeds 0 --episodes 2
```

Then change `plan` to `run` after checking the checkpoint roots. The default full plan uses four methods × three training seeds × four Abrupt profiles, plus Clean/HF-only × three Push runs: **54 evaluation processes**, six episodes per process at default settings. To include the optional large in-range jump, append `--profiles original id_full ood_no_reversal id_no_reversal id_large_full`. For a focused first pilot, keep two methods and one seed; expand only after the artifacts validate. The runner skips complete matching outputs and refuses to overwrite incomplete or mismatched outputs.

After evaluation, on the GPU host or after copying the small diagnostic artifacts home:

```bash
python3 scripts/analyze_frequency_followup.py \
  --input-root outputs/frequency_followup
```

This writes `abrupt_runs.csv`, `abrupt_episodes.csv`, `initial_state_audit.csv`, `push_joint_episodes.csv`, `push_joint_paired_deltas.csv`, and a compact README under `outputs/frequency_followup/analysis/`. Outputs stay local/ignored by Git unless deliberately exported. Push raw physics traces can be large; copy only the diagnostic evaluation directory or the derived CSVs needed for review.

## Interpretation boundary

The denominator for torque utilization is `robot.data.joint_effort_limits`, an Isaac Lab simulation-asset cap, **not a verified hardware rating**. `sim_cap_occupancy_fraction` is the fraction of samples at ≥99% of that simulation cap, not a physical safety violation rate. The trace does not expose a separate pre-clipping requested torque or measured motor torque, so those cannot be inferred from these diagnostics.

Local verification can test schedule construction, trace parsing, matching logic, and command planning. The real Isaac Sim rollout, recorder timing, and seeded initial-state agreement still require a Linux GPU host.
