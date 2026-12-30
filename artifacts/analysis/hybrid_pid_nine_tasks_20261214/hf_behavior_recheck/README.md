# Hybrid PID locomotion: original offline HF behavior metric

The Hybrid checkpoint was re-evaluated with 4 environments × 5 episodes, seed 10000, and physics tracing enabled. The historical Clean checkpoint hashes match the Clean references used for this hybrid study for all 12 task/seed pairs.

Each score is `50 × (Hybrid torque HF / matched Clean torque HF + Hybrid speed HF / matched Clean speed HF)`. Both powers are the repository's 200 Hz, 128-sample, 64-hop Welch 25–100 Hz metrics. Lower scores indicate less HF behavior; Clean is 100.

| Task | Hybrid HF score (mean ± seed SD) | Torque ratio | Speed ratio |
|---|---:|---:|---:|
| Nominal | 62.6 ± 15.6 | 0.634 | 0.619 |
| Aggressive | 88.3 ± 20.7 | 0.882 | 0.884 |
| Abrupt | 59.5 ± 2.3 | 0.600 | 0.591 |
| Push Recovery | 83.5 ± 16.7 | 0.825 | 0.845 |

## Clean recheck against historical evaluations

The original Clean evaluation and the recheck use the same checkpoint hashes, environment/episode counts, seed, scenario checksum and spectral config. These differences quantify any simulator or code drift:

| Task / seed | Torque HF difference | Speed HF difference |
|---|---:|---:|
| nominal / 0 | +0.00% | +0.00% |
| aggressive / 0 | +0.00% | +0.00% |
| abrupt / 0 | +0.00% | +0.00% |

The 20 episodes within a seed are not independent algorithm replicates. The torque signal is Isaac Lab's estimated implicit actuator effort, not motor telemetry.
