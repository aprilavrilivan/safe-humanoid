#!/usr/bin/env python3
"""Plan or run checkpoint-only Abrupt/Push frequency-safety diagnostics.

No training is performed. The default pilot uses two environments, three
episodes per environment, and identical evaluation seeds for every method.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.evaluation_profiles import ABRUPT_PROFILES, schedule_sha256  # noqa: E402
from safe_humanoid.experiments import validate_evaluation_artifacts  # noqa: E402
from safe_humanoid.scenarios import load_scenario  # noqa: E402
from safe_humanoid.evaluation_profiles import abrupt_profile  # noqa: E402

METHODS = ("clean_ppo", "ppo_lagrangian", "ppo_lagrangian_hf", "ppo_lagrangian_load_hf")
TIME_ROOT = ROOT / "artifacts/remote_exports/time-safe-v1-final-20261009/logs/rsl_rl/safe_matrix/time-safe-v1"
FREQUENCY_ROOT = ROOT / "artifacts/remote_exports/frequency-safe-v1-final-20261024/logs/rsl_rl/safe_matrix/frequency-safe-v1"


@dataclass(frozen=True)
class Job:
    scenario: str
    method: str
    train_seed: int
    profile: str | None
    checkpoint: Path
    output_dir: Path


def checkpoint_for(method: str, scenario: str, seed: int, time_root: Path, frequency_root: Path) -> Path:
    root = time_root if method in ("clean_ppo", "ppo_lagrangian") else frequency_root
    return root / f"{scenario}_{method}_seed{seed}" / "model_1499.pt"


def build_jobs(args: argparse.Namespace) -> list[Job]:
    jobs = []
    for method in args.methods:
        for seed in args.seeds:
            if "abrupt" in args.stages:
                for profile in args.profiles:
                    jobs.append(Job(
                        "abrupt", method, seed, profile,
                        checkpoint_for(method, "abrupt", seed, args.time_root, args.frequency_root),
                        args.output_root / "abrupt" / method / f"seed{seed}" / profile,
                    ))
            if "push" in args.stages and method in ("clean_ppo", "ppo_lagrangian_hf"):
                jobs.append(Job(
                    "push_recovery", method, seed, None,
                    checkpoint_for(method, "push_recovery", seed, args.time_root, args.frequency_root),
                    args.output_root / "push_recovery" / method / f"seed{seed}",
                ))
    return jobs


def command(job: Job, args: argparse.Namespace) -> list[str]:
    result = [
        sys.executable, str(ROOT / "scripts" / "evaluate.py"),
        "--checkpoint", str(job.checkpoint),
        "--scenario", job.scenario,
        "--num-envs", str(args.num_envs),
        "--episodes", str(args.episodes),
        "--seed", str(args.eval_seed),
        "--output-dir", str(job.output_dir),
        "--record-initial-states",
    ]
    if job.profile is not None:
        result.extend(("--abrupt-profile", job.profile, "--no-physics-trace"))
    else:
        result.append("--joint-diagnostics")
    return result


def completed(job: Job, args: argparse.Namespace) -> bool:
    complete, _ = validate_evaluation_artifacts(
        job.output_dir,
        checkpoint=job.checkpoint,
        num_envs=args.num_envs,
        episodes_per_env=args.episodes,
        require_safety=job.scenario == "push_recovery",
    )
    if not complete:
        return False
    metadata = json.loads((job.output_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("seed") != args.eval_seed or metadata.get("evaluation_profile") != job.profile:
        return False
    initial_states = job.output_dir / "initial_states.jsonl"
    if not metadata.get("initial_states_enabled") or not initial_states.is_file():
        return False
    with initial_states.open(encoding="utf-8") as handle:
        if sum(1 for _ in handle) != args.num_envs * args.episodes:
            return False
    if job.profile is not None:
        base = load_scenario("abrupt", ROOT / "configs/task/velocity")
        if metadata.get("evaluation_schedule_sha256") != schedule_sha256(
            abrupt_profile(base, job.profile)
        ):
            return False
    else:
        if not (job.output_dir / "joint_effort_limits.json").is_file():
            return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--stages", nargs="+", choices=("abrupt", "push"), default=("abrupt", "push"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument(
        "--profiles", nargs="+", choices=ABRUPT_PROFILES,
        default=("original", "id_full", "ood_no_reversal", "id_no_reversal"),
    )
    parser.add_argument("--time-root", type=Path, default=TIME_ROOT)
    parser.add_argument("--frequency-root", type=Path, default=FREQUENCY_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/frequency_followup")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--eval-seed", type=int, default=42)
    args = parser.parse_args()
    if (
        args.num_envs < 1 or args.num_envs > 8 or args.episodes < 1
        or args.eval_seed < 0 or any(seed < 0 for seed in args.seeds)
        or len(set(args.methods)) != len(args.methods)
        or len(set(args.seeds)) != len(args.seeds)
        or len(set(args.profiles)) != len(args.profiles)
        or len(set(args.stages)) != len(args.stages)
    ):
        parser.error("invalid cohort size, seed, or duplicate methods/profiles/stages")
    return args


def main() -> int:
    args = parse_args()
    jobs = build_jobs(args)
    for job in jobs:
        if not job.checkpoint.is_file():
            raise FileNotFoundError(f"missing checkpoint: {job.checkpoint}")
        metadata_path = job.checkpoint.parent / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("scenario"), metadata.get("experiment_method"), metadata.get("seed")) != (
            job.scenario, job.method, job.train_seed
        ):
            raise ValueError(f"checkpoint training identity mismatch: {metadata_path}")
    print(f"{len(jobs)} checkpoint-only evaluation processes; {args.num_envs * args.episodes} episodes each")
    for job in jobs:
        if completed(job, args):
            print(f"[SKIP] {job.output_dir}")
            continue
        if job.output_dir.exists():
            raise FileExistsError(
                f"incomplete or different evaluation already exists: {job.output_dir}; "
                "inspect/preserve it before retrying"
            )
        print("[PLAN] " + " ".join(command(job, args)), flush=True)
        if args.action == "run":
            job.output_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(command(job, args), cwd=ROOT, check=True)
            if not completed(job, args):
                raise RuntimeError(f"evaluation artifacts failed validation: {job.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
