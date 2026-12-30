#!/usr/bin/env python3
"""Plan, resume, evaluate, or inspect the time-domain safe-control matrix."""

from __future__ import annotations

import argparse
import json
import math
import netrc
import os
import platform
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_TRAIN_PARALLEL = 12
MAX_EVAL_PARALLEL = 4
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.experiments import (  # noqa: E402
    latest_checkpoint,
    validate_evaluation_artifacts,
)

PROJECTION_MODES = {"off", "position", "position_target_rate", "position_target_rate_torque"}


def wandb_login_available() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        credentials = netrc.netrc().authenticators("api.wandb.ai")
    except (FileNotFoundError, netrc.NetrcParseError, OSError):
        return False
    return credentials is not None and bool(credentials[2])


@dataclass(frozen=True)
class Method:
    name: str
    trainer: str
    reward_profile: str
    action_projection: str
    safe_rl_config: str | None = None
    constraint_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class Job:
    scenario: str
    method: Method
    seed: int
    run_dir: Path

    @property
    def name(self) -> str:
        return f"{self.scenario}_{self.method.name}_seed{self.seed}"


def load_manifest(path: Path) -> tuple[tuple[str, ...], tuple[Method, ...]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    schema_version = payload.get("schema_version")
    if (schema_version, payload.get("name")) not in {
        (1, "velocity_time_safe_matrix_v1"),
        (2, "velocity_frequency_safe_matrix_v1"),
    }:
        raise ValueError("unsupported safe experiment manifest")
    scenarios = payload.get("scenarios")
    raw_methods = payload.get("methods")
    if not isinstance(scenarios, list) or len(scenarios) != len(set(scenarios)) or not scenarios:
        raise ValueError("manifest scenarios must be a non-empty unique list")
    if not isinstance(raw_methods, list) or not raw_methods:
        raise ValueError("manifest methods must be a non-empty list")
    methods = []
    for raw in raw_methods:
        expected = {"name", "trainer", "reward_profile", "action_projection"}
        if schema_version == 2:
            expected |= {"safe_rl_config", "constraint_names"}
        if not isinstance(raw, dict) or set(raw) != expected:
            raise ValueError("invalid method entry in safe experiment manifest")
        if schema_version == 1:
            method = Method(
                **raw,
                constraint_names=("load",) if raw["trainer"] == "ppo_lagrangian" else (),
            )
        else:
            constraint_names = raw.pop("constraint_names")
            if not isinstance(constraint_names, list):
                raise ValueError("constraint_names must be a list")
            method = Method(**raw, constraint_names=tuple(constraint_names))
        if (
            method.trainer not in {"reward_ppo", "ppo_lagrangian"}
            or method.reward_profile not in {
                "clean", "time", "frequency", "transition_time"
            }
            or method.action_projection not in PROJECTION_MODES
            or schema_version == 2
            and method.trainer == "ppo_lagrangian"
            and (not method.safe_rl_config or not method.constraint_names)
            or schema_version == 2
            and method.trainer == "reward_ppo"
            and (method.safe_rl_config is not None or method.constraint_names)
        ):
            raise ValueError(f"unsupported method definition: {method}")
        methods.append(method)
    if len({method.name for method in methods}) != len(methods):
        raise ValueError("manifest method names must be unique")
    return tuple(scenarios), tuple(methods)


def training_command(job: Job, args, resume: Path | None = None) -> list[str]:
    script = "train.py" if job.method.trainer == "reward_ppo" else "train_time_safe_rl.py"
    command = [
        str(ROOT / ".venv" / "bin" / "python"),
        str(ROOT / "scripts" / script),
        "--scenario", job.scenario,
        "--seed", str(job.seed),
        "--num-envs", str(args.num_envs),
        "--max-iterations", str(args.max_iterations),
        "--run-dir", str(job.run_dir),
        "--action-projection", job.method.action_projection,
        "--logger", "wandb",
        "--wandb-entity", args.wandb_entity,
        "--wandb-project", args.wandb_project,
    ]
    if job.method.trainer == "reward_ppo":
        command.extend(("--reward-profile", job.method.reward_profile))
        if job.method.reward_profile == "transition_time":
            command.extend((
                "--transition-reward-config", str(args.transition_reward_config.resolve()),
                "--time-cost-config", str(args.time_cost_config.resolve()),
            ))
    else:
        command.extend(("--time-cost-config", str(args.time_cost_config.resolve())))
        if job.method.safe_rl_config is not None:
            command.extend((
                "--safe-rl-config", str((ROOT / job.method.safe_rl_config).resolve()),
            ))
        if "hf" in job.method.constraint_names:
            command.extend((
                "--frequency-cost-config", str(args.frequency_cost_config.resolve()),
            ))
        if args.cost_budget is not None and len(job.method.constraint_names) == 1:
            command.extend(("--cost-budget", str(args.cost_budget)))
        else:
            if "load" in job.method.constraint_names and args.load_budget is not None:
                command.extend(("--constraint-budget", f"load={args.load_budget}"))
            if "hf" in job.method.constraint_names and args.hf_budget is not None:
                command.extend(("--constraint-budget", f"hf={args.hf_budget}"))
    if job.method.action_projection != "off":
        command.extend(("--action-projection-config", str(args.projection_config.resolve())))
    if resume is not None:
        command.extend(("--resume-checkpoint", str(resume)))
    if args.offline:
        command.append("--wandb-offline")
    return command


def evaluation_command(job: Job, checkpoint: Path, output: Path, args) -> list[str]:
    command = [
        str(ROOT / ".venv" / "bin" / "python"),
        str(ROOT / "scripts" / "evaluate_all.py"),
        "--checkpoint", str(checkpoint),
        "--output-root", str(output),
        "--scenarios", job.scenario,
        "--num-envs", str(args.eval_num_envs),
        "--episodes", str(args.eval_episodes),
        "--seed", str(args.eval_seed),
        "--action-projection", "training",
        "--resume",
    ]
    if args.video_seed is not None and job.seed == args.video_seed:
        command.extend((
            "--video-scenarios", job.scenario,
            "--video-length", str(args.video_length),
        ))
    if not args.offline:
        command.append("--wandb")
    return command


def final_checkpoint(job: Job, max_iterations: int) -> Path:
    return job.run_dir / f"model_{max_iterations - 1}.pt"


def preserve_uncheckpointed_run(job: Job) -> None:
    suffix = 1
    target = job.run_dir.with_name(f"{job.run_dir.name}.failed-{suffix}")
    while target.exists():
        suffix += 1
        target = job.run_dir.with_name(f"{job.run_dir.name}.failed-{suffix}")
    shutil.move(str(job.run_dir), str(target))
    print(f"[KEEP] preserved uncheckpointed attempt at {target}", flush=True)


def require_gpu_batch(args) -> None:
    if platform.system() != "Linux" or shutil.which("nvidia-smi") is None:
        raise ValueError("this action requires a Linux NVIDIA GPU host")
    if not (ROOT / ".venv" / "bin" / "python").is_file():
        raise ValueError("the bootstrapped .venv is missing")
    if shutil.which("script") is None:
        raise ValueError("util-linux 'script' is required for isolated Isaac Sim processes")
    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise ValueError("set OMNI_KIT_ACCEPT_EULA=YES only after accepting the NVIDIA EULA")
    if not args.offline and not wandb_login_available():
        raise ValueError("run `wandb login` or set WANDB_API_KEY before an online W&B batch")


def run_wave(jobs: list[Job], args, batch_dir: Path) -> list[Job]:
    running = []
    for job in jobs:
        final = final_checkpoint(job, args.max_iterations)
        if final.is_file():
            print(f"[SKIP] completed training: {job.name}", flush=True)
            continue
        resume = latest_checkpoint(job.run_dir) if job.run_dir.is_dir() else None
        if job.run_dir.exists() and resume is None:
            preserve_uncheckpointed_run(job)
        command = training_command(job, args, resume=resume)
        log_path = batch_dir / f"{job.name}.console.log"
        handle = log_path.open("a", encoding="utf-8")
        handle.write(f"\n[COMMAND] {shlex.join(command)}\n")
        handle.flush()
        process = subprocess.Popen(
            ["script", "-q", "-e", "-c", shlex.join(command), "/dev/null"],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        running.append((job, process, handle, log_path))
    failed = []
    for job, process, handle, log_path in running:
        status = process.wait()
        handle.close()
        complete = final_checkpoint(job, args.max_iterations).is_file()
        print(f"[{status}] {job.name}: {log_path}", flush=True)
        if status or not complete:
            failed.append(job)
    return failed


def evaluation_complete(job: Job, args, output_batch: Path) -> bool:
    output = output_batch / job.name
    complete, _ = validate_evaluation_artifacts(
        output / job.scenario,
        checkpoint=final_checkpoint(job, args.max_iterations),
        num_envs=args.eval_num_envs,
        episodes_per_env=args.eval_episodes,
        require_video=args.video_seed is not None and job.seed == args.video_seed,
    )
    return complete and (output / "comparison.csv").is_file()


def run_evaluation_wave(
    jobs: list[Job], args, output_batch: Path
) -> list[Job]:
    running = []
    failed = []
    for job in jobs:
        if evaluation_complete(job, args, output_batch):
            print(f"[SKIP] completed evaluation: {job.name}", flush=True)
            continue
        checkpoint = final_checkpoint(job, args.max_iterations)
        if not checkpoint.is_file():
            print(f"[FAIL] missing checkpoint: {checkpoint}", file=sys.stderr)
            failed.append(job)
            continue
        output = output_batch / job.name
        command = evaluation_command(job, checkpoint, output, args)
        log_path = output_batch / f"{job.name}.console.log"
        handle = log_path.open("a", encoding="utf-8")
        handle.write(f"\n[COMMAND] {shlex.join(command)}\n")
        handle.flush()
        process = subprocess.Popen(
            ["script", "-q", "-e", "-c", shlex.join(command), "/dev/null"],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        running.append((job, process, handle, log_path))
    for job, process, handle, log_path in running:
        status = process.wait()
        handle.close()
        complete = evaluation_complete(job, args, output_batch)
        print(f"[{status}] {job.name}: {log_path}", flush=True)
        if status or not complete:
            failed.append(job)
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "run", "status", "evaluate", "pipeline")
    )
    parser.add_argument("--batch-name", required=True)
    parser.add_argument(
        "--manifest", type=Path,
        default=ROOT / "configs" / "experiments" / "velocity_safe_matrix.yaml",
    )
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--max-iterations", type=int, default=1500)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--cost-budget", type=float, default=None)
    parser.add_argument("--load-budget", type=float, default=None)
    parser.add_argument("--hf-budget", type=float, default=None)
    parser.add_argument(
        "--projection-config", type=Path,
        default=ROOT / "configs" / "safety" / "action_projection.yaml",
    )
    parser.add_argument(
        "--transition-reward-config", type=Path,
        default=ROOT / "configs" / "experiments" / "velocity_transition_time_reward.yaml",
    )
    parser.add_argument(
        "--time-cost-config", type=Path,
        default=ROOT / "configs" / "safety" / "time_domain_costs.yaml",
    )
    parser.add_argument(
        "--frequency-cost-config", type=Path,
        default=ROOT / "configs" / "safety" / "frequency_domain_costs.yaml",
    )
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--eval-num-envs", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--eval-parallel", type=int, default=4)
    parser.add_argument("--video-seed", type=int, default=None)
    parser.add_argument("--video-length", type=int, default=500)
    parser.add_argument("--wandb-entity", default="ivanxu-uc-berkeley")
    parser.add_argument("--wandb-project", default="safe-humanoid")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        all_scenarios, all_methods = load_manifest(args.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    selected_scenarios = tuple(args.scenarios or all_scenarios)
    requested_methods = set(args.methods or (method.name for method in all_methods))
    selected_methods = tuple(method for method in all_methods if method.name in requested_methods)
    if set(selected_scenarios) - set(all_scenarios):
        parser.error("--scenarios contains a name absent from the manifest")
    if requested_methods != {method.name for method in selected_methods}:
        parser.error("--methods contains a name absent from the manifest")
    if (
        not selected_methods
        or any(seed < 0 for seed in args.seeds)
        or len(args.seeds) != len(set(args.seeds))
        or args.num_envs <= 0
        or args.max_iterations <= 0
        or not 1 <= args.parallel <= MAX_TRAIN_PARALLEL
        or not 1 <= args.attempts <= 3
        or args.cost_budget is not None
        and (not math.isfinite(args.cost_budget) or args.cost_budget < 0)
        or args.load_budget is not None
        and (not math.isfinite(args.load_budget) or args.load_budget < 0)
        or args.hf_budget is not None
        and (not math.isfinite(args.hf_budget) or args.hf_budget < 0)
        or args.eval_seed < 0
        or not 1 <= args.eval_num_envs <= 8
        or args.eval_episodes <= 0
        or not 1 <= args.eval_parallel <= MAX_EVAL_PARALLEL
        or args.video_length <= 0
        or args.video_seed is not None and args.video_seed not in args.seeds
    ):
        parser.error("invalid seeds, budgets, concurrency, retry, or evaluation settings")
    if not args.batch_name.replace("-", "").replace("_", "").isalnum():
        parser.error("--batch-name must contain only letters, digits, dash, or underscore")
    if args.cost_budget is not None and (
        args.load_budget is not None or args.hf_budget is not None
    ):
        parser.error("use legacy --cost-budget or named budgets, not both")
    if not args.projection_config.is_file():
        parser.error(f"projection config does not exist: {args.projection_config}")
    if not args.transition_reward_config.is_file():
        parser.error(
            f"transition reward config does not exist: {args.transition_reward_config}"
        )
    if not args.time_cost_config.is_file():
        parser.error(f"time cost config does not exist: {args.time_cost_config}")
    if not args.frequency_cost_config.is_file():
        parser.error(f"frequency cost config does not exist: {args.frequency_cost_config}")
    for method in selected_methods:
        if method.safe_rl_config is not None and not (ROOT / method.safe_rl_config).is_file():
            parser.error(f"safe RL config does not exist: {method.safe_rl_config}")

    batch_dir = ROOT / "logs" / "rsl_rl" / "safe_matrix" / args.batch_name
    jobs = [
        Job(scenario, method, seed, batch_dir / f"{scenario}_{method.name}_seed{seed}")
        for seed in args.seeds
        for method in selected_methods
        for scenario in selected_scenarios
    ]
    includes_safe_rl = any(method.trainer == "ppo_lagrangian" for method in selected_methods)
    if args.action == "plan":
        for job in jobs:
            checkpoint = final_checkpoint(job, args.max_iterations)
            output = ROOT / "outputs" / "safe_matrix" / args.batch_name / job.name
            print(shlex.join(training_command(job, args)))
            print("  then:", shlex.join(evaluation_command(job, checkpoint, output, args)))
        print(
            f"[PLAN] {len(jobs)} training runs; {len(jobs)} within-task evaluations; "
            f"at most {args.parallel} training and {args.eval_parallel} evaluation "
            "processes; no files changed"
        )
        missing_budgets = {
            name
            for method in selected_methods
            if method.trainer == "ppo_lagrangian"
            for name in method.constraint_names
            if not (
                args.cost_budget is not None and len(method.constraint_names) == 1
                or name == "load" and args.load_budget is not None
                or name == "hf" and args.hf_budget is not None
            )
        }
        if missing_budgets:
            print(
                "[WARN] PPO-Lagrangian commands use provisional config budgets for: "
                + ", ".join(sorted(missing_budgets))
                + "; calibrate and pass explicit budget overrides before a formal run."
            )
        return 0

    if args.action == "status":
        output_batch = ROOT / "outputs" / "safe_matrix" / args.batch_name
        trained = evaluated = 0
        for job in jobs:
            train_done = final_checkpoint(job, args.max_iterations).is_file()
            eval_done = evaluation_complete(job, args, output_batch)
            trained += train_done
            evaluated += eval_done
            state = "EVALUATED" if eval_done else "TRAINED" if train_done else "PENDING"
            print(f"[{state}] {job.name}")
        print(f"[STATUS] trained {trained}/{len(jobs)}; evaluated {evaluated}/{len(jobs)}")
        return 0 if evaluated == len(jobs) else 1

    try:
        require_gpu_batch(args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.action in {"run", "pipeline"} and includes_safe_rl:
        for method in selected_methods:
            if method.trainer != "ppo_lagrangian":
                continue
            for name in method.constraint_names:
                supplied = (
                    args.cost_budget is not None and len(method.constraint_names) == 1
                    or name == "load" and args.load_budget is not None
                    or name == "hf" and args.hf_budget is not None
                )
                if not supplied:
                    parser.error(
                        f"formal matrix requires a calibrated explicit {name!r} budget"
                    )

    if args.action in {"run", "pipeline"}:
        batch_dir.mkdir(parents=True, exist_ok=True)
        pending = [job for job in jobs if not final_checkpoint(job, args.max_iterations).is_file()]
        for attempt in range(1, args.attempts + 1):
            if not pending:
                break
            print(f"[ATTEMPT {attempt}/{args.attempts}] {len(pending)} pending jobs")
            failed = []
            for start in range(0, len(pending), args.parallel):
                failed.extend(run_wave(pending[start:start + args.parallel], args, batch_dir))
            pending = failed
        if pending:
            print(
                f"[FAIL] {len(pending)} jobs remain incomplete after {args.attempts} attempts",
                file=sys.stderr,
            )
            return 1
        print(f"[PASS] Safe training matrix complete: {batch_dir}")
        if args.action == "run":
            return 0

    output_batch = ROOT / "outputs" / "safe_matrix" / args.batch_name
    output_batch.mkdir(parents=True, exist_ok=True)
    pending = [job for job in jobs if not evaluation_complete(job, args, output_batch)]
    for attempt in range(1, args.attempts + 1):
        if not pending:
            break
        print(f"[EVAL ATTEMPT {attempt}/{args.attempts}] {len(pending)} pending jobs")
        failed = []
        for start in range(0, len(pending), args.eval_parallel):
            failed.extend(
                run_evaluation_wave(
                    pending[start:start + args.eval_parallel], args, output_batch
                )
            )
        pending = failed
    if pending:
        print(
            f"[FAIL] {len(pending)} evaluations remain incomplete after "
            f"{args.attempts} attempts",
            file=sys.stderr,
        )
        return 1
    print(f"[PASS] Safe held-out matrix complete: {output_batch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
