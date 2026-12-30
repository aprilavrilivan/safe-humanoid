#!/usr/bin/env python3
"""Backfill validated held-out safe-matrix summaries into existing W&B runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.experiments import validate_evaluation_artifacts  # noqa: E402


def numeric_scalars(mapping: dict, prefix: str) -> dict[str, int | float]:
    return {
        f"{prefix}/{key}": value
        for key, value in mapping.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-name", required=True)
    parser.add_argument("--wandb-entity", default="ivanxu-uc-berkeley")
    parser.add_argument("--wandb-project", default="safe-humanoid")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    train_root = ROOT / "logs" / "rsl_rl" / "safe_matrix" / args.batch_name
    eval_root = ROOT / "outputs" / "safe_matrix" / args.batch_name
    jobs = []
    errors = []
    for train_metadata_path in sorted(train_root.glob("*/metadata.json")):
        job = train_metadata_path.parent.name
        train = json.loads(train_metadata_path.read_text(encoding="utf-8"))
        scenario = train.get("scenario")
        run_id = train.get("wandb_run_id")
        checkpoint = train_metadata_path.parent / "model_1499.pt"
        eval_dir = eval_root / job / str(scenario)
        eval_metadata_path = eval_dir / "metadata.json"
        if not isinstance(scenario, str) or not isinstance(run_id, str):
            errors.append(f"{job}: missing scenario or W&B run ID")
            continue
        if not eval_metadata_path.is_file():
            errors.append(f"{job}: missing evaluation metadata")
            continue
        evaluation = json.loads(eval_metadata_path.read_text(encoding="utf-8"))
        complete, reason = validate_evaluation_artifacts(
            eval_dir,
            checkpoint=checkpoint,
            num_envs=evaluation.get("num_envs"),
            episodes_per_env=evaluation.get("episodes_per_env"),
        )
        if not complete:
            errors.append(f"{job}: {reason}")
            continue
        summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        safety = json.loads((eval_dir / "safety_summary.json").read_text(encoding="utf-8"))
        prefix = f"eval/{scenario}"
        payload = numeric_scalars(summary, prefix)
        for group in ("temporal_aggregate", "frequency_aggregate"):
            aggregate = safety.get(group, {})
            if isinstance(aggregate, dict):
                payload.update(numeric_scalars(aggregate, f"{prefix}/{group}"))
        jobs.append((job, run_id, scenario, payload))

    if errors:
        print("[FAIL] Refusing partial W&B backfill:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    if not jobs:
        print(f"[FAIL] No completed evaluations under {eval_root}", file=sys.stderr)
        return 1
    print(f"[READY] {len(jobs)} validated evaluations")
    if args.dry_run:
        return 0

    import wandb

    api = wandb.Api(timeout=60)
    project_path = f"{args.wandb_entity}/{args.wandb_project}"
    remote = {run.id: run for run in api.runs(project_path, per_page=200)}
    missing = [(job, run_id) for job, run_id, _, _ in jobs if run_id not in remote]
    if missing:
        for job, run_id in missing:
            print(f"[FAIL] Missing W&B run {run_id}: {job}", file=sys.stderr)
        return 1
    for index, (job, run_id, scenario, payload) in enumerate(jobs, start=1):
        run = remote[run_id]
        for key, value in payload.items():
            run.summary[key] = value
        run.summary.update()
        print(
            f"[{index}/{len(jobs)}] {job}: {len(payload)} eval scalars -> {run_id}",
            flush=True,
        )

    refreshed = {run.id: run for run in api.runs(project_path, per_page=200)}
    failures = []
    for job, run_id, scenario, payload in jobs:
        value = refreshed[run_id].summary.get(f"eval/{scenario}/samples")
        if value != payload[f"eval/{scenario}/samples"]:
            failures.append(job)
    if failures:
        print(
            "[FAIL] W&B verification failed for: " + ", ".join(failures),
            file=sys.stderr,
        )
        return 1
    print(f"[PASS] W&B held-out summaries verified for {len(jobs)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
