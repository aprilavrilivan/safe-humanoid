#!/usr/bin/env python3
"""Poll and collect the nine-task hybrid PID matrix from one SSH server."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOTS = {
    "hybrid_pid_nine_tasks_v3": (4, True),
    "hybrid_pid_nine_tasks_v3_loco_more": (8, True),
    "hybrid_pid_nine_tasks_v3_manip": (15, False),
}
PROJECT = Path(__file__).resolve().parents[1]


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def copy(remote: str, local: Path, port: int, *, json_only: bool = False) -> None:
    (local if remote.endswith("/") else local.parent).mkdir(parents=True, exist_ok=True)
    command = ["rsync", "-az", "-e", f"ssh -p {port} -o BatchMode=yes -o ConnectTimeout=20"]
    if json_only:
        command += ["--include=*/", "--include=*.json", "--exclude=*"]
    command += [remote, str(local)]
    subprocess.run(command, check=True, timeout=180)


def ready(local: Path) -> tuple[bool, int]:
    count = 0
    all_complete = True
    for name, (expected, tracking_required) in ROOTS.items():
        root = local / name
        matches = 0
        for comparison in root.glob("*_seed*/comparison.json"):
            data = json.loads(comparison.read_text(encoding="utf-8"))
            if tracking_required and "validation_tracking_guard_passed" not in data:
                continue
            selected = Path(data["hybrid_checkpoint"]).stem
            heldout = comparison.parent / "hybrid_heldout_selected" / selected / "summary.json"
            if not heldout.is_file() and not (
                not tracking_required and (comparison.parent / "hybrid_heldout/summary.json").is_file()
            ):
                continue
            matches += 1
        count += matches
        if matches != expected:
            all_complete = False
    return all_complete, count


def collect_selected_models(host: str, port: int, local: Path) -> None:
    for name in ROOTS:
        for comparison in sorted((local / name).glob("*_seed*/comparison.json")):
            data = json.loads(comparison.read_text(encoding="utf-8"))
            for field, folder in (
                ("hybrid_checkpoint", "train"),
                ("clean_checkpoint", "clean_reference"),
            ):
                checkpoint = Path(data[field])
                destination = comparison.parent / folder / checkpoint.name
                if not destination.is_file():
                    copy(f"{host}:{checkpoint}", destination, port)


def summarize(local: Path) -> None:
    output = PROJECT / "artifacts/analysis/hybrid_pid_nine_tasks_20261214"
    command = [sys.executable, str(PROJECT / "scripts/summarize_hybrid_pid_nine_tasks.py")]
    for name in ROOTS:
        command += ["--root", str(local / name)]
    command += ["--output", str(output)]
    subprocess.run(command, check=True, timeout=60)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="SSH user@host; no password is stored")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--interval-minutes", type=int, default=15)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    local = PROJECT / "artifacts/remote_exports/hybrid_pid_nine_tasks_20261214"
    while True:
        try:
            for name in ROOTS:
                copy(
                    f"{args.host}:/root/autodl-tmp/{name}/",
                    local / name, args.port, json_only=True,
                )
            summarize(local)
            complete, count = ready(local)
            log(f"Collected JSON for {count}/27 final comparisons")
            if complete:
                collect_selected_models(args.host, args.port, local)
                for name in ROOTS:
                    subprocess.run(
                        [
                            "rsync", "-az", "-e",
                            f"ssh -p {args.port} -o BatchMode=yes -o ConnectTimeout=20",
                            "--include=*/", "--include=events.out.tfevents.*", "--exclude=*",
                            f"{args.host}:/root/autodl-tmp/{name}/", str(local / name),
                        ], check=True, timeout=600,
                    )
                summarize(local)
                log("Complete: JSON, paired models, training event files, and report collected")
                return
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            log(f"Collection attempt failed: {type(exc).__name__}: {exc}")
        if args.once:
            return
        time.sleep(max(1, args.interval_minutes) * 60)


if __name__ == "__main__":
    main()
