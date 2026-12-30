#!/usr/bin/env python3
"""Summarize clean-PPO evaluation traces into PPO-Lagrangian budget candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))
SCENARIOS = {"nominal", "aggressive", "abrupt", "push_recovery"}

from safe_humanoid.telemetry.time_cost_trace import write_calibration_report  # noqa: E402


def load_multipliers(path: Path) -> tuple[float, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("name") != (
        "clean_ppo_time_cost_calibration_v1"
    ):
        raise ValueError("unsupported time-cost calibration config")
    values = payload.get("baseline_mean_multipliers")
    if not isinstance(values, list):
        raise ValueError("calibration multipliers must be a list")
    return tuple(values)


def discover(root: Path) -> list[Path]:
    candidates = []
    if (root / "time_cost_trace.csv").is_file():
        return [root]
    for trace in root.rglob("time_cost_trace.csv"):
        directory = trace.parent
        if directory.name in SCENARIOS and (directory / "summary.json").is_file() and (
            directory / "metadata.json"
        ).is_file():
            candidates.append(directory)
    return sorted(candidates)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", type=Path,
        help="evaluation directories, or roots containing evaluation directories",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "configs" / "experiments" / "time_cost_calibration.yaml",
    )
    args = parser.parse_args()
    directories = []
    for item in args.inputs:
        directories.extend(discover(item.expanduser().resolve()))
    directories = list(dict.fromkeys(directories))
    if not directories:
        parser.error("no evaluation directory containing time_cost_trace.csv was found")
    try:
        report = write_calibration_report(
            directories,
            args.output,
            mean_multipliers=load_multipliers(args.config),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    candidates = ", ".join(
        f"{item['average_cost_budget']:.6g}" for item in report["budget_candidates"]
    )
    print(
        f"[PASS] {report['aggregate']['time_cost_transitions']} transitions; "
        f"candidate budgets: {candidates}; report={args.output.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
