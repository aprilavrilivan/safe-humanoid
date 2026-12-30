#!/usr/bin/env python3
"""Create causal HF PPO-Lagrangian budget candidates from clean-PPO traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.telemetry.frequency_cost_trace import (  # noqa: E402
    write_frequency_calibration_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--multipliers", nargs="+", type=float, default=[0.5, 0.75, 1.0])
    args = parser.parse_args()
    directories = []
    for item in args.inputs:
        root = item.expanduser().resolve()
        if (root / "frequency_cost_trace.csv").is_file():
            directories.append(root)
        else:
            directories.extend(
                trace.parent for trace in root.rglob("frequency_cost_trace.csv")
                if (trace.parent / "metadata.json").is_file()
            )
    directories = list(dict.fromkeys(sorted(directories)))
    if not directories:
        parser.error("no frequency_cost_trace.csv inputs were found")
    try:
        report = write_frequency_calibration_report(
            directories,
            args.output,
            mean_multipliers=tuple(args.multipliers),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    values = ", ".join(
        f"{item['average_cost_budget']:.6g}" for item in report["budget_candidates"]
    )
    print(f"[PASS] causal HF candidate budgets: {values}; report={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
