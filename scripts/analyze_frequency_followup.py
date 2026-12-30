#!/usr/bin/env python3
"""Summarize Abrupt interventions and matched Push per-joint physics traces.

Uses only the Python standard library and the repository's portable trace
readers; it can run on macOS after copying small evaluation artifacts home.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.evaluation_profiles import ABRUPT_PROFILES  # noqa: E402
from safe_humanoid.safety.spectral import load_spectral_config, welch_band_powers  # noqa: E402
from safe_humanoid.telemetry.physics_trace import read_physics_trace  # noqa: E402

PHASES = (("full", 0.0, math.inf), ("pre", 1.0, 4.5), ("recovery", 5.0, 7.0), ("post", 8.0, 18.0))
METHODS = ("clean_ppo", "ppo_lagrangian", "ppo_lagrangian_hf", "ppo_lagrangian_load_hf")


def write_rows(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return result


def parse_bool(value: str) -> bool:
    if value in ("True", "true", "1"):
        return True
    if value in ("False", "false", "0"):
        return False
    raise ValueError(f"invalid boolean in trace: {value!r}")


def abrupt_rows(root: Path) -> tuple[list[dict], list[dict]]:
    runs = []
    episodes = []
    for metadata_path in sorted((root / "abrupt").glob("*/seed*/*/metadata.json")):
        run_dir = metadata_path.parent
        metadata = read_json(metadata_path)
        summary = read_json(run_dir / "summary.json")
        method = metadata.get("experiment_method")
        profile = metadata.get("evaluation_profile")
        seed = metadata.get("train_seed")
        if method not in METHODS or profile not in ABRUPT_PROFILES or not isinstance(seed, int):
            raise ValueError(f"invalid Abrupt diagnostic identity: {metadata_path}")
        if (run_dir.parts[-4], run_dir.parts[-3], run_dir.parts[-2], run_dir.parts[-1]) != (
            "abrupt", method, f"seed{seed}", profile
        ):
            raise ValueError(f"Abrupt path/metadata identity mismatch: {run_dir}")
        grouped = defaultdict(list)
        with (run_dir / "trace.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                grouped[(int(row["env_id"]), int(row["episode_id"]))].append(row)
        if len(grouped) != metadata["num_envs"] * metadata["episodes_per_env"]:
            raise ValueError(f"incomplete Abrupt episode cohort: {run_dir}")
        for (env_id, episode_id), group in sorted(grouped.items()):
            terminal = group[-1]
            if sum(parse_bool(row["terminated"]) or parse_bool(row["truncated"]) for row in group) != 1:
                raise ValueError(f"Abrupt episode must end exactly once: {run_dir}/{env_id}/{episode_id}")
            terminated = parse_bool(terminal["terminated"])
            truncated = parse_bool(terminal["truncated"])
            if terminated == truncated:
                raise ValueError("terminal transition must be either termination or timeout")
            time_s = float(terminal["time_s"])
            episodes.append({
                "method": method, "seed": seed, "profile": profile,
                "eval_seed": metadata["seed"], "env_id": env_id, "episode_id": episode_id,
                "terminated": int(terminated), "truncated": int(truncated),
                "termination_pre_step_time_s": time_s if terminated else "",
                "termination_window": (
                    "before_4.5" if time_s < 4.5 else
                    "4.5_to_5.0" if time_s < 5.0 else
                    "5.0_to_5.5" if time_s < 5.5 else
                    "after_5.5"
                ) if terminated else "complete",
                "last_upright_alignment": float(terminal["upright_alignment"]),
                "mean_tracking_error_xy_m_s": statistics.fmean(
                    float(row["tracking_error_xy_m_s"]) for row in group
                ),
                "mean_tracking_error_yaw_rad_s": statistics.fmean(
                    float(row["tracking_error_yaw_rad_s"]) for row in group
                ),
            })
        terminated_times = [
            row["termination_pre_step_time_s"] for row in episodes
            if row["method"] == method and row["seed"] == seed and row["profile"] == profile
            and row["termination_pre_step_time_s"] != ""
        ]
        run_episodes = [
            row for row in episodes
            if row["method"] == method and row["seed"] == seed and row["profile"] == profile
        ]
        if summary["terminations"] != len(terminated_times) or summary["timeouts"] != (
            len(run_episodes) - len(terminated_times)
        ):
            raise ValueError(f"Abrupt summary/trace counts disagree: {run_dir}")
        runs.append({
            "method": method, "seed": seed, "profile": profile,
            "eval_seed": metadata["seed"], "episodes": len(run_episodes),
            "terminations": len(terminated_times),
            "termination_rate": len(terminated_times) / len(run_episodes),
            "median_termination_pre_step_time_s": (
                statistics.median(terminated_times) if terminated_times else ""
            ),
            "mean_tracking_error_xy_m_s": summary["mean_tracking_error_xy_m_s"],
            "mean_tracking_error_yaw_rad_s": summary["mean_tracking_error_yaw_rad_s"],
        })
    return runs, episodes


def percentile(values: list[float], q: float) -> float:
    if not values or not 0 <= q <= 1:
        raise ValueError("percentile needs data and q in [0, 1]")
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[min(lower + 1, len(ordered) - 1)] * weight


def load_effort_caps(run_dir: Path, names: list[str], envs: int) -> list[list[float]]:
    payload = read_json(run_dir / "joint_effort_limits.json")
    if (
        payload.get("schema_version") != 1
        or payload.get("joint_names") != names
        or payload.get("source") != "isaaclab_articulation_joint_effort_limits"
        or payload.get("kind") != "simulation_asset_cap_not_hardware_rating"
    ):
        raise ValueError(f"invalid or misaligned simulation effort caps: {run_dir}")
    caps = payload.get("effort_limits_nm_by_env")
    if (
        not isinstance(caps, list) or len(caps) != envs
        or any(not isinstance(row, list) or len(row) != len(names) for row in caps)
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0
            for row in caps for value in row
        )
    ):
        raise ValueError(f"invalid simulation effort cap values: {run_dir}")
    return caps


def initial_state_rows(root: Path) -> tuple[list[dict], set[tuple[int, int, int, int]]]:
    """Audit matched resets; return Push pairs allowed for direct comparison."""

    states = defaultdict(list)
    for scenario, pattern in (
        ("abrupt", "abrupt/*/seed*/*/initial_states.jsonl"),
        ("push_recovery", "push_recovery/*/seed*/initial_states.jsonl"),
    ):
        for path in sorted(root.glob(pattern)):
            metadata = read_json(path.parent / "metadata.json")
            with path.open(encoding="utf-8") as handle:
                records = [json.loads(line) for line in handle if line.strip()]
            if len(records) != metadata["num_envs"] * metadata["episodes_per_env"]:
                raise ValueError(f"incomplete initial state audit: {path}")
            for record in records:
                key = (
                    scenario, metadata["seed"], record["env_id"], record["episode_id"]
                )
                states[key].append((
                    metadata["experiment_method"], metadata.get("train_seed"),
                    metadata.get("evaluation_profile"), record,
                ))

    def max_difference(a: list[float], b: list[float]) -> float:
        if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b) or not a:
            raise ValueError("initial state vector shapes disagree")
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in (*a, *b)):
            raise ValueError("initial state vector contains invalid values")
        return max(abs(x - y) for x, y in zip(a, b, strict=True))

    comparisons = []
    allowed_push_pairs = set()
    for key, entries in sorted(states.items()):
        # For Abrupt, compare the same training seed's four schedules. For
        # Push, compare Clean and HF-only using the same evaluation seed.
        by_seed = defaultdict(list)
        for entry in entries:
            by_seed[entry[1]].append(entry)
        for train_seed, group in sorted(by_seed.items()):
            reference = next(
                (entry for entry in group if entry[0] == "clean_ppo" and entry[2] in (None, "original")),
                group[0],
            )
            ref = reference[3]
            for method, _seed, profile, record in group:
                differences = {
                    "root_state": max_difference(ref["root_state_w"], record["root_state_w"]),
                    "joint_pos": max_difference(ref["joint_pos_rad"], record["joint_pos_rad"]),
                    "joint_vel": max_difference(ref["joint_vel_rad_s"], record["joint_vel_rad_s"]),
                }
                comparisons.append({
                    "scenario": key[0], "eval_seed": key[1], "train_seed": train_seed,
                    "env_id": key[2], "episode_id": key[3], "method": method,
                    "profile": profile or "standard",
                    "reference_method": reference[0],
                    "reference_profile": reference[2] or "standard",
                    "max_root_state_abs_delta": differences["root_state"],
                    "max_joint_pos_abs_delta": differences["joint_pos"],
                    "max_joint_vel_abs_delta": differences["joint_vel"],
                    "initial_state_matched_1e-5": int(max(differences.values()) <= 1e-5),
                })
            if key[0] == "push_recovery":
                clean = next((entry for entry in group if entry[0] == "clean_ppo"), None)
                hf = next((entry for entry in group if entry[0] == "ppo_lagrangian_hf"), None)
                if clean is not None and hf is not None:
                    if max(
                        max_difference(clean[3][field], hf[3][field])
                        for field in ("root_state_w", "joint_pos_rad", "joint_vel_rad_s")
                    ) <= 1e-5:
                        allowed_push_pairs.add((train_seed, key[1], key[2], key[3]))
    return comparisons, allowed_push_pairs


def push_rows(root: Path) -> list[dict]:
    spectral = load_spectral_config(ROOT / "configs/safety/frequency_domain.yaml")
    result = []
    for metadata_path in sorted((root / "push_recovery").glob("*/seed*/metadata.json")):
        run_dir = metadata_path.parent
        metadata = read_json(metadata_path)
        method, seed = metadata.get("experiment_method"), metadata.get("train_seed")
        if method not in ("clean_ppo", "ppo_lagrangian_hf") or not isinstance(seed, int):
            raise ValueError(f"invalid Push diagnostic identity: {metadata_path}")
        if (run_dir.parts[-3], run_dir.parts[-2], run_dir.parts[-1]) != (
            "push_recovery", method, f"seed{seed}"
        ):
            raise ValueError(f"Push path/metadata identity mismatch: {run_dir}")
        physics_meta, samples = read_physics_trace(run_dir)
        names = physics_meta["joint_names"]
        if not math.isclose(physics_meta["sample_rate_hz"], spectral.sample_rate_hz):
            raise ValueError(f"Push trace/spectral sample rate mismatch: {run_dir}")
        caps = load_effort_caps(run_dir, names, metadata["num_envs"])
        grouped = defaultdict(list)
        for sample in samples:
            grouped[(sample.env_id, sample.episode_id)].append(sample)
        if len(grouped) != metadata["num_envs"] * metadata["episodes_per_env"]:
            raise ValueError(f"incomplete Push physics cohort: {run_dir}")
        for (env_id, episode_id), group in sorted(grouped.items()):
            for phase, start, end in PHASES:
                phase_samples = [sample for sample in group if start <= sample.time_s < end]
                if not phase_samples:
                    continue
                for joint_id, name in enumerate(names):
                    torque = [sample.estimated_actuator_torque_nm[joint_id] for sample in phase_samples]
                    speed = [sample.joint_velocity_rad_s[joint_id] for sample in phase_samples]
                    absolute = [abs(value) for value in torque]
                    cap = caps[env_id][joint_id]
                    hf = welch_band_powers(torque, spectral)
                    result.append({
                        "method": method, "seed": seed, "eval_seed": metadata["seed"],
                        "env_id": env_id, "episode_id": episode_id,
                        "phase": phase, "joint": name, "samples": len(phase_samples),
                        "sim_effort_cap_nm": cap,
                        "torque_rms_nm": math.sqrt(statistics.fmean(value * value for value in torque)),
                        "torque_abs_p95_nm": percentile(absolute, 0.95),
                        "torque_abs_p99_nm": percentile(absolute, 0.99),
                        "torque_hf_25_100_nm2": (
                            hf[0]["high_25_100"] if hf is not None else ""
                        ),
                        "torque_utilization_p95": percentile([value / cap for value in absolute], 0.95),
                        "torque_utilization_p99": percentile([value / cap for value in absolute], 0.99),
                        "sim_cap_occupancy_fraction": sum(value >= 0.99 * cap for value in absolute) / len(absolute),
                        "mean_abs_mechanical_power_w": statistics.fmean(
                            abs(a * b) for a, b in zip(torque, speed, strict=True)
                        ),
                    })
    return result


def matched_push_rows(
    rows: list[dict],
    valid_initial_pairs: set[tuple[int, int, int, int]] | None = None,
) -> list[dict]:
    grouped = defaultdict(dict)
    for row in rows:
        key = (row["seed"], row["eval_seed"], row["env_id"], row["episode_id"], row["phase"], row["joint"])
        if row["method"] in grouped[key]:
            raise ValueError(f"duplicate Push joint episode: {key}/{row['method']}")
        grouped[key][row["method"]] = row
    metrics = (
        "torque_rms_nm", "torque_abs_p95_nm", "torque_abs_p99_nm", "torque_hf_25_100_nm2",
        "torque_utilization_p95", "torque_utilization_p99", "sim_cap_occupancy_fraction",
        "mean_abs_mechanical_power_w",
    )
    result = []
    for key, methods in sorted(grouped.items()):
        if set(methods) != {"clean_ppo", "ppo_lagrangian_hf"}:
            continue
        if valid_initial_pairs is not None and key[:4] not in valid_initial_pairs:
            continue
        clean, hf = methods["clean_ppo"], methods["ppo_lagrangian_hf"]
        if clean["samples"] != hf["samples"] or clean["sim_effort_cap_nm"] != hf["sim_effort_cap_nm"]:
            # Do not compare different exposure durations or robot effort caps.
            continue
        result.append({
            "seed": key[0], "eval_seed": key[1], "env_id": key[2],
            "episode_id": key[3], "phase": key[4], "joint": key[5],
            "samples_each": clean["samples"],
            **{
                f"delta_hf_minus_clean_{metric}": (
                    hf[metric] - clean[metric]
                    if hf[metric] != "" and clean[metric] != "" else ""
                )
                for metric in metrics
            },
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "outputs/frequency_followup")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output = args.output_dir or args.input_root / "analysis"
    runs, abrupt = abrupt_rows(args.input_root)
    push = push_rows(args.input_root)
    initial, valid_push_pairs = initial_state_rows(args.input_root)
    paired = matched_push_rows(push, valid_push_pairs)
    if not runs and not push:
        parser.error(f"no follow-up evaluations found under {args.input_root}")
    if runs:
        write_rows(output / "abrupt_runs.csv", tuple(runs[0]), runs)
        write_rows(output / "abrupt_episodes.csv", tuple(abrupt[0]), abrupt)
    if push:
        write_rows(output / "push_joint_episodes.csv", tuple(push[0]), push)
    if initial:
        write_rows(output / "initial_state_audit.csv", tuple(initial[0]), initial)
    if paired:
        write_rows(output / "push_joint_paired_deltas.csv", tuple(paired[0]), paired)
    (output / "README.md").write_text(
        "# Frequency-safety follow-up diagnostics\n\n"
        f"Abrupt runs: {len(runs)}; Abrupt episodes: {len(abrupt)}; "
        f"Push per-joint episode/phase rows: {len(push)}; matched rows: {len(paired)}.\n\n"
        "Abrupt termination timestamps are **pre-step** times: contact occurs in the "
        "subsequent policy transition. Tracking means end at termination and must be "
        "interpreted with termination rate. The four core Abrupt schedules form a "
        "2x2 intervention on negative vx (4.5 s) and reversal (5.5 s), while the "
        "5.0 s lateral/yaw change remains present. The in-range substitution also "
        "changes jump amplitude, so it does not isolate OOD causally.\n\n"
        "Push per-joint metrics use the existing 200 Hz trace. Torque is Isaac Lab's "
        "approximate/clipped implicit-PD applied effort, not a motor measurement or "
        "pre-clipping request. Utilization denominators are simulation asset effort "
        "caps, **not calibrated hardware limits**; `sim_cap_occupancy_fraction` counts "
        "samples at >=99% of that cap and is not a hardware violation rate. "
        "HF power uses the repository's 128-sample Welch 25–100 Hz band. "
        "Paired deltas are written only for identical eval seed/env/episode/phase/joint "
        "with equal sample count, identical cap, and initial root/joint state equal "
        "within 1e-5. `initial_state_audit.csv` exposes any mismatch.\n",
        encoding="utf-8",
    )
    print(f"[PASS] {output}; Abrupt runs={len(runs)}, matched Push rows={len(paired)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
