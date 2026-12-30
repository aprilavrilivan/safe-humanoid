"""Portable experiment naming, checkpoint discovery, and resume validation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping


CHECKPOINT_PATTERN = re.compile(r"^model_(\d+)\.pt$")


def experiment_method(
    reward_profile: str,
    *,
    ppo_lagrangian: bool,
    action_projection: str,
    safe_profile: str | None = None,
) -> str:
    """Return one stable method identifier for metadata, plots, and W&B."""

    projection = action_projection != "off"
    if ppo_lagrangian:
        base = safe_profile or "ppo_lagrangian"
        return f"{base}_projection" if projection else base
    base = f"{reward_profile}_reward_ppo" if reward_profile != "clean" else "clean_ppo"
    return f"{base}_projection" if projection else base


def checkpoint_iteration(path: str | Path) -> int:
    match = CHECKPOINT_PATTERN.fullmatch(Path(path).name)
    if match is None:
        raise ValueError(f"checkpoint must be named model_<iteration>.pt: {path}")
    return int(match.group(1))


def latest_checkpoint(run_dir: str | Path) -> Path | None:
    candidates = []
    for path in Path(run_dir).glob("model_*.pt"):
        try:
            candidates.append((checkpoint_iteration(path), path))
        except ValueError:
            continue
    return max(candidates, default=(None, None), key=lambda item: item[0])[1]


def load_metadata(run_dir: str | Path) -> dict:
    path = Path(run_dir) / "metadata.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"training metadata must be an object: {path}")
    return payload


def validate_resume_metadata(existing: Mapping, expected: Mapping) -> None:
    """Reject resume attempts that would silently change the training contract."""

    mismatches = [
        key for key, value in expected.items()
        if existing.get(key) != value
    ]
    if mismatches:
        details = ", ".join(
            f"{key}: existing={existing.get(key)!r}, requested={expected[key]!r}"
            for key in mismatches
        )
        raise ValueError(f"resume training contract mismatch ({details})")


def validate_evaluation_artifacts(
    run_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    num_envs: int | None = None,
    episodes_per_env: int | None = None,
    require_safety: bool = True,
    require_video: bool = False,
) -> tuple[bool, str]:
    """Validate policy episodes plus optional physics-rate safety and video artifacts."""

    directory = Path(run_dir)
    required_names = ["metadata.json", "summary.json"]
    if require_safety:
        required_names.append("safety_summary.json")
    paths = {name: directory / name for name in required_names}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        return False, f"missing {', '.join(missing)}"
    try:
        metadata = json.loads(paths["metadata.json"].read_text(encoding="utf-8"))
        summary = json.loads(paths["summary.json"].read_text(encoding="utf-8"))
        safety = (
            json.loads(paths["safety_summary.json"].read_text(encoding="utf-8"))
            if require_safety else None
        )
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"unreadable evaluation JSON: {exc}"
    payloads = (metadata, summary, safety) if require_safety else (metadata, summary)
    if not all(isinstance(payload, dict) for payload in payloads):
        return False, "evaluation JSON root must be an object"
    if checkpoint is not None:
        recorded = metadata.get("checkpoint")
        if not isinstance(recorded, str) or Path(recorded).resolve() != Path(checkpoint).resolve():
            return False, "checkpoint mismatch"

    def non_negative_number(mapping: Mapping, key: str) -> float | None:
        value = mapping.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            return None
        return float(value)

    samples = non_negative_number(summary, "samples")
    transitions = non_negative_number(summary, "time_cost_transitions")
    terminations = non_negative_number(summary, "terminations")
    timeouts = non_negative_number(summary, "timeouts")
    if samples is None or samples <= 0:
        return False, "summary has no policy samples"
    if transitions is None or transitions != samples:
        return False, "time-cost transition count does not match policy samples"
    if metadata.get("frequency_cost_contract") is not None:
        frequency_transitions = non_negative_number(summary, "frequency_cost_transitions")
        if frequency_transitions != samples:
            return False, "frequency-cost transition count does not match policy samples"
    if terminations is None or timeouts is None:
        return False, "invalid completed-episode counts"
    expected_episodes = None
    if num_envs is not None and episodes_per_env is not None:
        expected_episodes = num_envs * episodes_per_env
        if terminations + timeouts != expected_episodes:
            return False, "completed-episode count does not match the evaluation contract"

    if require_safety:
        temporal = safety.get("temporal_aggregate")
        frequency = safety.get("frequency_aggregate")
        if not isinstance(temporal, dict) or not isinstance(frequency, dict):
            return False, "missing safety aggregates"
        physics_samples = non_negative_number(temporal, "physics_samples")
        if physics_samples is None or physics_samples <= 0:
            return False, "safety summary has no physics samples"
        if expected_episodes is not None:
            for aggregate in (temporal, frequency):
                count = non_negative_number(aggregate, "episode_count")
                if count != expected_episodes:
                    return False, "safety episode count does not match the evaluation contract"
    if require_video and not any((directory / "videos").glob("*.mp4")):
        return False, "missing evaluation video"
    return True, "complete"
