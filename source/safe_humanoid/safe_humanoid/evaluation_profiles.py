"""Simulator-independent, pre-registered Abrupt evaluation interventions.

The profiles change only the held-out command schedule. Training ranges,
rewards, robot configuration, and checkpoint weights remain untouched.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from safe_humanoid.scenarios import ScenarioSpec, SchedulePoint


ABRUPT_PROFILES = (
    "original",
    "id_full",
    "ood_no_reversal",
    "id_no_reversal",
    "id_large_full",
)

PROFILE_DESCRIPTIONS = {
    "original": "Unchanged held-out schedule: negative vx at 4.5 s, 5.0 s turn, 5.5 s reversal.",
    "id_full": "Replace 4.5 s vx=-0.5 with vx=0; retain 5.0/5.5 s changes.",
    "ood_no_reversal": "Keep negative vx and 5.0 s turn; omit the 5.5 s reversal.",
    "id_no_reversal": "Use vx=0 at 4.5 s and omit the 5.5 s reversal.",
    "id_large_full": (
        "Within-range 4.0/4.5 s vx=0->1 jump; retain 5.0/5.5 s changes. "
        "Sensitivity test only: pre-4.5 state and jump direction also change."
    ),
}


def abrupt_profile(scenario: ScenarioSpec, name: str) -> ScenarioSpec:
    """Return a copy with one specified schedule; fail if the base schedule drifts."""

    if scenario.name != "abrupt":
        raise ValueError("Abrupt profiles require the abrupt scenario")
    if name not in ABRUPT_PROFILES:
        raise ValueError(f"unknown Abrupt profile {name!r}")
    expected = {
        4.0: (1.0, 0.0, 0.0),
        4.5: (-0.5, 0.0, 0.0),
        5.0: (0.0, 0.5, 1.0),
        5.5: (0.5, -0.5, -1.0),
    }
    found = {point.time_s: point.command for point in scenario.evaluation}
    if any(found.get(time_s) != command for time_s, command in expected.items()):
        raise ValueError("the base Abrupt schedule changed; review diagnostic profiles")
    points = []
    for point in scenario.evaluation:
        if point.time_s == 5.5 and name in ("ood_no_reversal", "id_no_reversal"):
            continue
        command = point.command
        if point.time_s == 4.5 and name in ("id_full", "id_no_reversal"):
            command = (0.0, 0.0, 0.0)
        if name == "id_large_full" and point.time_s == 4.0:
            command = (0.0, 0.0, 0.0)
        if name == "id_large_full" and point.time_s == 4.5:
            command = (1.0, 0.0, 0.0)
        points.append(SchedulePoint(point.time_s, command))
    return replace(scenario, evaluation=tuple(points))


def schedule_payload(scenario: ScenarioSpec) -> list[dict[str, object]]:
    return [
        {"time_s": point.time_s, "velocity_b": list(point.command)}
        for point in scenario.evaluation
    ]


def schedule_sha256(scenario: ScenarioSpec) -> str:
    payload = json.dumps(schedule_payload(scenario), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
