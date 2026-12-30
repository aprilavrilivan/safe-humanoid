"""Extract local TensorBoard and held-out trace diagnostics for frequency-safe G1.

The exported TensorBoard files contain TFRecord-encoded protobuf Events.  This
script reads only scalar summaries using the Python standard library, so the
diagnostic remains reproducible on a laptop without Isaac Sim or TensorBoard.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import struct
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPORT = ROOT / "artifacts/remote_exports/frequency-safe-v1-final-20261024"
METHODS = ("ppo_lagrangian_hf", "ppo_lagrangian_load_hf")
TRAIN_TAGS = (
    "Safe/load/lagrange_multiplier",
    "Safe/hf/lagrange_multiplier",
    "Safe/load/rollout_mean_step_cost",
    "Safe/hf/rollout_mean_step_cost",
    "Safe/load/constraint_gap",
    "Safe/hf/constraint_gap",
    "Safe/load/cost_budget",
    "Safe/hf/cost_budget",
    "Train/mean_episode_length",
    "Train/mean_reward",
    "Episode_Termination/base_contact",
    "Loss/entropy",
    "Loss/value_function",
    "Loss/cost_value_function",
    "Loss/surrogate",
    "Policy/mean_noise_std",
)
COMMAND_EVENTS = (4.0, 4.5, 5.0, 5.5, 8.0)
PUSH_PHASES = (("pre", 1.0, 4.5), ("recovery", 5.0, 7.0), ("post", 8.0, 18.0))


def _varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while offset < len(data) and shift < 70:
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7
    raise ValueError("invalid or truncated protobuf varint")


def _fields(data: bytes):
    offset = 0
    while offset < len(data):
        key, offset = _varint(data, offset)
        field, wire = key >> 3, key & 7
        if field == 0:
            raise ValueError("protobuf field zero is invalid")
        if wire == 0:
            value, offset = _varint(data, offset)
        elif wire == 1:
            value = data[offset : offset + 8]
            offset += 8
        elif wire == 2:
            size, offset = _varint(data, offset)
            value = data[offset : offset + size]
            offset += size
        elif wire == 5:
            value = data[offset : offset + 4]
            offset += 4
        else:
            raise ValueError(f"unsupported protobuf wire type: {wire}")
        if offset > len(data):
            raise ValueError("truncated protobuf field")
        yield field, wire, value


def _tensor_scalar(data: bytes) -> float | None:
    """Read a scalar TensorProto when a writer uses tensor instead of simple_value."""
    dtype = None
    content = None
    scalars: list[float] = []
    for field, wire, value in _fields(data):
        if field == 1 and wire == 0:
            dtype = value
        elif field == 4 and wire == 2:
            content = value
        elif field == 5 and wire == 5:
            scalars.append(struct.unpack("<f", value)[0])
        elif field == 6 and wire == 1:
            scalars.append(struct.unpack("<d", value)[0])
    if len(scalars) == 1:
        return scalars[0]
    if content is not None and dtype == 1 and len(content) == 4:
        return struct.unpack("<f", content)[0]
    if content is not None and dtype == 2 and len(content) == 8:
        return struct.unpack("<d", content)[0]
    return None


def _summary_scalars(data: bytes):
    for field, wire, encoded_value in _fields(data):
        if field != 1 or wire != 2:
            continue
        tag = None
        scalar = None
        for number, kind, value in _fields(encoded_value):
            if number == 1 and kind == 2:
                tag = value.decode("utf-8")
            elif number == 2 and kind == 5:
                scalar = struct.unpack("<f", value)[0]
            elif number == 8 and kind == 2:
                scalar = _tensor_scalar(value)
        if tag is not None and scalar is not None and math.isfinite(scalar):
            yield tag, scalar


def event_scalars(path: Path):
    with path.open("rb") as handle:
        while header := handle.read(12):
            if len(header) != 12:
                raise ValueError(f"truncated TensorBoard record header: {path}")
            length = struct.unpack("<Q", header[:8])[0]
            if length > 50_000_000:
                raise ValueError(f"implausible TensorBoard record length: {path}")
            data = handle.read(length)
            trailer = handle.read(4)
            if len(data) != length or len(trailer) != 4:
                raise ValueError(f"truncated TensorBoard record: {path}")
            step = None
            summaries = []
            for field, wire, value in _fields(data):
                if field == 2 and wire == 0:
                    step = int(value)
                elif field == 5 and wire == 2:
                    summaries.append(value)
            if step is not None:
                for summary in summaries:
                    for tag, scalar in _summary_scalars(summary):
                        yield step, tag, scalar


def _read_trace(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def _csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _run_name(scenario: str, method: str, seed: int) -> str:
    return f"{scenario}_{method}_seed{seed}"


def collect_training(export: Path) -> list[dict]:
    train_root = export / "logs/rsl_rl/safe_matrix/frequency-safe-v1"
    rows = []
    for method in METHODS:
        for seed in range(3):
            run = train_root / _run_name("abrupt", method, seed)
            event_files = sorted(run.glob("events.out.tfevents.*"))
            if not event_files:
                raise FileNotFoundError(f"no TensorBoard events in {run}")
            seen: dict[tuple[int, str], float] = {}
            for file in event_files:
                for step, tag, value in event_scalars(file):
                    if tag in TRAIN_TAGS:
                        seen[step, tag] = value
            config = json.loads((run / "safe_rl_config.json").read_text(encoding="utf-8"))
            budgets = {item["name"]: float(item["average_cost_budget"]) for item in config["constraints"]}
            for name, budget in budgets.items():
                observed = [value for (step, tag), value in seen.items() if tag == f"Safe/{name}/cost_budget"]
                if not observed or any(not math.isclose(value, budget, rel_tol=1e-6, abs_tol=1e-8) for value in observed):
                    raise ValueError(f"logged {name} budget disagrees with {run / 'safe_rl_config.json'}")
            for (step, tag), value in sorted(seen.items()):
                rows.append({
                    "method": method,
                    "seed": seed,
                    "iteration": step,
                    "tag": tag,
                    "value": value,
                })
    return rows


def collect_terminations(export: Path) -> list[dict]:
    eval_root = export / "outputs/safe_matrix/frequency-safe-v1"
    rows = []
    for method in METHODS:
        for seed in range(3):
            trace = eval_root / _run_name("abrupt", method, seed) / "abrupt/trace.csv"
            if not trace.is_file():
                raise FileNotFoundError(trace)
            episodes = set()
            terminal = set()
            for row in _read_trace(trace):
                key = (int(row["env_id"]), int(row["episode_id"]))
                episodes.add(key)
                if row["terminated"] == "True":
                    if key in terminal:
                        raise ValueError(f"duplicate terminal event in {trace}: {key}")
                    terminal.add(key)
                    time = float(row["time_s"])
                    preceding_event = max((event for event in COMMAND_EVENTS if event <= time), default=0.0)
                    rows.append({
                        "method": method,
                        "seed": seed,
                        "env_id": key[0],
                        "episode_id": key[1],
                        "time_s": time,
                        "command_vx_m_s": float(row["command_vx_m_s"]),
                        "command_vy_m_s": float(row["command_vy_m_s"]),
                        "command_wz_rad_s": float(row["command_wz_rad_s"]),
                        "last_command_change_s": preceding_event,
                        "seconds_since_change": time - preceding_event,
                        "torque_rms_nm": float(row["joint_torque_rms_nm"]),
                        "upright_alignment": float(row["upright_alignment"]),
                    })
            if len(episodes) != 20:
                raise ValueError(f"expected 20 episodes in {trace}, found {len(episodes)}")
            summary = json.loads((trace.parent / "summary.json").read_text(encoding="utf-8"))
            if len(terminal) != summary["terminations"]:
                raise ValueError(f"trace termination count disagrees with summary in {trace.parent}")
    return rows


def collect_push_phases(export: Path) -> list[dict]:
    eval_root = export / "outputs/safe_matrix/frequency-safe-v1"
    rows = []
    for seed in range(3):
        trace = eval_root / _run_name("push_recovery", "ppo_lagrangian_hf", seed) / "push_recovery/trace.csv"
        if not trace.is_file():
            raise FileNotFoundError(trace)
        totals = defaultdict(lambda: [0.0, 0.0, 0])
        for row in _read_trace(trace):
            time = float(row["time_s"])
            for phase, start, stop in PUSH_PHASES:
                if start <= time < stop:
                    total = totals[phase]
                    total[0] += float(row["joint_torque_rms_nm"])
                    total[1] += float(row["absolute_mechanical_power_w"])
                    total[2] += 1
                    break
        for phase, start, stop in PUSH_PHASES:
            torque, power, count = totals[phase]
            if count == 0:
                raise ValueError(f"missing {phase} samples in {trace}")
            expected = round((stop - start) * 50 * 20)
            if count != expected:
                raise ValueError(f"expected {expected} {phase} policy samples in {trace}, found {count}")
            rows.append({
                "method": "ppo_lagrangian_hf",
                "seed": seed,
                "phase": phase,
                "start_s": start,
                "stop_s": stop,
                "policy_samples": count,
                "mean_step_joint_torque_rms_nm": torque / count,
                "mean_step_absolute_mechanical_power_w": power / count,
            })
    return rows


def summarize_training(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int, str], list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"], row["seed"], row["tag"]].append(
            (row["iteration"], row["value"])
        )
    summary = []
    for (method, seed, tag), series in sorted(grouped.items()):
        series.sort()
        late = [value for step, value in series if step >= 1250]
        first = [value for step, value in series if step < 250]
        summary.append({
            "method": method,
            "seed": seed,
            "tag": tag,
            "points": len(series),
            "first_iteration": series[0][0],
            "last_iteration": series[-1][0],
            "first_250_mean": sum(first) / len(first) if first else "",
            "last_250_mean": sum(late) / len(late) if late else "",
            "last_value": series[-1][1],
            "maximum": max(value for _, value in series),
        })
    return summary


def _svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#263238} .title{font-size:25px;font-weight:700} .panel{font-size:17px;font-weight:700} .tick{font-size:12px;fill:#64748b} .note{font-size:13px;fill:#475569}</style>',
    ]


def _svg_text(x: float, y: float, label: str, *, cls: str = "tick", anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{html.escape(label)}</text>'


def _svg_save(lines: list[str], path: Path) -> None:
    path.write_text("\n".join((*lines, "</svg>", "")), encoding="utf-8")
    try:
        command = ["magick"]
        for font in (
            Path("/System/Library/Fonts/Helvetica.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ):
            if font.is_file():
                command.extend(("-font", str(font)))
                break
        command.extend(("-background", "white", "-density", "160", str(path), str(path.with_suffix(".png"))))
        subprocess.run(
            command,
            check=True, timeout=45, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"[WARN] SVG retained but PNG conversion failed for {path.name}: {exc}")


def _binned_series(training: list[dict], method: str, seed: int, tag: str, width: int = 25):
    bins: dict[int, list[float]] = defaultdict(list)
    for row in training:
        if row["method"] == method and row["seed"] == seed and row["tag"] == tag:
            bins[row["iteration"] // width].append(row["value"])
    return [(key * width + width / 2, sum(values) / len(values)) for key, values in sorted(bins.items())]


def _svg_segments(lines: list[str], points: list[tuple[float, float]], color: str, width: float, opacity: float = 1.0) -> None:
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        length = math.hypot(x2 - x1, y2 - y1)
        if length == 0:
            continue
        nx = -(y2 - y1) / length * width / 2
        ny = (x2 - x1) / length * width / 2
        corners = (
            (x1 + nx, y1 + ny), (x2 + nx, y2 + ny),
            (x2 - nx, y2 - ny), (x1 - nx, y1 - ny),
        )
        encoded = " ".join(f"{x:.1f},{y:.1f}" for x, y in corners)
        lines.append(
            f'<polygon points="{encoded}" fill="{color}" opacity="{opacity}"/>'
        )


def _training_panel(
    lines: list[str], training: list[dict], x: int, y: int, title: str,
    tag: str, minimum: float, maximum: float, *, budget: float | None = None,
) -> None:
    width, height = 670, 255
    left, top, right, bottom = x + 62, y + 38, x + width - 20, y + height - 38
    lines.append(_svg_text(x, y + 18, title, cls="panel"))
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = bottom - fraction * (bottom - top)
        lines.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(_svg_text(left - 8, yy + 4, f"{minimum + fraction * (maximum - minimum):.3g}", anchor="end"))
    for step in (0, 500, 1000, 1500):
        xx = left + step / 1500 * (right - left)
        lines.append(_svg_text(xx, bottom + 21, str(step), anchor="middle"))
    if budget is not None:
        yy = bottom - (budget - minimum) / (maximum - minimum) * (bottom - top)
        lines.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6 5"/>')
        lines.append(_svg_text(right - 2, yy - 5, "budget", cls="note", anchor="end"))
    for method, color in ((METHODS[0], "#2563eb"), (METHODS[1], "#c05b20")):
        seed_series = []
        for seed in range(3):
            series = _binned_series(training, method, seed, tag)
            if not series:
                continue
            seed_series.append(series)
            points = [
                (left + step / 1500 * (right-left), bottom - (value-minimum)/(maximum-minimum)*(bottom-top))
                for step, value in series
            ]
            _svg_segments(lines, points, color, 1.2, 0.28)
        if seed_series:
            grouped = defaultdict(list)
            for series in seed_series:
                for step, value in series:
                    grouped[step].append(value)
            points = [
                (left + step / 1500 * (right-left), bottom - (sum(values)/len(values)-minimum)/(maximum-minimum)*(bottom-top))
                for step, values in sorted(grouped.items())
            ]
            _svg_segments(lines, points, color, 2.4)


def plot_training(training: list[dict], output: Path) -> None:
    lines = _svg_header(1490, 980)
    lines.append(_svg_text(58, 48, "Abrupt training dynamics, 3 seeds per method", cls="title"))
    lines.append('<rect x="900" y="37" width="30" height="5" fill="#2563eb"/>')
    lines.append(_svg_text(937, 44, "HF only", cls="note"))
    lines.append('<rect x="1020" y="37" width="30" height="5" fill="#c05b20"/>')
    lines.append(_svg_text(1057, 44, "Load + HF", cls="note"))
    panels = (
        (60, 85, "HF dual multiplier", "Safe/hf/lagrange_multiplier", 0, 0.6, None),
        (790, 85, "Load dual multiplier", "Safe/load/lagrange_multiplier", 0, 0.08, None),
        (60, 365, "HF rollout cost", "Safe/hf/rollout_mean_step_cost", 0, 0.035, 0.012602788223750317),
        (790, 365, "Load rollout cost", "Safe/load/rollout_mean_step_cost", 0, 0.14, 0.09826668050598633),
        (60, 645, "Training episode length (steps)", "Train/mean_episode_length", 0, 1000, None),
        (790, 645, "Policy entropy", "Loss/entropy", 45, 60, None),
    )
    for x, y, title, tag, minimum, maximum, budget in panels:
        _training_panel(lines, training, x, y, title, tag, minimum, maximum, budget=budget)
    lines.append(_svg_text(58, 953, "Thin lines: each seed. Thick lines: seed mean. Curves are averaged in 25-iteration bins.", cls="note"))
    _svg_save(lines, output / "abrupt_training_dynamics.svg")


def plot_termination_events(events: list[dict], output: Path) -> None:
    lines = _svg_header(1280, 580)
    lines.append(_svg_text(52, 48, "Abrupt held-out torso-contact timing", cls="title"))
    left, right, top, bottom = 185, 1210, 105, 475
    xmin, xmax = 3.5, 6.5
    scale_x = lambda t: left + (t - xmin) / (xmax - xmin) * (right - left)
    for second in (3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5):
        xx = scale_x(second)
        lines.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{bottom}" stroke="#e2e8f0"/>')
        lines.append(_svg_text(xx, bottom + 24, f"{second:.1f}", anchor="middle"))
    for second, label in ((4.0, "vx 1.0"), (4.5, "vx -0.5 (OOD)"), (5.0, "vy 0.5, yaw 1"), (5.5, "vy -0.5, yaw -1")):
        xx = scale_x(second)
        lines.append(f'<line x1="{xx:.1f}" y1="{top-14}" x2="{xx:.1f}" y2="{bottom}" stroke="#94a3b8" stroke-dasharray="5 5"/>')
        lines.append(_svg_text(xx + 4, top - 20, label, cls="note"))
    for index, method in enumerate(METHODS):
        color = "#2563eb" if index == 0 else "#c05b20"
        for seed in range(3):
            base_y = 150 + (index * 3 + seed) * 55
            matches = [row for row in events if row["method"] == method and row["seed"] == seed]
            lines.append(_svg_text(left - 16, base_y + 4, f"{'HF' if index == 0 else 'Load+HF'} seed {seed}: {len(matches)}/20", cls="note", anchor="end"))
            lines.append(f'<line x1="{left}" y1="{base_y}" x2="{right}" y2="{base_y}" stroke="#f1f5f9"/>')
            for row in matches:
                jitter = ((row["env_id"] * 5 + row["episode_id"]) - 9.5) * 1.3
                lines.append(f'<circle cx="{scale_x(row["time_s"]):.1f}" cy="{base_y + jitter:.1f}" r="4.3" fill="{color}" opacity="0.7"/>')
    lines.append(_svg_text((left + right) / 2, 533, "Episode time (s); each dot is one early termination", cls="note", anchor="middle"))
    _svg_save(lines, output / "abrupt_heldout_failure_timing.svg")


def plot_push_phases(phases: list[dict], output: Path) -> None:
    lines = _svg_header(950, 560)
    lines.append(_svg_text(52, 52, "HF-only push-recovery: torque across episode phases", cls="title"))
    left, right, top, bottom = 170, 855, 120, 440
    xs = {"pre": 250, "recovery": 510, "post": 770}
    for y_value in (0, 20, 40, 60, 80):
        yy = bottom - y_value / 80 * (bottom - top)
        lines.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        lines.append(_svg_text(left - 13, yy + 4, str(y_value), anchor="end"))
    for phase, label in (("pre", "Pre-push 1-4.5 s"), ("recovery", "Recovery 5-7 s"), ("post", "Post 8-18 s")):
        lines.append(_svg_text(xs[phase], bottom + 25, label, cls="note", anchor="middle"))
    for seed, color in ((0, "#2563eb"), (1, "#c05b20"), (2, "#059669")):
        values = {row["phase"]: row["mean_step_joint_torque_rms_nm"] for row in phases if row["seed"] == seed}
        points = [(xs[phase], bottom - values[phase]/80*(bottom-top)) for phase in ("pre", "recovery", "post")]
        _svg_segments(lines, points, color, 2.7)
        for phase in ("pre", "recovery", "post"):
            yy = bottom - values[phase] / 80 * (bottom - top)
            lines.append(f'<circle cx="{xs[phase]}" cy="{yy:.1f}" r="5.5" fill="{color}"/>')
        lines.append(f'<circle cx="{650 + seed*70}" cy="74" r="5" fill="{color}"/>')
        lines.append(_svg_text(661 + seed*70, 79, f"s{seed}", cls="note"))
    lines.append(_svg_text(58, 305, "Mean step torque RMS (Nm)", cls="note"))
    lines.append(_svg_text(58, 515, "20 held-out episodes per seed. All three seeds survive the full 20 s.", cls="note"))
    _svg_save(lines, output / "push_hf_phase_torque.svg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "artifacts/analysis/frequency_safe_diagnostics_20261104",
    )
    args = parser.parse_args()
    export = args.export.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    training = collect_training(export)
    terminations = collect_terminations(export)
    push_phases = collect_push_phases(export)
    summary = summarize_training(training)
    _csv(output / "abrupt_training_scalars.csv", ("method", "seed", "iteration", "tag", "value"), training)
    _csv(output / "abrupt_training_summary.csv", (
        "method", "seed", "tag", "points", "first_iteration", "last_iteration",
        "first_250_mean", "last_250_mean", "last_value", "maximum",
    ), summary)
    _csv(output / "abrupt_termination_events.csv", (
        "method", "seed", "env_id", "episode_id", "time_s", "command_vx_m_s",
        "command_vy_m_s", "command_wz_rad_s", "last_command_change_s",
        "seconds_since_change", "torque_rms_nm", "upright_alignment",
    ), terminations)
    _csv(output / "push_hf_phase_summary.csv", (
        "method", "seed", "phase", "start_s", "stop_s", "policy_samples",
        "mean_step_joint_torque_rms_nm", "mean_step_absolute_mechanical_power_w",
    ), push_phases)
    plot_training(training, output)
    plot_termination_events(terminations, output)
    plot_push_phases(push_phases, output)
    print(json.dumps({
        "training_scalar_rows": len(training),
        "training_tags": sorted({row["tag"] for row in training}),
        "termination_events": len(terminations),
        "push_phase_rows": len(push_phases),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
