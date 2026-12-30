#!/usr/bin/env python3
"""Create the four-panel humanoid locomotion task overview figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
BASE_IMAGE = ROOT / "results" / "illustrations" / "assets" / "humanoid_tasks_base_v1.png"
OUTPUT = ROOT / "results" / "illustrations" / "humanoid_locomotion_task_overview.png"

BLUE = "#2563EB"
ORANGE = "#F59E0B"
RED = "#DC2626"
INK = "#172033"
GRID = "#CBD5E1"


def arrow(ax, start, end, color, width=2.8, curve=0.0, zorder=6):
    patch = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        connectionstyle=f"arc3,rad={curve}",
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=width,
        color=color,
        zorder=zorder,
        path_effects=[pe.Stroke(linewidth=width + 2.0, foreground="white"), pe.Normal()],
    )
    ax.add_patch(patch)


def label(ax, xy, value, color=INK, size=12.5, align="left"):
    ax.text(
        *xy,
        value,
        transform=ax.transAxes,
        ha=align,
        va="center",
        fontsize=size,
        weight="semibold",
        color=color,
        zorder=7,
        path_effects=[pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()],
    )


def format_scene(ax, image, title):
    ax.imshow(image, aspect="auto")
    ax.set_axis_off()
    ax.add_patch(
        Rectangle(
            (0, 0), 1, 1, transform=ax.transAxes, fill=False, linewidth=0.8, edgecolor="#64748B"
        )
    )
    ax.text(
        0.018,
        0.965,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=14.0,
        weight="bold",
        color=INK,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        zorder=8,
    )


def command_sparkline(ax, xs, ys, color, *, amplitude=1.0, impulse_x=None):
    """Draw a compact command trace inside the floor area of a scene panel."""
    x0, x1 = 0.055, 0.945
    y0, y1 = 0.045, 0.165
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            transform=ax.transAxes,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor="white",
            edgecolor="none",
            alpha=0.74,
            zorder=4,
        )
    )

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    plot_x = [x0 + (x - xmin) / (xmax - xmin) * (x1 - x0) for x in xs]
    if ymax == ymin:
        plot_y = [(y0 + y1) / 2 for _ in ys]
    else:
        center = (ymin + ymax) / 2
        half_range = (ymax - ymin) / 2
        half_height = (y1 - y0 - 0.036) / 2
        plot_y = [
            (y0 + y1) / 2 + (y - center) / half_range * half_height * amplitude
            for y in ys
        ]
    ax.plot(
        plot_x,
        plot_y,
        transform=ax.transAxes,
        color=color,
        linewidth=3.0,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )

    if impulse_x is not None:
        px = x0 + (impulse_x - xmin) / (xmax - xmin) * (x1 - x0)
        ax.plot(
            [px, px],
            [y0 + 0.015, y1 - 0.015],
            transform=ax.transAxes,
            color=RED,
            linewidth=4.0,
            solid_capstyle="round",
            zorder=6,
        )
def main() -> None:
    image = plt.imread(BASE_IMAGE)
    height, width = image.shape[:2]
    x_mid, y_mid = width // 2, height // 2
    gutter = 8
    panels = [
        image[4 : y_mid - gutter, 4 : x_mid - gutter],
        image[4 : y_mid - gutter, x_mid + gutter : width - 4],
        image[y_mid + gutter : height - 4, 4 : x_mid - gutter],
        image[y_mid + gutter : height - 4, x_mid + gutter : width - 4],
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.8})
    fig = plt.figure(figsize=(14, 9.25), facecolor="white")
    grid = fig.add_gridspec(
        2, 2, left=0.025, right=0.985, bottom=0.025, top=0.985, wspace=0.04, hspace=0.055
    )
    scenes = [fig.add_subplot(grid[index // 2, index % 2]) for index in range(4)]

    # (a) Nominal velocity tracking.
    format_scene(scenes[0], panels[0], "(a)  Nominal Tracking")
    arrow(scenes[0], (0.12, 0.70), (0.38, 0.70), BLUE, width=3.2)
    label(scenes[0], (0.12, 0.79), "Moderate command", BLUE)
    command_sparkline(
        scenes[0],
        [0, 0, 10, 10, 20],
        [0.35, 0.35, 0.35, 0.62, 0.62],
        BLUE,
        amplitude=0.42,
    )

    # (b) Aggressive velocity tracking.
    format_scene(scenes[1], panels[1], "(b)  Aggressive Tracking")
    arrow(scenes[1], (0.09, 0.70), (0.46, 0.70), BLUE, width=4.1)
    label(scenes[1], (0.09, 0.79), "Large, fast command", BLUE)
    command_sparkline(
        scenes[1],
        [0, 0, 5, 5, 10, 10, 15, 15, 20],
        [0.72, 0.72, 0.72, -0.62, -0.62, 0.94, 0.94, -0.84, -0.84],
        BLUE,
        amplitude=1.0,
    )

    # (c) Abrupt command-change tracking.
    format_scene(scenes[2], panels[2], "(c)  Abrupt Command Change")
    scenes[2].plot(
        [0.10, 0.22, 0.28, 0.34, 0.40],
        [0.68, 0.68, 0.76, 0.60, 0.68],
        transform=scenes[2].transAxes,
        color=BLUE,
        linewidth=3.5,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=6,
        path_effects=[pe.Stroke(linewidth=5.5, foreground="white"), pe.Normal()],
    )
    arrow(scenes[2], (0.40, 0.68), (0.50, 0.68), BLUE, width=3.5)
    label(scenes[2], (0.10, 0.79), "Rapid switching", BLUE)
    command_sparkline(
        scenes[2],
        [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10],
        [0.7, 0.7, -0.8, -0.8, 0.9, 0.9, -0.5, -0.5, 0.8, 0.8,
         -0.9, -0.9, 0.5, 0.5, -0.7, -0.7, 0.9, 0.9, -0.6, -0.6],
        BLUE,
        amplitude=0.68,
    )

    # (d) Push-recovery tracking.
    format_scene(scenes[3], panels[3], "(d)  Push Recovery")
    arrow(scenes[3], (0.10, 0.70), (0.34, 0.70), BLUE, width=3.2)
    label(scenes[3], (0.10, 0.79), "Normal command", BLUE)
    arrow(scenes[3], (0.17, 0.42), (0.49, 0.55), RED, width=4.8)
    label(scenes[3], (0.16, 0.32), "External lateral push", RED)
    command_sparkline(
        scenes[3],
        [0, 20],
        [0.5, 0.5],
        BLUE,
        impulse_x=5,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
