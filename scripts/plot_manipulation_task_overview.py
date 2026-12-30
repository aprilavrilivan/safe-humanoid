#!/usr/bin/env python3
"""Create a four-panel contact-rich manipulation task overview figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
BASE_IMAGE = ROOT / "results" / "illustrations" / "assets" / "manipulation_tasks_base_v1.png"
OUTPUT = ROOT / "results" / "illustrations" / "manipulation_task_overview.png"

BLUE = "#2563EB"
ORANGE = "#F59E0B"
INK = "#172033"


def arrow(ax, start, end, *, width=3.2, curve=0.0):
    """Draw a high-contrast task-motion arrow in axes coordinates."""
    patch = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        connectionstyle=f"arc3,rad={curve}",
        arrowstyle="-|>",
        mutation_scale=19,
        linewidth=width,
        color=BLUE,
        zorder=7,
        path_effects=[pe.Stroke(linewidth=width + 2.2, foreground="white"), pe.Normal()],
    )
    ax.add_patch(patch)


def motion_label(ax, xy, value, *, align="center"):
    ax.text(
        *xy,
        value,
        transform=ax.transAxes,
        ha=align,
        va="center",
        fontsize=12.5,
        weight="semibold",
        color=BLUE,
        zorder=8,
        path_effects=[pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()],
    )


def contact_halo(ax, center, width, height, *, angle=0.0):
    """Mark the small physical interface that makes the task contact rich."""
    ax.add_patch(
        Ellipse(
            center,
            width,
            height,
            angle=angle,
            transform=ax.transAxes,
            fill=False,
            linewidth=3.0,
            edgecolor=ORANGE,
            zorder=6,
            path_effects=[pe.Stroke(linewidth=5.0, foreground="white"), pe.Normal()],
        )
    )


def format_scene(ax, image, title):
    ax.imshow(image, aspect="auto")
    ax.set_axis_off()
    ax.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            fill=False,
            linewidth=0.8,
            edgecolor="#64748B",
            zorder=9,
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
        zorder=10,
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
        2,
        2,
        left=0.025,
        right=0.985,
        bottom=0.025,
        top=0.985,
        wspace=0.04,
        hspace=0.055,
    )
    scenes = [fig.add_subplot(grid[index // 2, index % 2]) for index in range(4)]

    # (a) Translational insertion into a tight-clearance socket.
    format_scene(scenes[0], panels[0], "(a)  Peg Insertion")
    arrow(scenes[0], (0.28, 0.66), (0.28, 0.42))
    motion_label(scenes[0], (0.28, 0.72), "Insert")
    contact_halo(scenes[0], (0.445, 0.195), 0.17, 0.060)

    # (b) Rotational alignment under tooth contact.
    format_scene(scenes[1], panels[1], "(b)  Gear Meshing")
    arrow(scenes[1], (0.62, 0.64), (0.55, 0.47), width=3.0, curve=0.65)
    motion_label(scenes[1], (0.67, 0.69), "Mesh")
    contact_halo(scenes[1], (0.372, 0.285), 0.075, 0.105, angle=-12)

    # (c) Coupled rotation and downward engagement of a threaded pair.
    format_scene(scenes[2], panels[2], "(c)  Nut Threading")
    arrow(scenes[2], (0.62, 0.62), (0.52, 0.46), width=3.0, curve=0.72)
    motion_label(scenes[2], (0.70, 0.68), "Rotate + insert")
    contact_halo(scenes[2], (0.445, 0.345), 0.20, 0.075)

    # (d) Precise placement at the cube-to-cube interface.
    format_scene(scenes[3], panels[3], "(d)  Stack Cube")
    arrow(scenes[3], (0.29, 0.66), (0.29, 0.43))
    motion_label(scenes[3], (0.29, 0.72), "Place")
    contact_halo(scenes[3], (0.445, 0.245), 0.20, 0.060)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
