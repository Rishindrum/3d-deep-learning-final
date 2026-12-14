"""Plot held-out pose error and downstream agreement for the presentation."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(metrics, output):
    table = metrics["typing_test"]["independent"]["macro"]
    methods = (
        ("smoothed", "Smoothing", "#607387"),
        ("zero_prior", "Earlier conservative rule", "#9a5d27"),
        ("per_hand", "Per-hand weighted pooling", "#006c62"),
    )
    levels = [0, 6, 12]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.75, bottom=0.24, wspace=0.31)
    fig.text(
        0.055,
        0.94,
        "Depth correction improved all six typists under simulated drift",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.055,
        0.875,
        "5,202 letter onsets with measured motion and simulated independent hand drift",
        fontsize=10,
        color="#41536a",
    )
    panels = (
        (
            "active_median_mm",
            1,
            "3D error at the active fingertip",
            "Mean participant median (mm)",
            (0, 8),
        ),
        (
            "joint_at_known_time",
            100,
            "Finger and key agreement",
            "Agreement at logged onsets (%)",
            (35, 70),
        ),
    )
    for ax, (metric, scale, title, ylabel, limits) in zip(axes, panels, strict=True):
        for name, label, color in methods:
            values = [table[str(level)][name][metric] * scale for level in levels]
            ax.plot(levels, values, "o-", color=color, label=label, linewidth=2, markersize=5)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xticks(levels)
        ax.set(xlabel="Injected depth-error amplitude (mm)", ylabel=ylabel, ylim=limits)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dce3e9", alpha=0.9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False, ncol=3, fontsize=9)
    fig.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics", type=Path, default=Path("docs/heldout_and_sensor_metrics.json")
    )
    parser.add_argument("--output", type=Path, default=Path("docs/typing_holdout.png"))
    args = parser.parse_args()
    plot(json.loads(args.metrics.read_text()), args.output)
