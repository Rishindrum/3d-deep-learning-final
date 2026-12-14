"""Summarize matched-budget simulations and measured typing trajectories for the talk."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def summarize(folder):
    simulation = json.loads((folder / "metrics.json").read_text())
    typing = json.loads((folder / "typing.json").read_text())
    summary = dict(synthetic=simulation, known_key=typing["macro"])
    for name in ("shared", "independent"):
        report = json.loads((folder / f"{name}.json").read_text())
        if report["independent_hands"] != (name == "independent"):
            raise ValueError(f"Incorrect validation drift in {name} report")
        summary[name] = {
            k: report[k] for k in ("validation", "threshold", "broad_threshold", "macro", "paired")
        }
    return summary


def plot(summary, output):
    methods = (
        ("smoothed", "Smoothing", "#66788b"),
        ("zero_prior", "Earlier correction", "#ab6d33"),
        ("weighted", "Pool both hands", "#5046a0"),
        ("per_hand", "Pool each hand separately", "#007972"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), sharey=True)
    fig.subplots_adjust(left=0.076, bottom=0.22, top=0.71, right=0.985, wspace=0.1)
    fig.text(0.035, 0.92, "How far should a key press move the hand?", fontsize=18, weight="bold")
    fig.text(
        0.035,
        0.852,
        "Measured typing trajectories with simulated depth drift   •   6 validation typists   •   5,248 letter onsets",
        fontsize=11,
        color="#455668",
    )
    for ax, condition, title in zip(
        axes,
        ("shared", "independent"),
        ("Both hands drift together", "Each hand drifts independently"),
    ):
        x = np.arange(3)
        for idx, (method, label, color) in enumerate(methods):
            y = [
                summary[condition]["macro"][str(level)][method]["active_median_mm"]
                for level in (0, 6, 12)
            ]
            bars = ax.bar(x + (idx - 1.5) * 0.215, y, 0.195, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=9)
        ax.set_xticks(x, ["0 mm", "6 mm", "12 mm"])
        ax.set_xlabel("Injected depth-error amplitude", labelpad=7)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 8.5)
        ax.grid(axis="y", color="#dbe2e9", linewidth=0.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Mean of active-tip medians (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=10
    )
    fig.savefig(output, dpi=175, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runs/depth_final"))
    parser.add_argument("--output", type=Path, default=Path("docs/depth_ablation.png"))
    args = parser.parse_args()
    summary = summarize(args.folder)
    report_path = args.output.with_name(args.output.stem + "_metrics.json")
    report_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot(summary, args.output)
