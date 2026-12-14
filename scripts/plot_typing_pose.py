"""Plot fingertip recovery and correction risk for the typing experiment."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(report, output):
    models = [
        ("smoothed", "Smoothing", "#64748b"),
        ("gaussian", "Always allow correction", "#bb6236"),
        ("zero_prior", "Allow no correction", "#006e6d"),
        ("oracle", "Logged key and proxy digit", "#6454a3"),
    ]
    amplitudes = sorted(map(int, report["macro"]))
    x = np.arange(len(amplitudes))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.25), layout="constrained")
    for ax, metric, scale, title, label in (
        (
            axes[0],
            "active_median_mm",
            1,
            "Active fingertip error",
            "Mean of participant medians (mm)",
        ),
        (
            axes[1],
            "harmful_fraction",
            100,
            "Corrections that worsen error by >2 mm",
            "Share of letter onsets (%)",
        ),
    ):
        subset = models if metric == "active_median_mm" else models[1:]
        for model, name, color in subset:
            y = [scale * report["macro"][str(depth)][model][metric] for depth in amplitudes]
            ax.plot(x, y, "o-", color=color, linewidth=2.2, label=name)
        ax.set_xticks(x, amplitudes)
        ax.set_xlabel("Injected depth-error amplitude (mm)")
        ax.set_ylabel(label)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("3D fingertip recovery on measured typing motion", fontsize=15, fontweight="bold")
    fig.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("runs/typing_pose/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/typing_pose.png"))
    args = parser.parse_args()
    plot(json.loads(args.metrics.read_text()), args.output)
