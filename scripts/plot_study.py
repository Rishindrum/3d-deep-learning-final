"""Plot recorded results using NumPy, SciPy, OpenCV and Matplotlib (no PyTorch)."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handcontact.io import ROOT, dataset, read, rows
from handcontact.synthetic import ground_truth, observe

INK, TEAL, GOLD, RED = "#1c3247", "#00766d", "#ae6000", "#bb3746"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c8d1dc",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def save_plot(fig, path):
    fig.savefig(path, dpi=190, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def performance(out, path):
    names = ["B0", "B1", "B2", "B3", "M1"]
    labels = ["3D nearest", "2D nearest", "3D + rejection", "Direct projection", "Joint refinement"]
    result = [read(out / f"{m}.json")["report"]["all"] for m in names]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.2), layout="constrained")
    metrics = [
        ("accuracy", "Finger + target accuracy", 100, 53),
        ("hover_fp", "False contacts on hovers", 100, 125),
        ("tip_mm", "Median fingertip error", 1, 39),
    ]
    for ax, (key, title, multiplier, limit) in zip(axes, metrics):
        values = [r[key] * multiplier for r in result]
        bars = ax.barh(labels, values, height=0.55, color=[INK] * 4 + [TEAL])
        ax.bar_label(
            bars,
            labels=[f"{v:.1f}" + ("%" if multiplier == 100 else "") for v in values],
            padding=4,
            fontsize=9,
        )
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel("millimeters" if multiplier == 1 else "percent")
        ax.tick_params(axis="y", length=0, labelleft=ax is axes[0])
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Synthetic test set    /    1,800 contacts and 600 hovers", fontsize=14, weight="bold"
    )
    save_plot(fig, path)


def sensitivity(out, path):
    data = read(out / "guitar.json")["results"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), layout="constrained")
    for ax, param, title in zip(
        axes,
        ["scale", "depth_mm", "object_mm"],
        ["Hand scale factor", "Hand depth offset (mm)", "Object y offset (mm)"],
    ):
        for color, method, label in [
            (INK, "B0", "Initial"),
            (GOLD, "B4", "Guitar optimizer"),
            (TEAL, "M1", "Joint refinement"),
        ]:
            trials = [
                r
                for r in data
                if r["method"] == method and r["parameter"] == param and "error" not in r
            ]
            # A fixed index-finger readout keeps the diagnostic comparable after rejection.
            xs = sorted(set(r["value"] for r in trials))
            ys = [np.median([r["index_gap_mm"] for r in trials if r["value"] == x]) for x in xs]
            ax.plot(xs, ys, "o-", color=color, label=label, ms=4)
        ax.set_xlabel(title)
        ax.grid(alpha=0.2)
        ax.set_ylim(bottom=-2)
    axes[0].set_ylabel("Median modeled gap (mm)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Guitar sensitivity    /    index finger across successful fits", fontsize=14, weight="bold"
    )
    save_plot(fig, path)


def examples(out, config, path, requested):
    meta = read(out / "M1.json")
    preds = {}
    for start in range(0, meta["report"]["all"]["n"], 400):
        for p in rows(out / f"M1-{meta['key'][:12]}-{start}.jsonl.gz"):
            preds[p["id"]] = p
    cases = {a["id"]: (a, b) for a, b in dataset(config, out) if a["id"] in preds}
    if requested:
        selected = requested
    else:
        selected = [
            next(
                k
                for k, p in preds.items()
                if p["family"] == family
                and p["active"]
                and p.get("detected")
                and p["correct"] == success
                and (success or p["predicted"][0] == cases[k][1]["finger"])
            )
            for family, success in (("guitar", True), ("keyboard", False), ("buttons", True))
        ]
    fig, axes = plt.subplots(
        1, len(selected), figsize=(4.4 * len(selected), 4), squeeze=False, layout="constrained"
    )
    for ax, sample in zip(axes[0], selected):
        a, b = cases[sample]
        pred = preds[sample]
        obs = observe(a)
        clean, obj = ground_truth(a, b)
        i, j = pred["predicted"]
        m = np.array(pred["motion"])
        hand = obs.hand
        center = hand.vertices.mean(0)
        updated = (
            Rotation.from_rotvec(m[3:6]).apply(hand.points - center) * (1 + m[6]) + center + m[:3]
        )
        if i >= 0:
            updated += hand.weights[i, hand.tips, None] * m[7:]

        def xy(v):
            return ((v - b["center"]) @ b["axes"])[..., :2]

        for k, (c, h) in enumerate(zip(xy(obj.centers), obj.half)):
            color = TEAL if k == b["region"] else RED if k == j else "#bac5d0"
            if h[1] == 0:
                ax.plot(
                    [c[0] - h[0], c[0] + h[0]],
                    [c[1]] * 2,
                    c=color,
                    lw=3 if k in (j, b["region"]) else 1,
                )
            else:
                ax.add_patch(Rectangle(c - h, *2 * h, facecolor=color + "22", edgecolor=color))
        f = b["finger"] if b["finger"] >= 0 else max(i, 0)
        start = xy(hand.points[f])
        end = xy(updated[f])
        actual = xy(clean[hand.tips[f]])
        ax.plot(*np.stack([start, end]).T, c=INK, lw=1)
        ax.scatter(*start, marker="x", s=65, c=INK, label="Initial")
        ax.scatter(*end, facecolor="white", edgecolor=GOLD, s=80, lw=2, label="Refined")
        ax.scatter(*actual, c=TEAL, s=25, label="True tip")
        ax.set_aspect("equal")
        radius = max(38, np.abs([start - actual, end - actual]).max() + 8)
        ax.set(
            xlim=actual[0] + np.array([-radius, radius]),
            ylim=actual[1] + np.array([-radius, radius]),
            xlabel="Object x (mm)",
        )
        label = hand.names[i] if i >= 0 else "hover"
        ax.set_title(
            f"{sample}  ·  {hand.names[f]} tip\nPredicted {label}  /  "
            + ("correct" if pred["correct"] else "miss"),
            fontsize=10,
        )
    axes[0, 0].set_ylabel("Object y (mm)")
    axes[0, 0].legend(loc="lower left", fontsize=7, ncol=3)
    save_plot(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/milestone_1.yaml")
    parser.add_argument("--sample", action="append", help="M1 test ID, repeatable")
    args = parser.parse_args()
    config = read(args.config)
    out = ROOT / config["output"]
    if not args.sample:
        performance(out, out / "performance.png")
        sensitivity(out, out / "sensitivity.png")
    examples(out, config, out / ("sample.png" if args.sample else "examples.png"), args.sample)
