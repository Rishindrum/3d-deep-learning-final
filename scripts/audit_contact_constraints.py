"""Audit the 3D effect of correct and corrupted contact instructions in simulation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from handcontact.adapters import ROOT
from handcontact.io import metadata, read, save
from handcontact.optimization import Settings, fit, select
from handcontact.synthetic import generate, ground_truth, observe

FREE = (-1, -1)


def instructions(pairs, cost, centers, truth):
    """Inject reference or corrupted evidence only after generating all pose fits."""
    lookup = {tuple(pair): i for i, pair in enumerate(pairs)}
    rows = {"free": lookup[FREE]}
    digit, part = truth["finger"], truth["region"]
    if digit < 0:
        active = np.flatnonzero(pairs[:, 0] >= 0)
        rows["hover_false_press"] = int(active[cost[active].argmin()])
        return rows
    correct = lookup.get((digit, part))
    if correct is None:
        return rows
    rows["correct"] = correct
    other_part = np.flatnonzero((pairs[:, 0] == digit) & (pairs[:, 1] != part))
    if len(other_part):
        separation = np.linalg.norm(centers[pairs[other_part, 1]] - centers[part], axis=1)
        rows["wrong_target"] = int(other_part[np.lexsort((cost[other_part], separation))[0]])
    other_digit = np.flatnonzero((pairs[:, 1] == part) & (pairs[:, 0] != digit))
    if len(other_digit):
        rows["wrong_digit"] = int(other_digit[cost[other_digit].argmin()])
    return rows


def errors(obs, vertices, clean, digit):
    diff = vertices - clean
    absolute = np.linalg.norm(diff, axis=1)
    return dict(
        tips=float(absolute[obs.hand.tips].mean()),
        mesh=float(absolute.mean()),
        depth=float(np.abs(diff[obs.hand.tips, 2]).mean()),
        active=float(absolute[obs.hand.tips[digit]]) if digit >= 0 else None,
    )


def evaluate(case, settings):
    record, truth = case
    obs = observe(record)
    pairs, cost, params, iterations = fit(obs, settings=settings)
    clean, _ = ground_truth(record, truth)
    digit = truth["finger"]
    measurements = {"initial": errors(obs, obs.hand.vertices, clean, digit)}
    for label, i in instructions(pairs, cost, obs.obj.centers, truth).items():
        # Each score uses the original fit of one hypothesis, with no refitting to labels.
        row = slice(i, i + 1)
        result = select(obs, (pairs[row], cost[row], params[row], iterations), 0, 1)
        measurements[label] = errors(obs, result.vertices, clean, digit)
    return dict(
        id=record["id"],
        family=record["family"],
        group=truth["group"],
        contact=digit >= 0,
        measurements=measurements,
    )


def compare(rows, scenario, anchor):
    vals = [r for r in rows if scenario in r["measurements"]]
    base = [r["measurements"][anchor] for r in vals]
    corrected = [r["measurements"][scenario] for r in vals]
    result = {"n": len(vals)}
    for metric in ("tips", "mesh", "depth", "active"):
        a = np.array([x[metric] for x in base], dtype=float)
        b = np.array([x[metric] for x in corrected], dtype=float)
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.any():
            change = b[valid] - a[valid]
            result[metric] = dict(
                median_reference_mm=float(np.median(a[valid])),
                median_corrected_mm=float(np.median(b[valid])),
                median_paired_change_mm=float(np.median(change)),
                p95_paired_change_mm=float(np.percentile(change, 95)),
                worse_by_over_2_mm=float(np.mean(change > 2)),
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/milestone_1.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/contact_constraint_audit")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    config = read(args.config)
    # Draw a new sample from the original simulator with a fixed seed.
    config.update(seed=42661, per_family=240)
    cases = [(r, t) for r, t in generate(config) if t["split"] == "test"]
    torch.set_num_threads(1)
    compute = partial(evaluate, settings=Settings(steps=config["steps"]))
    args.output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(compute, cases, chunksize=4))
    save(args.output / "cases.jsonl.gz", rows)
    scores = {}
    for group in ["all", *config["families"]]:
        subset = [r for r in rows if group == "all" or r["family"] == group]
        scores[group] = dict(
            n=len(subset),
            contacts=sum(r["contact"] for r in subset),
            comparisons={
                mode: compare(subset, mode, "free")
                for mode in ("correct", "wrong_target", "wrong_digit", "hover_false_press")
            },
            free_vs_initial=compare(subset, "free", "initial"),
        )
    save(
        args.output / "metrics.json", dict(protocol=metadata(config), synthetic=True, groups=scores)
    )
    print(scores["all"])


if __name__ == "__main__":
    main()
