"""Run the prespecified development comparison, never opening test recordings."""
import json
import platform
from string import ascii_uppercase

import numpy as np
import pandas as pd
import scipy
import torch

from .data import FPS, PILOT, dump, prepare
from .metrics import choose_threshold, evaluate, match, ranked, supported
from .model import (METHODS, SEED, STEP_MS, Observation, Plane, Tracks, fit_models,
                    predict, sample_training)


def export(path, recording, rows):
    with path.open("w") as fp:
        for score, time, key, digit in rows:
            row = dict(recording_id=recording, time_ms=float(time),
                       hand="LR"[int(digit)//5], digit=int(digit)%5+1,
                       target_id=ascii_uppercase[int(key)], score=float(score))
            fp.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def summarize(people, tolerance):
    macro = {}
    for method in METHODS:
        rows = [p[str(tolerance)][method] for p in people.values()]
        macro[method] = {}
        for name in ("ap", "precision", "recall", "fp_min", "median_ms",
                     "joint_recall", "fp_min_at_40"):
            values = [r[name] for r in rows]
            macro[method][name] = None if None in values else float(np.mean(values))
    return macro


def run(directory, out, download, smoke):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    keys, split = prepare(directory, out, download, smoke)
    train = [PILOT] if smoke else split["train"]
    validation = [PILOT] if smoke else split["validation"]

    def observe(p):
        return Observation.read(out / "observations" / f"{p}.npz")

    def reference(p):
        with np.load(out / "references" / f"{p}.npz") as data:
            return data["events"]

    plane = Plane.fit(keys, observe(PILOT))
    report = dict(smoke=smoke, seed=SEED, python=platform.python_version(),
                  versions={m.__name__: m.__version__ for m in (np, pd, scipy, torch)},
                  pitch_mm=plane.pitch, normal=plane.basis[:, 2].tolist(),
                  training={}, people={}, macro={})
    samples = {}
    for i, p in enumerate(train):
        tr = Tracks(observe(p), plane)
        refs = reference(p)
        kept = supported(tr, refs)
        x, y = sample_training(tr, kept, SEED+i)
        samples[p] = x, y
        report["training"][p] = dict(rows=len(y), positives=int(y.sum()), events=len(kept),
                                     excluded=len(refs)-len(kept), ticks=len(tr.t),
                                     supported_ticks=int(tr.valid.sum()))
    # Smoke uses in-sample predictions purely as a wiring test.
    folds = [train] if smoke else [train[i::3] for i in range(3)]
    report["held_out_folds"] = [] if smoke else folds
    curves = {m: [] for m in METHODS}
    for fold in folds:
        print("Calibrating", fold, flush=True)
        models = fit_models([samples[p] for p in train if smoke or p not in fold],
                            epochs=1 if smoke else 10)
        for p in fold:
            tr = Tracks(observe(p), plane)
            predictions, _ = predict(tr, models)
            refs = supported(tr, reference(p))
            for m in METHODS:
                curves[m].append(match(ranked(predictions[m]), refs, 50)[0])
    thresholds = {m: choose_threshold(curves[m]) for m in METHODS}
    report["thresholds"] = thresholds
    print("Training calibration", thresholds, flush=True)
    if not smoke:
        models = fit_models(list(samples.values()))
    torch.save({m: net.state_dict() for m, net in models.items()}, out / "weights.pt")
    for p in validation:
        tr = Tracks(observe(p), plane)
        predictions, mask = predict(tr, models)
        folder = out / "predictions" / p
        folder.mkdir(exist_ok=True, parents=True)
        rows = {m: ranked(predictions[m]) for m in METHODS}
        for m in METHODS:
            export(folder / f"{m}.jsonl", p + "_01", rows[m])
        refs = reference(p)
        kept = supported(tr, refs)
        tick = np.rint(kept[:, 0] / STEP_MS).astype(int)
        covered = mask[tick, kept[:, 1]]
        minutes = float(tr.valid.sum() / FPS / 60)
        person = dict(minutes=minutes, excluded_ticks=int((~tr.valid).sum()),
                      events=len(kept), excluded_events=len(refs)-len(kept),
                      labeled=int((kept[:, 2] >= 0).sum()), covered=int(covered.sum()),
                      coverage=float(covered.mean()), peaks={m: len(rows[m]) for m in METHODS})
        for tol in (50, 100):
            person[str(tol)] = {m: evaluate(rows[m], kept, minutes, thresholds[m]["cutoff"], tol)
                                for m in METHODS}
        report["people"][p] = person
        print("Scored", p, "events", len(kept), flush=True)
    for tol in (50, 100):
        report["macro"][str(tol)] = summarize(report["people"], tol)
    main = report["macro"]["50"]
    baseline = max(("nearest", "down_up", "single"), key=lambda m: main[m]["ap"])
    delta = {p: {m: v["50"]["ordered"]["ap"] - v["50"][m]["ap"] for m in METHODS[:-1]}
             for p, v in report["people"].items()}
    report["paired_ap"] = delta
    if not smoke:
        gain = main["ordered"]["ap"] - main[baseline]["ap"]
        wins = sum(d[baseline] > 0 for d in delta.values())
        report["decision"] = dict(baseline=baseline, gain=gain, wins=wins,
                                  pursue_transfer=gain >= .03 and wins >= 4)
    dump(out / "report.json", report)
    print("Pipeline smoke only" if smoke else report["decision"], out / "report.json")
