"""Matched correction budgets on new scenes with frozen synthetic key calibration."""

import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import numpy as np

from handcontact.adapters import ROOT, read, REAL, guitar
from handcontact.baselines import nearest
from handcontact.evaluation import strain
from handcontact.io import save
from handcontact.ray_refinement import apply_shift, describe, depth_decision, support_prior
from handcontact.synthetic import generate, ground_truth, observe
from scripts.run_guitar_transfer import OPEN_STRING_MIDI

SEEDS = (17843, 17857)
BUDGETS = (25, 50, 75, 100)


def alternatives(obs, hypotheses, weights):
    image = nearest(obs, "B1").event.key
    plain = depth_decision(hypotheses, weights)
    prior = support_prior(obs)
    supported = depth_decision(hypotheses, weights, log_prior=prior)
    step = hypotheses.shifts[plain.pair]
    image_step = hypotheses.shifts[image]
    # Each entry gives the action, radial movement, budget priority and degree of sharing.
    yield "image", image, image_step, abs(image_step), 1.0
    yield "confidence_scaled", plain.pair, step * plain.probability, plain.probability, 0.0
    yield "confidence", plain.pair, step, plain.probability, 0.0
    yield "shared", plain.pair, step, plain.probability, 1.0
    yield "magnitude", plain.pair, step, abs(step), 1.0
    yield "median_magnitude", plain.pair, plain.median_mm, abs(plain.median_mm), 1.0
    yield "gain", plain.pair, plain.median_mm, plain.gain_mm, 1.0
    supported_step = hypotheses.shifts[supported.pair]
    yield "support_magnitude", supported.pair, supported_step, abs(supported_step), 1.0
    yield "support_confidence", supported.pair, supported_step, supported.probability, 1.0
    yield "support_median", supported.pair, supported.median_mm, abs(supported.median_mm), 1.0
    # Strong simple control for a generator with a single supporting digit.
    finger = int(np.argmax(prior))
    if obs.visible[finger]:
        pair = nearest(obs, "B1", finger=finger).event.key
    else:
        pair = nearest(obs, "B2", finger=finger).event.key
    deepest_step = hypotheses.shifts[pair]
    yield "lowest_tip", pair, deepest_step, abs(deepest_step), 1.0
    yield "support_gain", supported.pair, supported.median_mm, supported.gain_mm, 1.0


def audio_controls(obs, hypotheses, weights, region):
    string, fret = np.asarray(obs.obj.labels).T
    pitches = OPEN_STRING_MIDI[string - 1] + fret
    target = pitches[region]
    wrong = target + 1 if (pitches == target + 1).any() else target - 1
    for cue, note in (("correct", target), ("wrong", wrong)):
        difference = np.abs(pitches - note)
        for name, prior in (
            ("hard", np.where(difference == 0, 0, -np.inf)),
            ("soft", -np.minimum(2.0 * difference, 5.0)),
        ):
            decision = depth_decision(hypotheses, weights, log_prior=prior)
            yield f"{name}_{cue}", decision.pair, decision.median_mm, decision.gain_mm, 1.0


def measure(obs, vertices, reference, expected):
    tips = obs.hand.tips
    distances = obs.obj.distances(vertices[tips])
    readout = tuple(np.unravel_index(distances.argmin(), distances.shape))
    error = np.linalg.norm(vertices - reference, axis=1)
    tip = error[tips[expected[0]]] if expected[0] >= 0 else error[tips].mean()
    return tip, error.mean(), readout == expected


def cases(config, weights):
    for row, truth in generate(config):
        if truth["split"] != "test":
            continue
        obs = observe(row)
        hypotheses = describe(obs)
        proposals = list(alternatives(obs, hypotheses, weights))
        expected = truth["finger"], truth["region"]
        reference, _ = ground_truth(row, truth)
        base = measure(obs, obs.hand.vertices, reference, expected)
        if row["family"] == "guitar" and expected[0] >= 0:
            proposals.extend(audio_controls(obs, hypotheses, weights, expected[1]))
        for name, pair, step, priority, share in proposals:
            vertices = apply_shift(obs.hand, pair[0], step, share)
            after = measure(obs, vertices, reference, expected)
            yield row["family"], name, (expected[0] >= 0, priority, pair == expected, *base, *after)


def summarize(values, budget):
    active, priority, correct, raw, mesh, before, tip, hand, after = values.T
    active = active.astype(bool)
    if budget == "fixed":
        take = priority > 5.0
    else:
        take = np.zeros(len(values), bool)
        take[np.argsort(-priority, kind="stable")[: round(len(values) * budget / 100)]] = True
    result = np.where(take, tip, raw)
    worse = result - raw > 2
    report = dict(
        n=len(values),
        active=int(active.sum()),
        selected=int(take.sum()),
        median_mm=float(np.median(result[active])),
        p95_mm=float(np.percentile(result[active], 95)),
        mesh_mm=float(np.median(np.where(take, hand, mesh))),
        harm=float(worse[active].mean()),
        hover_harm=float(worse[~active].mean()) if (~active).any() else None,
        hover_selected=float(take[~active].mean()) if (~active).any() else None,
        readout=float(np.where(take, after, before)[active].mean()),
        proposal=float(correct[active].mean()),
    )
    return report, result[active]


def interval(first, second):
    # Both replicas share a scene. All active scenes have exactly two replicas.
    pairs = np.stack([first, second], axis=1).reshape(-1, 2, 2)
    rng = np.random.default_rng(109)
    indices = rng.integers(len(pairs), size=(1000, len(pairs)))
    medians = np.median(pairs[indices].reshape(1000, -1, 2), axis=1)
    return np.percentile(medians[:, 0] - medians[:, 1], [2.5, 97.5]).tolist()


def report_family(group):
    result, medians = {}, {}
    for method, values in group.items():
        rows = np.array(values)
        budgets = [100] if method.startswith(("hard_", "soft_")) else list(BUDGETS)
        if method in ("gain", "support_gain", "support_magnitude", "magnitude"):
            budgets.append("fixed")
        for budget in budgets:
            report, errors = summarize(rows, budget)
            result.setdefault(str(budget), {})[method] = report
            if budget == 50:
                medians[method] = errors
    baseline, _ = summarize(np.array(group["image"]), 0)
    baseline.pop("proposal")
    result["baseline"] = baseline
    result["paired_50_mm"] = {
        method: interval(errors, medians["support_gain"])
        for method, errors in medians.items()
        if method != "support_gain"
    }
    return result


def photos(weights):
    predictions = {}
    for name in REAL:
        obs = guitar(name)
        hypotheses = describe(obs)
        decision = depth_decision(hypotheses, weights, log_prior=support_prior(obs))
        hand = obs.hand
        step = decision.median_mm if decision.gain_mm > 5 else 0
        vertices = apply_shift(hand, decision.pair[0], step, 1)
        distances = obs.obj.distances(vertices[hand.tips])
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        predictions[name] = dict(
            step_mm=step,
            gain_mm=decision.gain_mm,
            readout=[hand.names[i], obs.obj.labels[j]],
            projection_px=float(
                np.abs(obs.camera.project(vertices) - obs.camera.project(hand.vertices)).max()
            ),
            **strain(hand, vertices),
        )
    return predictions


def run(out):
    weights = np.array(read(ROOT / "docs/guitar_transfer_metrics.json")["weights"])
    config = read(ROOT / "configs/milestone_1.yaml")
    output = dict(seeds=SEEDS, weights=weights.tolist(), photos=photos(weights))
    for condition in ("mixed", "near_clean"):
        groups = {}
        params = dict(config, per_family=1000)
        if condition == "near_clean":
            params.update(depth_mm=[-2, 0, 2], tip_mm=[0, 2], scale=[0])
        for seed in SEEDS:
            for family, name, row in cases(dict(params, seed=seed), weights):
                groups.setdefault(family, {}).setdefault(name, []).append(row)
            print(condition, seed, flush=True)
        output[condition] = {family: report_family(group) for family, group in groups.items()}
    out.mkdir(parents=True, exist_ok=True)
    save(out / "metrics.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/depth_ablation")
    run(parser.parse_args().output)
