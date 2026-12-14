"""Calibrate contact-guided depth updates on synthetic keys and test them on guitar."""

import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import zlib
from dataclasses import replace

import numpy as np

from handcontact.adapters import REAL, ROOT, guitar, read
from handcontact.baselines import nearest
from handcontact.evaluation import strain
from handcontact.io import save
from handcontact.ray_refinement import (
    FREE,
    describe,
    fit_ranker,
    leading_contact,
    update,
)
from handcontact.synthetic import generate, ground_truth, observe

SEED = 17031
PER_FAMILY = 1000
METHODS = ("unchanged", "image_projection", "ranked_full", "selective", "oracle")
PITCH_METHODS = ("known_press", "known_pitch_2d", "known_pitch", "wrong_pitch")
OPEN_STRING_MIDI = np.array([64, 59, 55, 50, 45, 40])


def pitch_proposals(obs, hypotheses, ranker, expected, shared_fraction):
    """Offline intervention with isolated note evidence. Never used on real frames."""
    if expected == FREE:
        return {}
    string, fret = np.asarray(obs.obj.labels).T
    pitches = OPEN_STRING_MIDI[string - 1] + fret
    pitch = pitches[expected[1]]
    matching = pitches == pitch
    off_pitch = pitch + 1 if (pitches == pitch + 1).any() else pitch - 1

    press, prob_press = leading_contact(hypotheses, ranker, known_active=True)
    known, prob_known = leading_contact(
        hypotheses, ranker, regions=matching, known_active=True
    )
    wrong, prob_wrong = leading_contact(
        hypotheses, ranker, regions=pitches == off_pitch, known_active=True
    )
    dist = obs.obj.image_distances(obs.camera, obs.pixels)
    dist[~obs.visible] = np.inf
    dist[:, ~matching] = np.inf
    image = tuple(map(int, np.unravel_index(dist.argmin(), dist.shape)))
    if not np.isfinite(dist[image]):
        image = FREE
    choices = {
        "known_press": (press, prob_press),
        "known_pitch_2d": (image, 1.0),
        "known_pitch": (known, prob_known),
        "wrong_pitch": (wrong, prob_wrong),
    }
    return {
        label: (update(obs, hypotheses, pair, prob, shared_fraction), pair, prob)
        for label, (pair, prob) in choices.items()
    }


def proposals(obs, hypotheses, ranker, threshold, shared_fraction, truth=None):
    initial = obs.hand.vertices
    image_pair = nearest(obs, "B1").event.key
    ranked, probability = leading_contact(hypotheses, ranker)
    accepted = ranked if probability >= threshold else FREE
    methods = {
        "unchanged": (initial, image_pair),
        "image_projection": (
            update(obs, hypotheses, image_pair, shared_fraction=shared_fraction),
            image_pair,
        ),
        "ranked_full": (
            update(obs, hypotheses, ranked, shared_fraction=shared_fraction),
            ranked,
        ),
        "selective": (
            update(obs, hypotheses, accepted, probability, shared_fraction),
            accepted,
        ),
    }
    if truth is not None:
        methods["oracle"] = (
            update(obs, hypotheses, truth, shared_fraction=shared_fraction),
            truth,
        )
    return methods, probability


def calibrate(cases, ranker):
    """Select threshold and shared/local blend only on the held keyboard calibration groups."""
    trials = []
    for fraction in (0.0, 0.25, 0.5, 0.75):
        for threshold in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65):
            miss = harm = baseline_count = 0
            relative_error = []
            for obs, hypotheses, expected, reference in cases:
                pred, prob = leading_contact(hypotheses, ranker)
                selected = pred if prob >= threshold else FREE
                vertices = update(obs, hypotheses, selected, prob, fraction)
                take = (
                    [obs.hand.tips[expected[0]]] if expected != FREE else obs.hand.tips
                )
                after = np.linalg.norm(vertices[take] - reference[take], axis=1).mean()
                before = np.linalg.norm(
                    obs.hand.vertices[take] - reference[take], axis=1
                ).mean()
                relative_error.append((after - before) / max(before, 5.0))
                harm += after > before + 2
                miss += selected != expected
                baseline_count += before > 5
            # A fixed loss penalizes harmful updates and incorrect contacts, and
            # scales improvement by the starting error so large outliers don't dominate.
            objective = (
                float(np.mean(relative_error))
                + harm / len(cases)
                + 0.2 * miss / len(cases)
            )
            trials.append(
                dict(
                    threshold=threshold,
                    shared_fraction=fraction,
                    objective=objective,
                    harm=int(harm),
                    incorrect=int(miss),
                    initial_error_above_5=int(baseline_count),
                )
            )
    return min(trials, key=lambda row: row["objective"]), trials


def perturbed_ray(record, truth, obs, clean):
    """Create a depth-only error on a real 3D configuration from the synthetic generator."""
    rng = np.random.default_rng([SEED, zlib.crc32(record["id"].encode())])
    amplitude = truth["noise"]["depth_mm"]
    action = rng.normal(0, 3, size=len(obs.hand.tips))
    direction = clean / np.linalg.norm(clean, axis=1, keepdims=True)
    delta = amplitude + obs.hand.weights.T @ action
    hand = replace(obs.hand, vertices=clean + delta[:, None] * direction)
    return replace(obs, hand=hand)


def score(obs, vertices, selected, expected, reference, probability):
    active = expected != FREE
    err = np.linalg.norm(vertices - reference, axis=1)
    before = np.linalg.norm(obs.hand.vertices - reference, axis=1)
    after_tip = err[obs.hand.tips]
    before_tip = before[obs.hand.tips]
    tip = after_tip[expected[0]] if active else after_tip.mean()
    raw = before_tip[expected[0]] if active else before_tip.mean()
    distances = obs.obj.distances(vertices[obs.hand.tips])
    readout = tuple(map(int, np.unravel_index(distances.argmin(), distances.shape)))
    return dict(
        active=active,
        selected=selected,
        joint=selected == expected if active else None,
        same_readout=readout == expected if active else None,
        false_contact=selected != FREE if not active else None,
        active_or_mean_tip_mm=float(tip),
        mean_tip_mm=float(after_tip.mean()),
        mesh_mm=float(err.mean()),
        harmful=bool(tip - raw > 2),
        improved=bool(raw - tip > 2),
        max_strain=strain(obs.hand, vertices)["max_strain"],
        probability=probability,
        changed=bool(np.max(np.abs(vertices - obs.hand.vertices)) > 1e-6),
    )


def aggregate(rows):
    active = [r for r in rows if r["active"]]
    hover = [r for r in rows if not r["active"]]
    return dict(
        n=len(rows),
        contacts=len(active),
        hovers=len(hover),
        median_active_mm=float(np.median([r["active_or_mean_tip_mm"] for r in active])),
        p95_active_mm=float(
            np.percentile([r["active_or_mean_tip_mm"] for r in active], 95)
        ),
        median_mesh_mm=float(np.median([r["mesh_mm"] for r in rows])),
        joint=float(np.mean([r["joint"] for r in active])),
        joint_same_3d_readout=float(np.mean([r["same_readout"] for r in active])),
        false_contact=float(np.mean([r["false_contact"] for r in hover]))
        if hover
        else None,
        harm_on_contacts=float(np.mean([r["harmful"] for r in active])),
        harm_on_hovers=float(np.mean([r["harmful"] for r in hover])) if hover else None,
        correction_coverage=float(np.mean([r["changed"] for r in rows])),
        median_max_strain=float(np.median([r["max_strain"] for r in rows])),
    )


def paired(reference, corrected):
    lookup = {r["id"]: r for r in reference}
    groups = {}
    for row in corrected:
        if row["active"]:
            other = lookup[row["id"]]
            groups.setdefault(row["group"], []).append(
                (other["active_or_mean_tip_mm"], row["active_or_mean_tip_mm"])
            )
    matrix = np.asarray(list(groups.values()))
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(matrix), size=(1000, len(matrix)))
    estimates = np.diff(np.median(matrix[sample].reshape(1000, -1, 2), axis=1), axis=-1)
    return dict(
        difference_of_medians_mm=float(
            np.diff(np.median(matrix.reshape(-1, 2), axis=0))[0]
        ),
        scene_bootstrap_95_mm=np.percentile(estimates, [2.5, 97.5]).tolist(),
        scenes=len(groups),
    )


def real_results(ranker, settings):
    results = {}
    full = {}
    # Complete every prediction before opening any evaluation labels.
    for name in REAL:
        obs = guitar(name)
        hypotheses = describe(obs)
        full[name] = (obs, *proposals(obs, hypotheses, ranker, **settings))
    for name, (obs, methods, confidence) in full.items():
        ref = read(ROOT / "outputs/evaluation" / name / "reference.json")
        i = obs.hand.names.index(ref["finger"])
        expected = (ref["string"], ref["fret"])
        eligible = ref["contact_status"] in ("verified", "visible")
        results[name] = dict(confidence=confidence, eligible=eligible, methods={})
        original_uv = obs.camera.project(obs.hand.points)
        for label, (vertices, selected) in methods.items():
            tips = vertices[obs.hand.tips]
            distances = obs.obj.distances(tips)
            f, k = map(int, np.unravel_index(distances.argmin(), distances.shape))
            target = int(distances[i].argmin())
            uv = obs.camera.project(tips)
            results[name]["methods"][label] = dict(
                proposal=[obs.hand.names[selected[0]], obs.obj.labels[selected[1]]]
                if selected != FREE
                else None,
                any_finger_readout=[obs.hand.names[f], obs.obj.labels[k]],
                ref_finger_readout=obs.obj.labels[target],
                ref_finger_correct=obs.obj.labels[target] == expected
                if eligible
                else None,
                ref_finger_segment_gap_mm=float(distances[i, target]),
                ref_pixel_error_px=float(
                    np.linalg.norm(uv[i] - ref["fingertip_pixel"])
                ),
                max_projection_change_px=float(np.abs(uv - original_uv).max()),
                max_strain=strain(obs.hand, vertices)["max_strain"],
            )
    return results


def training_scene(group):
    # Each block of 20 dev scenes spans all digit x hover strata. Alternating
    # individual scenes would put every hover in the calibration partition.
    scene = int(group.rsplit("-", 1)[1]) // 5
    cycle, position = divmod(scene, 20)
    return (cycle + position // 10) % 2 == 0


def run(out):
    cfg = read(ROOT / "configs/milestone_1.yaml")
    cfg.update(per_family=PER_FAMILY, seed=SEED)
    training, calibration, tests = [], [], []
    for row, truth in generate(cfg):
        expected = (truth["finger"], truth["region"])
        if truth["split"] == "test":
            tests.append((row, truth, expected))
        elif row["family"] == "keyboard":
            obs = observe(row)
            hypotheses = describe(obs)
            # The two noisy observations from each source scene stay together.
            if training_scene(truth["group"]):
                training.append((hypotheses, expected))
            else:
                reference, _ = ground_truth(row, truth)
                calibration.append((obs, hypotheses, expected, reference))
    ranker = fit_ranker(training)
    settings, sweep = calibrate(calibration, ranker)
    print("Key-only settings", settings, "ranker", ranker.tolist(), flush=True)
    settings = {k: settings[k] for k in ("threshold", "shared_fraction")}
    metrics = {}
    uncertainty = {}
    ambiguity = {}
    out.mkdir(parents=True, exist_ok=True)
    for condition in ("original_corruptions", "ray_corruptions"):
        rows = {family: {m: [] for m in METHODS} for family in cfg["families"]}
        rows["guitar"].update({m: [] for m in PITCH_METHODS})
        pitch_counts = []
        for row, truth, expected in tests:
            obs = observe(row)
            clean, _ = ground_truth(row, truth)
            if condition == "ray_corruptions":
                obs = perturbed_ray(row, truth, obs, clean)
            hypotheses = describe(obs)
            methods, prob = proposals(
                obs, hypotheses, ranker, truth=expected, **settings
            )
            if row["family"] == "guitar" and expected != FREE:
                string, fret = np.asarray(obs.obj.labels).T
                pitches = OPEN_STRING_MIDI[string - 1] + fret
                pitch_counts.append(int(np.sum(pitches == pitches[expected[1]])))
                for m, (vertices, selected, pitch_prob) in pitch_proposals(
                    obs, hypotheses, ranker, expected, settings["shared_fraction"]
                ).items():
                    result = score(obs, vertices, selected, expected, clean, pitch_prob)
                    rows["guitar"][m].append(
                        dict(id=row["id"], group=truth["group"], **result)
                    )
            for m, (vertices, selected) in methods.items():
                result = score(obs, vertices, selected, expected, clean, prob)
                rows[row["family"]][m].append(
                    dict(id=row["id"], group=truth["group"], **result)
                )
        report = {
            family: {m: aggregate(values) for m, values in group.items()}
            for family, group in rows.items()
        }
        metrics[condition] = report
        uncertainty[condition] = {
            family: {
                m: paired(group["unchanged"], values)
                for m, values in group.items()
                if m != "unchanged"
            }
            for family, group in rows.items()
        }
        ambiguity[condition] = dict(
            median_compatible_regions=float(np.median(pitch_counts)),
            multiple_compatible=int(np.sum(np.array(pitch_counts) > 1)),
            total=len(pitch_counts),
        )
        save(
            out / f"{condition}.jsonl.gz",
            (
                dict(family=family, method=method, **item)
                for family, group in rows.items()
                for method, values in group.items()
                for item in values
            ),
        )
        print("Measured", condition, flush=True)
    report = dict(
        seed=SEED,
        training_family="keyboard",
        training_n=len(training),
        calibration_n=len(calibration),
        training_hovers=sum(pair == FREE for _, pair in training),
        calibration_hovers=sum(pair == FREE for _, _, pair, _ in calibration),
        config=cfg,
        weights=ranker.tolist(),
        settings=settings,
        calibration_sweep=sweep,
        synthetic=metrics,
        uncertainty=uncertainty,
        pitch_ambiguity=ambiguity,
        real=real_results(ranker, settings),
    )
    save(out / "metrics.json", report)
    print("Wrote", out / "metrics.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/guitar_transfer")
    run(parser.parse_args().output)
