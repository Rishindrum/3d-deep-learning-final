"""Compare contact-guided 3D recovery against reference typing motion capture."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy
import torch

from handcontact import typing_pose as pose
from typing_motion.data import LAYOUT, layout
from typing_motion.metrics import choose_threshold, evaluate, match, ranked, supported
from typing_motion.model import Observation, Plane, Tracks, fit_models, predict, sample_training
from typing_motion.pose_subset import prepare_subset

METHOD = "no_height"


def report_table(people):
    return {
        condition: {
            method: {
                metric: float(np.mean([p[condition][method][metric] for p in people.values()]))
                for metric in metrics
            }
            for method, metrics in methods.items()
        }
        for condition, methods in next(iter(people.values())).items()
    }


def paired_effects(people):
    rng = np.random.default_rng(pose.SEED)
    resamples = rng.integers(0, len(people), size=(10000, len(people)))
    out = {}
    for condition in next(iter(people.values())):
        out[condition] = {}
        for method in next(iter(people.values()))[condition]:
            if method in ("smoothed", "raw"):
                continue
            changes = np.array(
                [
                    p[condition][method]["active_median_mm"]
                    - p[condition]["smoothed"]["active_median_mm"]
                    for p in people.values()
                ]
            )
            out[condition][method] = dict(
                by_person_mm=changes.tolist(),
                mean_mm=float(changes.mean()),
                interval_mm=np.percentile(changes[resamples].mean(axis=1), [2.5, 97.5]).tolist(),
                improved=int((changes < 0).sum()),
            )
    return out


def train_detector(development, plane):
    centers = plane.centers
    offsets = pose.fit_marker_offsets([(clean, refs) for _, clean, refs in development], centers)
    spread = pose.fit_marker_spread(
        [(clean, refs) for _, clean, refs in development], centers, offsets
    )
    samples, cal_tracks = [], []
    for i, (clock, clean, refs) in enumerate(development):
        noisy = pose.corrupt(clean, 6, pose.SEED + i)
        tracks = Tracks(pose.to_observation(noisy, clock, plane), plane)
        cal_tracks.append(tracks)
        samples.append(sample_training(tracks, refs, pose.SEED + i))
    curves = []
    for i, tr in enumerate(cal_tracks):
        model = fit_models([s for j, s in enumerate(samples) if j != i])
        rows, _ = predict(tr, model)
        curves.append(match(ranked(rows[METHOD]), development[i][2], 50)[0])
    cutoff = choose_threshold(curves)
    broad_cutoff = choose_threshold(curves, target=0.7)
    model = fit_models(samples)

    return offsets, spread, model, cutoff, broad_cutoff


def run(
    data,
    records,
    output,
    prepare_data,
    independent_hands=False,
    split="validation",
    adaptive_study=False,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if prepare_data:
        prepare_subset(data, records, split=split)
    manifest = json.loads((records / "manifest.json").read_text())
    train = manifest["splits"]["train"][:3]
    participants = manifest["splits"][split]
    required = [
        records / folder / f"{participant}.npz"
        for participant in train + participants
        for folder in ("observations", "references")
    ]
    if not all(path.is_file() for path in required):
        raise ValueError(f"Prepare the {split} split before evaluation")
    keys, _ = layout(data / LAYOUT)
    plane = Plane.fit(keys, Observation.read(records / "observations" / f"{train[0]}.npz"))
    centers = plane.centers

    def read(p):
        obs = Observation.read(records / "observations" / f"{p}.npz")
        with np.load(records / "references" / f"{p}.npz") as f:
            references = supported(Tracks(obs, plane), f["events"])
        return obs.time_ms, pose.to_local(obs, plane), references

    development = [read(p) for p in train]
    offsets, spread, model, cutoff, broad_cutoff = train_detector(development, plane)

    people, detection = {}, {}
    for i, p in enumerate(participants):
        clock, clean, refs = read(p)
        people[p], detection[p] = {}, {}
        for amplitude in pose.DEPTH_MM:
            # Reuse the exact random draw across error amplitudes.
            noisy = pose.corrupt(
                clean, amplitude, pose.SEED + 100 + i, independent_hands=independent_hands
            )
            start = pose.smooth(noisy)
            tracks = Tracks(pose.to_observation(noisy, clock, plane), plane)
            rows, _ = predict(tracks, model)
            rows = ranked(rows[METHOD])
            score = evaluate(
                rows, refs, tracks.valid.sum() * (1000 / 60) / 60000, cutoff["cutoff"], 50
            )
            events = rows[rows[:, 0] >= cutoff["cutoff"], 1:]

            def corrected(events, gated=True):
                return pose.refine(start, events, centers, offsets, plane.pitch, gated=gated)

            wrong = refs.copy()
            known = wrong[:, 2] >= 0
            wrong[known, 2] = wrong[known, 2] // 5 * 5 + (wrong[known, 2] + 1) % 5
            options = dict(
                raw=noisy.xyz,
                smoothed=start.xyz,
                oracle=corrected(refs),
                wrong_digit=corrected(wrong),
                predicted_ungated=corrected(events, gated=False),
                predicted_gated=corrected(events),
                gaussian=pose.refine(
                    start, events, centers, offsets, plane.pitch, gated=True, event_spread=spread
                ),
                zero_prior=pose.refine(
                    start,
                    events,
                    centers,
                    offsets,
                    plane.pitch,
                    gated=True,
                    event_spread=spread,
                    zero_prior=True,
                ),
            )

            def pooled(events, weights=None, local_fraction=1.0):
                return pose.refine(
                    start,
                    events,
                    centers,
                    offsets,
                    plane.pitch,
                    gated=True,
                    event_spread=spread,
                    zero_prior=True,
                    shared_sigma=12,
                    event_weights=weights,
                    local_fraction=local_fraction,
                )

            # A 200 ms kernel pools consecutive presses before attributing
            # the remaining depth discrepancy to a single fingertip.
            for name, fraction in (("wide", 1.0), ("wide_shared", 0.0), ("wide_partial", 0.25)):
                options[name] = pooled(events, local_fraction=fraction)
            # Additional, lower-scoring peaks each contribute a quarter vote.
            broad = rows[rows[:, 0] >= broad_cutoff["cutoff"]]
            confidence = np.where(broad[:, 0] >= cutoff["cutoff"], 1.0, 0.25)
            options["broad"] = pooled(broad[:, 1:])
            options["weighted"] = pooled(broad[:, 1:], confidence)
            # Attribute depth bias independently to each five-digit hand.
            per_hand = start.xyz.copy()
            for hand in range(2):
                mask = broad[:, 3] // 5 == hand
                corrected_hand = pooled(broad[mask, 1:], confidence[mask])
                digits = slice(5 * hand, 5 * hand + 5)
                per_hand[:, digits] = corrected_hand[:, digits]
            options["per_hand"] = per_hand
            if adaptive_study:
                options["adaptive"] = pose.adaptive_pooling(start, options["weighted"], per_hand)
            condition = str(amplitude)
            people[p][condition] = {
                name: pose.evaluate_pose(clean, xyz, start.xyz, refs, centers, offsets)
                for name, xyz in options.items()
            }
            detection[p][condition] = score
        print("Evaluated", p, flush=True)
    summary = report_table(people)
    result = dict(
        protocol="Real measured trajectories, simulated input errors",
        train=train,
        evaluation_split=split,
        evaluated_people=participants,
        held_sealed=manifest["splits"]["test"] if split == "validation" else [],
        seed=pose.SEED,
        independent_hands=independent_hands,
        angle_deg=pose.TILT_DEG,
        marker_offsets_mm=offsets.tolist(),
        pitch_mm=plane.pitch,
        clean_event_spread_along_ray_mm=spread,
        detector=METHOD,
        threshold=cutoff,
        broad_threshold=broad_cutoff,
        people=people,
        detection=detection,
        macro=summary,
        paired=paired_effects(people),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
            scipy=scipy.__version__,
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/how_we_type"))
    parser.add_argument("--records", type=Path, default=Path("runs/typing_pose/source"))
    parser.add_argument("--output", type=Path, default=Path("runs/typing_pose/metrics.json"))
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Prepare training tracks and the selected evaluation split",
    )
    parser.add_argument(
        "--independent-hands",
        action="store_true",
        help="Give each evaluated hand independent drift.",
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--adaptive-study", action="store_true")
    args = parser.parse_args()
    if args.adaptive_study and args.split == "test":
        parser.error("The adaptive study is validation-only")
    run(
        args.data,
        args.records,
        args.output,
        args.prepare,
        args.independent_hands,
        args.split,
        args.adaptive_study,
    )
