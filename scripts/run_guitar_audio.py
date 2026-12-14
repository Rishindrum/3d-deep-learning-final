"""Measure mono microphone pitch reliability against GuitarSet string annotations."""

import argparse
import hashlib
from io import BytesIO
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.io import wavfile
from scipy.signal import resample_poly

from handcontact.adapters import ROOT, read
from handcontact.io import save

RATE = 11025
WINDOW_S = 0.08
PAD_S = 0.015
CHECKSUMS = {
    "annotation.zip": "b39b78e63d3446f2e54ddb7a54df9b10",
    "audio_mono-mic.zip": "275966d6610ac34999b58426beb119c3",
}
OPEN_LOW_TO_HIGH = np.array([40, 45, 50, 55, 59, 64])


def estimate_pitch(wave):
    """Use the first plausible periodicity minimum in the guitar range."""
    signal = wave - np.mean(wave)
    if np.max(np.abs(signal)) < 1e-8:
        return None, 0.0
    low = RATE // 850
    high = RATE // 75
    size = next_fast_len(2 * len(signal))
    autocorrelation = irfft(np.abs(rfft(signal, size)) ** 2, size)[: high + 2]
    energy = np.r_[0.0, np.cumsum(signal**2)]
    shifts = np.arange(high + 2)
    diff = np.maximum(
        0, energy[len(signal) - shifts] + energy[-1] - energy[shifts] - 2 * autocorrelation
    )
    diff[1:] *= shifts[1:] / np.maximum(np.cumsum(diff[1:]), 1e-20)
    minima = (
        np.flatnonzero(
            (diff[low : high + 1] < diff[low - 1 : high])
            & (diff[low : high + 1] <= diff[low + 1 : high + 2])
        )
        + low
    )
    if not minima.size:
        return None, 0.0
    confident = minima[diff[minima] <= 0.2]
    best = confident[0] if confident.size else minima[np.argmin(diff[minima])]
    left, middle, right = diff[best - 1 : best + 2]
    shift = 0.5 * (left - right) / max(left - 2 * middle + right, 1e-20)
    pitch = 69 + 12 * np.log2((RATE / (best + shift)) / 440)
    return float(pitch), float(np.clip(1 - middle, 0, 1))


def notes(annotation):
    rows = []
    for part in annotation["annotations"]:
        if part["namespace"] == "note_midi":
            string = int(part["annotation_metadata"]["data_source"])
            for event in part["data"]:
                start = float(event["time"])
                rows.append((start, start + event["duration"], float(event["value"]), string))
    return np.array(sorted(rows))


def audit(archive_folder):
    for name, expected in CHECKSUMS.items():
        with (archive_folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != expected:
                raise ValueError(f"GuitarSet checksum mismatch for {name}")
    with (
        ZipFile(archive_folder / "annotation.zip") as ref,
        ZipFile(archive_folder / "audio_mono-mic.zip") as archive,
    ):
        audio = {
            Path(n).stem.removesuffix("_mic"): n
            for n in archive.namelist()
            if n.endswith("_mic.wav")
        }
        for name in sorted(ref.namelist()):
            if not name.endswith("_solo.jams") or Path(name).stem not in audio:
                continue
            track = Path(name).stem
            rate, waveform = wavfile.read(BytesIO(archive.read(audio[track])))
            if rate != 4 * RATE or waveform.ndim != 1:
                raise ValueError(f"Unexpected microphone format for {track}")
            waveform = resample_poly(waveform.astype(float), 1, 4)
            events = notes(json.loads(ref.read(name)))
            for i, (start, stop, pitch, string) in enumerate(events):
                lo, hi = start + PAD_S, start + PAD_S + WINDOW_S
                overlaps = (events[:, 0] < hi) & (events[:, 1] > lo)
                if stop < hi or overlaps.sum() != 1 or not overlaps[i] or hi * RATE > len(waveform):
                    continue
                midi = int(round(pitch))
                fret = midi - OPEN_LOW_TO_HIGH[int(string)]
                if not 1 <= fret <= 12:
                    continue
                predicted, confidence = estimate_pitch(
                    waveform[round(lo * RATE) : round(hi * RATE)]
                )
                compatible = sum(1 <= midi - tuning <= 12 for tuning in OPEN_LOW_TO_HIGH)
                yield dict(
                    track=track,
                    player=int(track.split("_")[0]),
                    start=start,
                    midi=midi,
                    pred=int(round(predicted)) if predicted is not None else None,
                    confidence=confidence,
                    compatible=int(compatible),
                )


def summarize(rows, threshold):
    predictions = [r for r in rows if r["pred"] is not None and r["confidence"] >= threshold]
    errors = [r["pred"] - r["midi"] for r in predictions]
    return dict(
        notes=len(rows),
        predictions=len(predictions),
        coverage=len(predictions) / len(rows),
        exact_accuracy=sum(e == 0 for e in errors) / len(errors) if errors else None,
        wrong_by_one=sum(abs(e) == 1 for e in errors),
        wrong_other=sum(abs(e) > 1 for e in errors),
        multiple_positions=sum(r["compatible"] > 1 for r in rows),
    )


def geometry_transfer(test_audio, cutoff):
    """Pair real audio cues with separate simulated poses at the same pitch."""
    from handcontact.ray_refinement import apply_shift, depth_decision, describe
    from handcontact.synthetic import generate, ground_truth, observe

    library = {}
    for note in test_audio:
        library.setdefault(note["midi"], []).append(note)
    rng = np.random.default_rng(17901)
    cfg = read(ROOT / "configs/milestone_1.yaml")
    cfg.update(seed=17901, families=["guitar"], per_family=1000)
    weights = np.array(read(ROOT / "docs/guitar_transfer_metrics.json")["weights"])
    output = {}
    skipped = 0
    for row, truth in generate(cfg):
        if truth["split"] != "test" or truth["finger"] < 0:
            continue
        obs = observe(row)
        hypotheses = describe(obs)
        string, fret = np.asarray(obs.obj.labels).T
        pitches = OPEN_LOW_TO_HIGH[::-1][string - 1] + fret
        expected = truth["finger"], truth["region"]
        options = library.get(int(pitches[expected[1]]))
        if not options:
            skipped += 1
            continue
        note = options[rng.integers(len(options))]
        if note["pred"] is None:
            hard = soft = 0.0
        else:
            distance = np.abs(pitches - note["pred"])
            hard = np.where(distance == 0, 0, -np.inf)
            soft = -np.minimum(2.0 * distance, 5.0)
        reference, _ = ground_truth(row, truth)
        point = obs.hand.tips[expected[0]]
        before = np.linalg.norm(obs.hand.vertices[point] - reference[point])
        for method, prior in (
            ("geometry", 0.0),
            ("hard", hard),
            ("soft", soft),
            ("selective_soft", soft if note["confidence"] >= cutoff else 0.0),
        ):
            action = depth_decision(hypotheses, weights, log_prior=prior)
            vertices = apply_shift(obs.hand, action.pair[0], action.median_mm, 1.0)
            error = np.linalg.norm(vertices[point] - reference[point])
            output.setdefault(method, []).append(
                (action.pair == expected, error, error - before > 2)
            )
    results = {}
    for method, rows in output.items():
        exact, errors, worse = np.array(rows).T
        results[method] = dict(
            cases=len(rows),
            joint_accuracy=float(exact.mean()),
            active_median_mm=float(np.median(errors)),
            harmful=float(worse.mean()),
        )
    return dict(skipped_unavailable_pitch=skipped, results=results)


def run(folder, output):
    rows = list(audit(folder))
    development = [r for r in rows if r["player"] < 3]
    test = [r for r in rows if r["player"] >= 3]
    thresholds = np.arange(0, 1.0, 0.025)
    qualifies = [
        t for t in thresholds if (summarize(development, t)["exact_accuracy"] or 0) >= 0.95
    ]
    cutoff = float(min(qualifies, default=0.95))
    reports = {}
    for name, group in (("development", development), ("test", test)):
        reports[name] = dict(
            players=sorted({r["player"] for r in group}),
            takes=len({r["track"] for r in group}),
            unfiltered=summarize(group, 0),
            selective=summarize(group, cutoff),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    transfer = geometry_transfer(test, cutoff)
    save(
        output,
        dict(threshold=cutoff, reached_dev_target=bool(qualifies), transfer=transfer, **reports),
    )
    print(transfer)
    print(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/remaining/guitarset")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/remaining/guitarset/metrics.json"
    )
    args = parser.parse_args()
    run(args.data, args.output)
