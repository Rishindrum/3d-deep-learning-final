"""Score published V2N events and our finger assignment on the original two test clips."""

import argparse
import io
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mido
import numpy as np
import torch

from handcontact.pianovam_data import FPS, PITCHES, REVISION, STEP
from handcontact.pianovam_experiment import learn, load_clip, save_json, training_data
from handcontact.pianovam_fusion import candidate_scores
from handcontact.pianovam_metrics import match_events

V2N = "a6408c4575d03ba5d87f33d9c1df7bc661cde170"
ROOT = f"https://raw.githubusercontent.com/yonghyunk1m/V2N/{V2N}/predicted_midi/pianovam_test"


def onsets(raw):
    time = 0.0
    for msg in mido.MidiFile(file=io.BytesIO(raw)):
        time += msg.time
        if msg.type == "note_on" and msg.velocity and PITCHES[0] <= msg.note <= PITCHES[-1]:
            yield int(np.floor(time * FPS + 0.5)), int(msg.note - PITCHES[0])


def score(clips, peaks):
    rows = {name: dict(midi=clip.midi.tolist(), peaks=peaks[name]) for name, clip in clips.items()}
    events, total = match_events(rows)
    labels = {(n, t, k, d) for n, clip in clips.items() for t, k, d in clip.labels}
    tagged = {(n, t, k) for n, t, k, _ in labels}
    matches = [e for e in events if e[-1] is not None]
    named = sum((n, t, k) in tagged for _, n, _, k, _, t in matches)
    exact = sum((n, t, k, d) in labels for _, n, _, k, d, t in matches)
    return dict(
        midi_events=total,
        manual_events=len(labels),
        predictions=len(events),
        matches=len(matches),
        precision=len(matches) / max(1, len(events)),
        recall=len(matches) / total,
        f1=2 * len(matches) / (total + len(events)),
        missing_digit=sum(e[4] < 0 for e in events),
        joint_recall=exact / len(labels),
        finger_accuracy_on_matched_labeled=exact / max(1, named),
        median_signed_timing_ms=float(
            np.median([f - t for _, _, f, _, _, t in matches]) * 1000 / FPS
        )
        if matches
        else None,
    )


def timing_vote(digits, center, key):
    frames = center + np.arange(-4, 5)
    frames = frames[(frames >= 0) & (frames < len(digits))]
    choices = digits[frames, key]
    use = choices >= 0
    if not use.any():
        return -1
    weight = np.exp(-0.5 * ((frames[use] - center) / 2) ** 2)
    return int(np.bincount(choices[use], weight, minlength=10).argmax())


def run(tracks, out, timing_study=False):
    torch.set_num_threads(1)
    manifest = json.loads((tracks / "manifest.json").read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("Expected the original PianoVAM benchmark revision")
    train = {}
    test = {}
    for r in manifest["records"]:
        if r["split"] in ("train", "test"):
            target = train if r["split"] == "train" else test
            target[r["id"]] = load_clip(tracks / f"{r['id']}.npz")
    hand = learn(training_data(train), "ordered_window")
    variants = {"ordered": {}, "geometry": {}}
    timing = {j: {"single": {}, "pooled": {}} for j in (-4, -2, 0, 2, 4)}
    for name, clip in test.items():
        with urlopen(f"{ROOT}/{name}.mid", timeout=30) as f:
            data = f.read()
        n = len(clip.frames) - 2 * STEP[-1]
        predictions = [(f, k) for f, k in sorted(onsets(data)) if clip.start <= f < clip.start + n]
        for mode, model in (("ordered", hand), ("geometry", None)):
            _, digit = candidate_scores(clip, model)
            variants[mode][name] = [
                (1.0, f, k, int(digit[f - clip.start, k])) for f, k in predictions
            ]
            if timing_study and mode == "geometry":
                # Apply stress offsets only to the visual evidence. The
                # published MIDI onset stays fixed for event matching.
                for shift, methods in timing.items():
                    single, pooled = [], []
                    for f, k in predictions:
                        center = f - clip.start + shift
                        chosen = int(digit[center, k]) if 0 <= center < len(digit) else -1
                        single.append((1.0, f, k, chosen))
                        pooled.append((1.0, f, k, timing_vote(digit, center, k)))
                    methods["single"][name], methods["pooled"][name] = single, pooled
    peaks = variants["ordered"]
    result = dict(
        v2n_revision=V2N,
        piano_revision=REVISION,
        criterion="same key, within 3 frames",
        pooled=score(test, peaks),
        geometry_finger=score(test, variants["geometry"]),
        by_recording={name: score({name: v}, peaks) for name, v in test.items()},
    )
    if timing_study:
        result["visual_timing_study"] = {
            str(shift): {name: score(test, predictions) for name, predictions in methods.items()}
            for shift, methods in timing.items()
        }
    out.parent.mkdir(exist_ok=True, parents=True)
    save_json(out, result)
    print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("runs/pianovam"))
    parser.add_argument("--output", type=Path, default=Path("runs/pianovam_v2n/metrics.json"))
    parser.add_argument("--timing-study", action="store_true")
    args = parser.parse_args()
    run(args.tracks, args.output, args.timing_study)
