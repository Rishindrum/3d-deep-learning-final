"""Evaluate and render the isolated notes in the team's guitar recording."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from handcontact.adapters import ROOT, REAL, guitar, read
from handcontact.baselines import original
from handcontact.evaluation import strain
from handcontact.guitar_scale import refine_note
from handcontact.io import save
from handcontact.ray_refinement import FREE
from handcontact.synthetic import generate, ground_truth, observe

FRAME_DIR = ROOT / "data/guitar/frames"
OUTPUT = ROOT / "runs/guitar_demo"
TUNING = [64, 59, 55, 50, 45, 40]
METHODS = ("hamer", "original", "scaled")
FPS = 30
SECONDS_PER_NOTE = 3


def near_tip(obs, vertices):
    distances = obs.obj.distances(vertices[obs.hand.tips])
    return tuple(map(int, np.unravel_index(distances.argmin(), distances.shape)))


def as_contact(obs, pair):
    if pair == FREE:
        return None
    finger, target = pair
    return [obs.hand.names[finger], list(obs.obj.labels[target])]


def real_notes(samples):
    with (FRAME_DIR.parent / "timestamps.csv").open(newline="") as stream:
        times = {
            Path(row["file"]).stem: float(row["timestamp_seconds"])
            for row in csv.DictReader(stream)
        }
    notes = []
    for name in samples:
        obs = guitar(name)
        photo = cv2.imread(str(FRAME_DIR / f"{name}.png"))
        if photo is None:
            raise OSError(f"Could not read {name}.png")
        fit = refine_note(obs)
        legacy = original(obs, cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY))
        notes.append(
            dict(
                name=name,
                time=times[name],
                obs=obs,
                photo=photo,
                fit=fit,
                vertices=(obs.hand.vertices, legacy.vertices, fit.vertices),
            )
        )
    # Finish all pose inference before consulting any evaluation labels.
    for note in notes:
        name, obs, fit = note["name"], note["obs"], note["fit"]
        ref_file = ROOT / "outputs/evaluation" / name / "reference.json"
        ref = read(ref_file) if ref_file.is_file() else {}
        eligible = ref.get("contact_status") in ("verified", "visible")
        note["reference"] = (
            [ref["finger"], [ref["string"], ref["fret"]]] if eligible else None
        )
        note["methods"] = {}
        u0 = obs.camera.project(obs.hand.vertices)
        for label, v in zip(METHODS, note["vertices"], strict=True):
            diag = dict(readout=as_contact(obs, near_tip(obs, v)))
            if fit.pair != FREE:
                f, k = fit.pair
                diag["selected_segment_gap_mm"] = float(
                    obs.obj.distances(v[obs.hand.tips])[f, k]
                )
            diag["pixel_change_max"] = float(
                np.linalg.norm(obs.camera.project(v) - u0, axis=1).max()
            )
            diag["max_edge_change"] = strain(obs.hand, v)["max_strain"]
            if (
                ref.get("pixel_status") == "verified"
                and ref.get("finger") in obs.hand.names
            ):
                finger = obs.hand.names.index(ref["finger"])
                uv = obs.camera.project(v[obs.hand.tips[finger : finger + 1]])[0]
                diag["verified_tip_error_px"] = float(
                    np.linalg.norm(uv - ref["fingertip_pixel"])
                )
            note["methods"][label] = diag
    return notes


def synthetic_check():
    config = read(ROOT / "configs/milestone_1.yaml")
    config.update(seed=17963, families=["guitar"], per_family=1000)
    errors = []
    votes = []
    for row, truth in generate(config):
        if truth["split"] != "test" or truth["finger"] < 0:
            continue
        obs = observe(row)
        method = refine_note(obs)
        clean, _ = ground_truth(row, truth)
        finger = truth["finger"]
        expected = (finger, truth["region"])
        tip = obs.hand.tips[finger]
        a = np.linalg.norm(obs.hand.vertices[tip] - clean[tip])
        b = np.linalg.norm(method.vertices[tip] - clean[tip])
        errors.append((a, b))
        votes.append(
            (
                near_tip(obs, obs.hand.vertices) == expected,
                near_tip(obs, method.vertices) == expected,
                method.pair == expected,
            )
        )
    errors = np.array(errors)
    return dict(
        cases=len(errors),
        seed=config["seed"],
        active_tip_median_mm=np.median(errors, axis=0).tolist(),
        active_tip_harm_over_2mm=float(np.mean(errors[:, 1] - errors[:, 0] > 2)),
        common_readout_before_after=np.mean(votes, axis=0)[:2].tolist(),
        image_proposal_accuracy=float(np.mean(votes, axis=0)[2]),
    )


def play_note(path, readouts):
    rate = 48000
    duration = 1.05
    t = np.arange(round(rate * duration)) / rate
    track = np.zeros(len(readouts) * SECONDS_PER_NOTE * rate)
    for i, pair in enumerate(readouts):
        if pair is None:
            continue
        string, fret = pair[1]
        f0 = 440 * 2 ** ((TUNING[string - 1] + fret - 69) / 12)
        ring = sum(
            np.sin(2 * np.pi * t * f0 * h) * np.exp(-t * (4 + h)) / h
            for h in range(1, 7)
        )
        ring *= np.minimum(t * 160, 1)
        start = round((i * SECONDS_PER_NOTE + 0.24) * rate)
        track[start : start + len(ring)] = ring * 0.27
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(np.rint(np.clip(track, -1, 1) * 32767).astype("<i2").tobytes())


def render(notes, out, audio, ffmpeg):
    from scripts.render_guitar_demo import render_frame

    cards = [(f"card-{i:02d}.png", note) for i, note in enumerate(notes)]
    for i, (path, note) in enumerate(cards):
        render_frame(note, i + 1, len(notes), out / path, audio)
    # Repeat the last image to preserve its full duration in concat demuxing.
    playlist = "".join(
        f"file '{name}'\nduration {SECONDS_PER_NOTE}\n" for name, _ in cards
    )
    (out / "playlist.txt").write_text(playlist + f"file '{cards[-1][0]}'\n")
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "1",
        "-i",
        "playlist.txt",
    ]
    if audio:
        play_note(
            out / "predicted_notes.wav",
            [note["methods"]["scaled"]["readout"] for note in notes],
        )
        command += ["-i", "predicted_notes.wav", "-c:a", "aac"]
    subprocess.run(
        command
        + [
            "-t",
            str(len(notes) * SECONDS_PER_NOTE),
            "-r",
            str(FPS),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "guitar-demo.mp4",
        ],
        cwd=out,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--samples", nargs="+", default=REAL[1:], choices=REAL)
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Render the demo without synthesized notes",
    )
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument(
        "--ffmpeg", default="ffmpeg", help="FFmpeg executable with H.264 support"
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    notes = real_notes(args.samples)
    metrics = dict(
        source="IMG_1456.MOV extracted stills",
        synthetic=synthetic_check(),
        notes=[
            dict(
                sample=note["name"] + ".png",
                source_seconds=note["time"],
                predicted_pair=as_contact(note["obs"], note["fit"].pair),
                scale=note["fit"].scale,
                reference=note["reference"],
                **note["methods"],
            )
            for note in notes
        ],
    )
    save(args.output / "metrics.json", metrics)
    if not args.metrics_only:
        render(notes, args.output, not args.silent, args.ffmpeg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
