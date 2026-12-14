"""Check relative fingertip height on measured typing motion with logged key and time."""

import argparse
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from handcontact import typing_pose as pose
from handcontact.adapters import ROOT, read
from handcontact.io import save
from typing_motion.data import LAYOUT, layout
from typing_motion.metrics import supported
from typing_motion.model import Observation, Plane, Tracks, STEP_MS


def assignments(start, cues, centers, offsets, pitch):
    """Use only key and timestamp, never the proxy digit, for the candidate set."""
    frame = np.rint(cues[:, 0] / STEP_MS).astype(int)
    key = cues[:, 1].astype(int)
    delta = start.xyz[frame] - centers[key, None]
    delta[:, :, 2] -= offsets
    visible = start.visible[frame]
    height = np.where(visible, delta[:, :, 2], np.inf)
    image = np.linalg.norm(pose.project_to_image_plane(delta), axis=2)
    image_cost = 0.5 * (image / (0.5 * pitch)) ** 2
    costs = {
        "lowest": height,
        "nearest_3d": np.linalg.norm(delta, axis=2),
        "image": image_cost,
        "support": image_cost + height / 10.0,
    }
    for name, cost in costs.items():
        digit = np.argmin(np.where(visible, cost, np.inf), axis=1)
        digit[~visible.any(axis=1)] = -1
        yield name, np.column_stack((cues, digit))


def run(records, data, output):
    splits = read(records / "manifest.json")["splits"]
    train = splits["train"][:3]
    keys, _ = layout(data / LAYOUT)
    plane = Plane.fit(keys, Observation.read(records / "observations" / f"{train[0]}.npz"))

    def load(person):
        obs = Observation.read(records / "observations" / f"{person}.npz")
        with np.load(records / "references" / f"{person}.npz") as reference:
            refs = supported(Tracks(obs, plane), reference["events"])
        return pose.to_local(obs, plane), refs

    development = [load(person) for person in train]
    offsets = pose.fit_marker_offsets(development, plane.centers)
    spread = pose.fit_marker_spread(development, plane.centers, offsets)
    results = {}
    for i, person in enumerate(splits["validation"]):
        reference, refs = load(person)
        frames, _, digit = pose.event_indices(refs)
        eligible = (digit >= 0) & reference.visible[frames, digit.clip(min=0)]
        for amplitude in pose.DEPTH_MM:
            start = pose.smooth(pose.corrupt(reference, amplitude, pose.SEED + 100 + i))
            group = results.setdefault(str(amplitude), {})
            for name, predictions in assignments(
                start, refs[:, :2], plane.centers, offsets, plane.pitch
            ):
                corrected = pose.refine(
                    start,
                    predictions,
                    plane.centers,
                    offsets,
                    plane.pitch,
                    gated=True,
                    event_spread=spread,
                    zero_prior=True,
                )
                stats = pose.evaluate_pose(
                    reference, corrected, start.xyz, refs, plane.centers, offsets
                )
                stats["digit_accuracy"] = float(
                    (predictions[eligible, 2] == digit[eligible]).mean()
                )
                group.setdefault(name, {})[person] = stats
    macro = {}
    for condition, methods in results.items():
        macro[condition] = {}
        for name, people in methods.items():
            macro[condition][name] = {
                key: float(np.mean([p[key] for p in people.values()]))
                for key in (
                    "digit_accuracy",
                    "active_median_mm",
                    "harmful_fraction",
                    "joint_at_known_time",
                )
            }
            print(condition, name, *[round(v, 4) for v in macro[condition][name].values()])
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, dict(macro=macro, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "runs/typing_pose/source")
    parser.add_argument("--data", type=Path, default=ROOT / "data/how_we_type")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/depth_ablation/typing.json")
    args = parser.parse_args()
    run(args.records, args.data, args.output)
