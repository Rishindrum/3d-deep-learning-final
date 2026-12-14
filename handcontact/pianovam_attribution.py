"""Distinguish nearby hand evidence from video outside estimated hand masks."""

import json
from functools import partial

import cv2
import numpy as np

from .pianovam_data import BLACK, REVISION, STEP, fetch, keyboard_transform
from .pianovam_video import HEIGHT, WIDTH, decode

MODES = ("outside_hand", "inside_hand", "mask_only")
FORMAT = 1
DILATE_PX = 5
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE_PX + 1,) * 2)


def load_landmarks(name, video, mirror=None):
    raw = json.loads(fetch(f"Handskeleton/{name}.json", mirror))
    points = np.full((len(video.frames), 2, 21, 2), np.nan, np.float32)
    first = video.start - STEP[-1]
    for i in range(len(points)):
        row = raw.get(str(first + i), {})
        for j, side in enumerate(("Left", "Right")):
            if row.get(side) is not None:
                points[i, j] = np.asarray(row[side], dtype=np.float32)[:, :2]
    return points


def hand_mask(points, top):
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for hand in points:
        finite = hand[np.isfinite(hand).all(axis=-1)]
        if len(finite) >= 3:
            xy = np.rint(finite * [WIDTH, 1080] - [0.25, top]).astype(np.int32)
            cv2.fillConvexPoly(mask, cv2.convexHull(xy), 255)
    return cv2.dilate(mask, KERNEL)


def average(values, valid, axis):
    count = valid.sum(axis=axis)
    return (values * valid).sum(axis=axis) / np.maximum(count, 1)


def masked_features(light, chroma, valid):
    """Compute edge differences only where both endpoints pass the mask."""
    front = light[:, :, :5]
    keep = valid[:, :, :5]
    pair = keep[:, 2:] & keep[:, :-2]
    signed = (front[:, 2:] - front[:, :-2]) * np.where(BLACK, 1, -1)[:, None, None]
    gradient = average(signed, pair, 2)
    positive = np.maximum(gradient - 10, 0)
    centroid = (positive @ np.arange(15)) / positive.sum(1).clip(1)
    return (
        np.column_stack(
            (
                np.maximum(gradient.max(1), 0),
                centroid * 16,
                average(front, keep, (1, 2)),
                average(chroma[:, :, :5], keep, (1, 2)) + 128,
                average(light[:, :, 5:8], valid[:, :, 5:8], (1, 2)),
                average(light[:, :, 8:], valid[:, :, 8:], (1, 2)),
                valid[:, :, 5:8].mean((1, 2)) * 255,
                valid[:, :, 8:].mean((1, 2)) * 255,
                keep.mean((1, 2)) * 255,
            )
        )
        .clip(0, 255)
        .round()
        .astype(np.uint8)
    )


def frame_features(points, rgb, source, top, i):
    mask = hand_mask(points[i], top)
    shape = (88, 17, 11)
    pixels = cv2.remap(rgb, source, None, cv2.INTER_LINEAR).reshape(*shape, 3)
    covered = cv2.remap(mask, source, None, cv2.INTER_NEAREST).reshape(shape) != 0
    light = cv2.cvtColor(pixels.reshape(88, -1, 3), cv2.COLOR_RGB2GRAY).reshape(shape).astype("f")
    chroma = pixels[..., 0].astype("f") - pixels[..., 2]
    # This control shares the same support and statistics but has no observed RGB.
    occupancy = covered.astype("f") * 255
    return np.concatenate(
        (
            masked_features(light, chroma, ~covered),
            masked_features(light, chroma, covered),
            masked_features(occupancy, np.zeros_like(chroma), np.ones_like(covered)),
        ),
        axis=1,
    )


def extract(record, video, out, mirror=None):
    name = record["record_time"]
    path = out / f"{name}.npz"
    signature = [
        REVISION,
        str(FORMAT),
        name,
        str(video.start),
        str(len(video.frames)),
        str(keyboard_transform(record).tolist()),
    ]
    if not path.exists():
        track_dir = out / "tracks"
        track_dir.mkdir(exist_ok=True)
        track_path = track_dir / f"{name}.npy"
        if track_path.exists():
            points = np.load(track_path)
        else:
            points = load_landmarks(name, video, mirror)
            np.save(track_path, points)
        if points.shape != (len(video.frames), 2, 21, 2):
            raise ValueError(f"Wrong landmark window for {name}")
        data, error = decode(
            record, video, mirror, extractor=partial(frame_features, points), channels=27
        )
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, data=data, signature=signature, error=error)
        tmp.replace(path)
    with np.load(path) as f:
        if f["signature"].tolist() != signature:
            raise ValueError(f"Incompatible mask cache {path}")
        arrays = dict(zip(MODES, np.split(f["data"], len(MODES), axis=2), strict=True))
        error = float(f["error"])
    frame, key = video.midi.T
    onset_coverage = arrays["inside_hand"][frame - video.start + STEP[-1], key, 8] / 255
    return arrays, dict(
        mean_front_coverage=float(onset_coverage.mean()),
        majority_covered=int((onset_coverage > 0.5).sum()),
        max_pts_error_frames=error,
    )
