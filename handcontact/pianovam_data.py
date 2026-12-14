"""Prepare PianoVAM landmark windows with recording- and performer-disjoint splits."""

import csv
import io
import json
import time
from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np

REVISION = "bf69587774aa67d034664eed8f27fde33d7943ac"
DATASET = "PianoVAM/PianoVAM_v1"
HOST = "https://huggingface.co"
FPS = 60
STEP = np.array([-6, -4, -2, 0, 2, 4, 6])
CENTER = len(STEP) // 2
PITCHES = np.arange(21, 109)
BLACK = np.isin(PITCHES % 12, [1, 3, 6, 8, 10])
WHITE_BOUNDARY = np.cumsum(~BLACK)
KEY_X = WHITE_BOUNDARY - np.where(BLACK, 0, 0.5)
KEY_DEPTH = np.where(BLACK, 0.58, 1.0)
KEY_HALF_WIDTH = np.where(BLACK, 0.30, 0.50)
TIPS = [4, 8, 12, 16, 20]
SLOTS = 7


def fetch(path="", local=None):
    """Use a local mirror when supplied. Otherwise read a pinned revision into memory."""
    if local is not None:
        return (
            json.loads((local / "files.json").read_text())
            if not path
            else (local / path).read_bytes()
        )
    if not path:
        url = f"{HOST}/api/datasets/{DATASET}/revision/{REVISION}"
    else:
        url = f"{HOST}/datasets/{DATASET}/resolve/{REVISION}/{path}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                size = response.headers.get("Content-Length")
                data = response.read()
            if size is not None and len(data) != int(size):
                raise OSError(f"Incomplete response for {path}")
            return data if path else [x["rfilename"] for x in json.loads(data)["siblings"]]
        except (URLError, TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def split_records(index, metadata):
    ids = {
        p.removeprefix("Fingering_GT/").removesuffix(".tsv")
        for p in index
        if p.startswith("Fingering_GT/") and p.endswith(".tsv")
    }
    records = [r.copy() for r in metadata.values() if r["record_time"] in ids]
    if {r["record_time"] for r in records} != ids:
        raise ValueError("Missing recording metadata")
    val = {r["P1_name"] for r in records if r["split"] == "valid"}
    test = {r["P1_name"] for r in records if r["split"] == "test"}
    if val & test:
        raise ValueError("The validation and test performers overlap")
    for row in records:
        canonical = row["split"]
        if canonical in ("train", "ext-train"):
            row["group"] = "excluded" if row["P1_name"] in val | test else "train"
        elif canonical in ("valid", "test"):
            row["group"] = canonical
        else:
            raise ValueError(f"Unexpected split {canonical}")
    return sorted(records, key=lambda r: r["record_time"])


def notes(data, fingers=False):
    result = []
    for n in csv.DictReader(
        io.StringIO(data.decode("utf-8-sig").removeprefix("# ")), delimiter="\t"
    ):
        frame = int(np.floor(float(n["onset"]) * FPS + 0.5))
        pitch = int(n["note"]) - PITCHES[0]
        if not 0 <= pitch < len(PITCHES):
            raise ValueError(f"Unexpected piano pitch {n['note']}")
        if fingers:
            digit = int(n["finger"]) - 1 + 5 * ["L", "R"].index(n["hand"])
            result.append((frame, pitch, digit))
        else:
            result.append((frame, pitch))
    return np.asarray(result, dtype=int)


def keyboard_transform(record):
    corners = [tuple(map(float, record["Point_" + c].split(","))) for c in ("LT", "RT", "RB", "LB")]
    return cv2.getPerspectiveTransform(
        np.float32(corners), np.float32([[0, 0], [52, 0], [52, 1], [0, 1]])
    )


@dataclass
class Clip:
    frames: np.ndarray  # positions [frame, digit, xy, z, joint deltas]
    start: int
    midi: np.ndarray
    labels: np.ndarray


def clip(record, local):
    name = record["record_time"]
    labels = notes(fetch(f"Fingering_GT/{name}.tsv", local), True)
    midi = notes(fetch(f"TSV/{name}.tsv", local))
    if not np.array_equal(midi[: len(labels)], labels[:, :2]):
        raise ValueError(f"Fingering and MIDI timestamps disagree for {name}")
    # A simultaneous cluster may cross the last annotated row. Use its MIDI for
    # activation, and mask its missing finger labels during supervised fitting.
    start = max(0, labels[:, 0].min() - 30)
    end = labels[:, 0].max() + 31
    raw = json.loads(fetch(f"Handskeleton/{name}.json", local))
    frames = np.full((end - start + 2 * STEP[-1], 10, 6), np.nan, dtype=np.float32)
    transform = keyboard_transform(record)
    for i, n in enumerate(range(start - STEP[-1], end + STEP[-1])):
        row = raw.get(str(n), {})
        for hand, side in enumerate(("Left", "Right")):
            landmarks = row.get(side)
            if landmarks is None:
                continue
            xyz = np.asarray(landmarks, dtype=np.float32)
            # The release stores normalized MediaPipe coordinates in the original video.
            xy = cv2.perspectiveTransform((xyz[:, :2] * np.float32([1920, 1080]))[None], transform)[
                0
            ]
            delta = xy[TIPS] - xy[np.asarray(TIPS) - 1]
            frames[i, hand * 5 : (hand + 1) * 5] = np.column_stack(
                (
                    xy[TIPS],
                    xyz[TIPS, 2] * 52,
                    delta,
                    (xyz[TIPS, 2] - xyz[np.asarray(TIPS) - 1, 2]) * 52,
                )
            )
    midi = midi[(midi[:, 0] >= start) & (midi[:, 0] < end)]
    return Clip(frames, start, midi, labels)


def candidates(video):
    """Fixed set of seven keys per digit, chosen using the center frame's x position."""
    center = video.frames[STEP[-1] : -STEP[-1]]
    present = np.isfinite(center[..., 0])
    frame, digit = np.where(present)
    x = center[frame, digit, 0]
    nearby = np.argsort(np.abs(x[:, None] - KEY_X), axis=1, kind="stable")[:, :SLOTS]
    return np.repeat(frame + video.start, SLOTS), np.repeat(digit, SLOTS), nearby.ravel()


def features(video, frame, digit, key):
    frames = frame[:, None] - video.start + STEP[-1] + STEP
    pose = video.frames[frames, digit[:, None]].copy()
    present = np.isfinite(pose[..., 0])
    pose[..., 0] -= KEY_X[key, None]
    y = pose[..., 1]
    dx = np.maximum(np.abs(pose[..., 0]) - KEY_HALF_WIDTH[key, None], 0)
    dy = np.maximum(np.maximum(-y, y - KEY_DEPTH[key, None]), 0)
    gap = np.hypot(dx, dy * 5)
    # A small centrality term resolves exact ties in overlapping projected keys.
    proximity = -(gap + 0.05 * np.abs(pose[..., 0]) + 0.10 * ((~BLACK[key, None]) & (y < 0.55)))
    window = np.concatenate((np.clip(pose, -12, 12), present[..., None]), axis=-1)
    static = np.column_stack((BLACK[key], digit / 9.0, np.equal(digit % 5, 0)))
    return np.nan_to_num(window), static.astype(np.float32), proximity[:, CENTER]


def targets(video, frame, digit, key):
    """Framewise supervision with ±1 frame tolerance and unknown-digit masking."""
    frames = np.arange(frame.min() - 1, frame.max() + 2)
    key_on = np.zeros((len(frames), 88), bool)
    named = np.zeros_like(key_on)
    active = np.zeros((len(frames), 88, 10), bool)
    for delta in (-1, 0, 1):
        t, k = video.midi.T
        loc = t - frames[0] + delta
        good = (loc >= 0) & (loc < len(frames))
        key_on[loc[good], k[good]] = True
        t, k, d = video.labels.T
        loc = t - frames[0] + delta
        good = (loc >= 0) & (loc < len(frames))
        named[loc[good], k[good]] = True
        active[loc[good], k[good], d[good]] = True
    i = frame - frames[0]
    return active[i, key, digit], ~key_on[i, key] | named[i, key]
