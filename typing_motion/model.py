"""Dense motion-only features and shared CPU detectors. No file or label access in predict()."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d
from torch import nn

from .data import FPS

SEED = 5372
LEARNED = ("single", "no_height", "ordered")
METHODS = ("nearest", "down_up", *LEARNED)
OFFSETS = np.arange(-6, 7, 2)
STEP_MS = 1000 / FPS


@dataclass(frozen=True)
class Observation:
    time_ms: np.ndarray
    xyz_mm: np.ndarray
    visible: np.ndarray

    @classmethod
    def read(cls, path: Path):
        with np.load(path) as data:
            if set(data.files) != {"time_ms", "xyz_mm", "visible"}:
                raise ValueError("Unexpected field in observation file")
            return cls(**data)


@dataclass(frozen=True)
class Plane:
    centers: np.ndarray
    origin: np.ndarray
    basis: np.ndarray
    pitch: float

    @classmethod
    def fit(cls, keys, train):
        origin = keys.mean(0)
        normal = np.linalg.svd(keys - origin)[2][-1]
        if np.median((train.xyz_mm[train.visible] - origin) @ normal) < 0:
            normal = -normal
        # Project A-to-L onto the fitted plane. All distances use the same pitch.
        across = keys[11] - keys[0]
        across -= normal * (across @ normal)
        across /= np.linalg.norm(across)
        basis = np.stack([across, np.cross(normal, across), normal], axis=1)
        centers = (keys - origin) @ basis
        distances = np.linalg.norm(centers[:, None, :2] - centers[None, :, :2], axis=-1)
        np.fill_diagonal(distances, np.inf)
        return cls(centers, origin, basis, float(np.median(distances.min(1))))


class Tracks:
    """Local coordinates in key pitches, with no recording identity or clock origin."""

    def __init__(self, obs, plane):
        self.t = obs.time_ms
        self.pos = ((obs.xyz_mm - plane.origin) @ plane.basis / plane.pitch).astype('f')
        self.keys = (plane.centers / plane.pitch).astype('f')
        self.visible = obs.visible
        # Only score 13-tick windows with motion support. Individual occlusions
        # remain in the feature mask. This policy never consults an event time.
        self.valid = np.zeros(len(self.t), bool)
        if len(self.t) >= 13:
            self.valid[6:-6] = np.lib.stride_tricks.sliding_window_view(
                self.visible.any(axis=1), 13).all(axis=1)

    def batches(self, size=1024):
        frames = np.flatnonzero(self.valid)
        for start in range(0, len(frames), size):
            block = frames[start:start+size]
            row, digit = np.nonzero(self.visible[block])
            frame = block[row]
            xy = self.pos[frame, digit, :2]
            delta = xy[:, None] - self.keys[None, :, :2]
            sq = np.einsum("ijk,ijk->ij", delta, delta)
            key = np.argsort(sq, axis=1, kind="stable")[:, :7]
            yield np.repeat(frame, 7), np.repeat(digit, 7), key.ravel()

    def features(self, f, d, k):
        ticks = f[:, None] + OFFSETS
        p = self.pos[ticks, d[:, None]]
        vis = self.visible[ticks, d[:, None]]
        xy = p[:, :, :2] - self.keys[k, None, :2]
        height = p[:, :, 2]
        # Derivative in pitches per 100 ms, with one-sided endpoints.
        a, b = [0, 0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 6]
        velocity = (height[:, b] - height[:, a]) * np.array([3, 1.5, 1.5, 1.5, 1.5, 1.5, 3], 'f')
        velocity *= vis[:, b] & vis[:, a]
        features = np.stack([xy[..., 0], xy[..., 1], np.linalg.norm(xy, axis=-1),
                             height, velocity, vis], axis=2)
        features[~vis] = 0
        return features


def inputs(x, mode):
    if mode == "single":
        x = np.repeat(x[:, 3:4], 7, axis=1)
        x[..., 4] = 0  # No neighbor-derived velocity in the static control.
    elif mode == "no_height":
        x = x.copy()
        x[..., 3] = 0  # Relative vertical motion is still available.
    elif mode != "ordered":
        raise ValueError(mode)
    return torch.from_numpy(x.reshape(len(x), -1))


def sample_training(tr, refs, seed):
    """Select training rows only after constructing motion-only candidates."""
    rng = np.random.default_rng(seed)
    labels = np.full((len(tr.t), 26), -2, np.int8)
    # Resolve overlaps by preferring the closest labeled frame.
    for offset in (-1, 1, 0):
        frames = np.rint(refs[:, 0] / STEP_MS).astype(int) + offset
        keep = (frames >= 0) & (frames < len(tr.t))
        labels[frames[keep], refs[keep, 1]] = refs[keep, 2]
    xs, ys = [], []
    for f, d, k in tr.batches():
        label = labels[f, k]
        positive = d == label
        # Sample from the continuous recording, including idle periods.
        # Oversample near-key negatives, exclude indeterminate digit labels.
        rate = np.where(np.arange(len(f)) % 7 == 0, .07, .012)
        take = positive | ((label != -1) & (rng.random(len(f)) < rate))
        xs.append(tr.features(f[take], d[take], k[take]))
        ys.append(positive[take])
    return np.concatenate(xs), np.concatenate(ys)


def fit_models(samples, epochs=10):
    features = np.concatenate([s[0] for s in samples])
    target = torch.from_numpy(np.concatenate([s[1] for s in samples])).float()
    models = {}
    for mode in LEARNED:
        torch.manual_seed(SEED)
        x = inputs(features, mode)
        model = nn.Sequential(nn.Linear(x.size(1), 32), nn.ReLU(),
                              nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0))
        for _ in range(epochs):
            for batch in torch.randperm(len(x)).split(2048):
                optimizer.zero_grad(set_to_none=True)
                loss(model(x[batch]).flatten(), target[batch]).backward()
                optimizer.step()
        models[mode] = model.eval()
    return models


def peaks(times, scores, digits):
    """Return columns score, relative ms, key index and digit index."""
    largest = maximum_filter1d(scores, 7, axis=0, mode="constant", cval=-np.inf)
    f, k = np.nonzero(np.isfinite(scores) & (scores == largest))
    last = np.full(26, -4)
    take = np.zeros(len(f), bool)
    for ix, (frame, key) in enumerate(zip(f, k)):
        if frame - last[key] > 3:
            take[ix] = True
            last[key] = frame
    f, k = f[take], k[take]
    return np.column_stack([scores[f, k], times[f], k, digits[f, k]])


@torch.inference_mode()
def predict(tr, models):
    """Predict every method on the same continuous grid. No reference argument."""
    dense = {m: np.full((len(tr.t), 26), -np.inf, 'f') for m in METHODS}
    chosen = {m: np.full_like(v, 10, dtype=np.int8) for m, v in dense.items()}
    for f, d, k in tr.batches():
        x = tr.features(f, d, k)
        h, radius = x[:, :, 3], x[:, 3, 2]
        drop = np.minimum(h[:, 0], h[:, -1]) - h[:, 3]
        score = dict(nearest=-np.hypot(radius, h[:, 3] - tr.keys[k, 2]),
                     down_up=np.where(x[:, 0, 5] * x[:, -1, 5], drop, 0) - .5*radius)
        for mode in LEARNED:
            score[mode] = models[mode](inputs(x, mode)).flatten().sigmoid().numpy()
        for mode, values in score.items():
            np.maximum.at(dense[mode], (f, k), values)
            best = dense[mode][f, k] == values
            np.minimum.at(chosen[mode], (f[best], k[best]), d[best])
    return ({m: peaks(tr.t, dense[m], chosen[m]) for m in METHODS},
            np.isfinite(dense["nearest"]))
