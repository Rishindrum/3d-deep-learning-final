"""Bounded fingertip refinement along camera rays for strings and key surfaces."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

CONTACT_SD_MM = 2.5
DEPTH_SD_MM = 15.0
MAX_SHIFT_MM = 40.0
FREE = (-1, -1)


@dataclass(frozen=True)
class Hypotheses:
    features: np.ndarray
    shifts: np.ndarray

    def index(self, finger, region):
        return int(np.ravel_multi_index((finger, region), self.shifts.shape))

    def pair(self, index):
        return tuple(map(int, np.unravel_index(index, self.shifts.shape)))


def closest_along_rays(points, centers, axes, half):
    """Minimize squared distance to a bounded region plus a quadratic depth prior."""
    directions = points / np.linalg.norm(points, axis=1, keepdims=True)
    delta = np.einsum("pri,rji->prj", points[:, None] - centers, axes)
    local_ray = np.einsum("pi,rji->prj", directions, axes)
    regularize = (CONTACT_SD_MM / DEPTH_SD_MM) ** 2
    left = np.full(delta.shape[:2], -MAX_SHIFT_MM)
    right = np.full_like(left, MAX_SHIFT_MM)
    for _ in range(28):
        mid = (left + right) / 2
        local = delta + mid[..., None] * local_ray
        local[..., :2] -= np.clip(local[..., :2], -half, half)
        derivative = np.sum(local * local_ray, axis=-1) + regularize * mid
        left = np.where(derivative < 0, mid, left)
        right = np.where(derivative >= 0, mid, right)
    shift = (left + right) / 2
    local = delta + shift[..., None] * local_ray
    local[..., :2] -= np.clip(local[..., :2], -half, half)
    return shift, np.linalg.norm(local, axis=-1)


def describe(obs):
    """Use geometric quantities that have the same definition for keys and strings."""
    obj = obs.obj
    points = obs.hand.points
    shift, fitted_gap = closest_along_rays(points, obj.centers, obj.axes, obj.half)
    raw_gap = obj.distances(points)
    # Convert image distance to approximate millimeters at the starting depth.
    projected_gap = obj.image_distances(obs.camera, obs.pixels)
    focal = np.sqrt(obs.camera.matrix[0, 0] * obs.camera.matrix[1, 1])
    image_gap = projected_gap * (points[:, 2:3] / focal)
    image_gap = np.where(obs.visible[:, None], image_gap, 0)
    visible = np.broadcast_to(obs.visible[:, None], shift.shape)
    inputs = np.stack(
        (
            np.ones_like(shift),
            np.log1p(raw_gap / 5),
            np.log1p(fitted_gap / 2.5),
            np.log1p(image_gap / 2.5),
            np.abs(shift) / MAX_SHIFT_MM,
            visible,
        ),
        axis=-1,
    )
    # The categorical free-motion alternative has a fixed zero logit.
    features = np.concatenate([inputs.reshape(-1, inputs.shape[-1]), np.zeros((1, 6))])
    return Hypotheses(features, shift)


def fit_ranker(examples):
    """Fit one shared score to a calibration family. No target identity enters the features."""
    data = np.stack([item.features for item, _ in examples])
    labels = np.array(
        [
            len(item.features) - 1 if pair == FREE else item.index(*pair)
            for item, pair in examples
        ]
    )
    correct = data[np.arange(len(data)), labels]

    def objective(weight):
        scores = data @ weight
        log_norm = logsumexp(scores, axis=1, keepdims=True)
        prob = np.exp(scores - log_norm)
        loss = np.mean(log_norm[:, 0] - scores[np.arange(len(scores)), labels])
        grad = np.mean(np.einsum("ni,nik->nk", prob, data) - correct, axis=0)
        return loss + 0.005 * (weight[1:] @ weight[1:]), grad + 0.01 * np.r_[
            0, weight[1:]
        ]

    result = minimize(objective, np.zeros(data.shape[-1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Ray ranker fit failed: {result.message}")
    return result.x


def leading_contact(hypotheses, weights, *, regions=None, known_active=False):
    """Return the leading active pair and its probability including free motion."""
    scores = hypotheses.features @ weights
    if regions is not None:
        allowed = np.broadcast_to(regions, hypotheses.shifts.shape).ravel()
        scores[:-1] = np.where(allowed, scores[:-1], -np.inf)
    if not np.isfinite(scores[:-1]).any():
        return FREE, 0.0
    if known_active:
        scores[-1] = -np.inf
    index = int(np.argmax(scores[:-1]))
    probability = float(np.exp(scores[index] - logsumexp(scores)))
    return hypotheses.pair(index), probability


def apply_shift(hand, finger, shift_mm, shared_fraction=0.0):
    """Transport a depth correction along each original vertex's own camera ray."""
    distances = np.linalg.norm(hand.vertices, axis=1)
    deformation = shared_fraction + (1 - shared_fraction) * hand.weights[finger]
    scale = 1 + np.maximum(shift_mm * deformation, -0.5 * distances) / distances
    return hand.vertices * scale[:, None]


def update(obs, hypotheses, pair, probability=1.0, shared_fraction=0.0):
    if pair == FREE:
        return obs.hand.vertices
    return apply_shift(
        obs.hand, pair[0], hypotheses.shifts[pair] * probability, shared_fraction
    )


@dataclass(frozen=True)
class DepthDecision:
    pair: tuple[int, int]
    probability: float
    median_mm: float
    gain_mm: float


def depth_decision(hypotheses, weights, *, log_prior=0.0):
    """Rank an action and estimate shared depth separately.

    The weighted median minimizes absolute shift error conditional on contact.
    The gain score includes free motion as zero shift, so an uncertain action
    can still justify correction if its alternatives imply similar depths.
    """
    scores = hypotheses.features @ weights
    logits = scores[:-1].reshape(hypotheses.shifts.shape) + log_prior
    if not np.isfinite(logits).any():
        return DepthDecision(FREE, 0.0, 0.0, 0.0)
    scores[:-1] = logits.ravel()
    mass = np.exp(scores - logsumexp(scores))
    shifts = hypotheses.shifts.ravel()
    order = np.argsort(shifts)
    cumulative = np.cumsum(mass[order])
    mid = np.searchsorted(cumulative, cumulative[-1] / 2)
    step = shifts[order[mid]]
    gain = mass[:-1] @ (np.abs(shifts) - np.abs(shifts - step)) - mass[-1] * abs(step)
    top = int(np.argmax(scores[:-1]))
    return DepthDecision(
        hypotheses.pair(top), float(mass[top]), float(step), float(gain)
    )


def support_prior(obs, tolerance_mm=10.0):
    """Penalize contacts that would leave other fingertips below the target plane."""
    normal = obs.obj.axes[0, 2]
    heights = (obs.hand.points - obs.obj.centers[0]) @ normal
    return -((heights - heights.min()) / tolerance_mm)[:, None]
