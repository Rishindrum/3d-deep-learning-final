"""Controlled depth recovery on independently measured typing trajectories."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

from typing_motion.model import Observation, STEP_MS

SEED = 62107
TILT_DEG = 35
RAY = np.array([0.0, -np.sin(np.deg2rad(TILT_DEG)), np.cos(np.deg2rad(TILT_DEG))])
DEPTH_MM = (0, 6, 12)


@dataclass(frozen=True)
class PoseInput:
    xyz: np.ndarray
    visible: np.ndarray


def project_to_image_plane(xyz):
    """Orthographic projection into the plane perpendicular to the virtual viewing ray."""
    return xyz - (xyz @ RAY)[..., None] * RAY


def band_limited_noise(rng, frames, channels, sigma):
    white = rng.normal(size=(frames, channels))
    smooth = gaussian_filter1d(white, sigma, axis=0, mode="reflect")
    return smooth / smooth.std(axis=0).clip(1e-8)


def corrupt(pose, depth_mm, seed, *, independent_hands=False):
    """Corrupt real recorded motion. Keep actual visibility and never use key events."""
    rng = np.random.default_rng(seed)
    n, digits = pose.xyz.shape[:2]
    global_bias = band_limited_noise(rng, n, 1, 22)
    if independent_hands:
        # Keep left-hand drift, individual digit noise and pixel jitter paired.
        right = band_limited_noise(np.random.default_rng([seed, 1]), n, 1, 22)
        global_bias = np.repeat(np.hstack([global_bias, right]), 5, axis=1)
    digit_bias = band_limited_noise(rng, n, digits, 7)
    depth_error = depth_mm * (0.85 * global_bias + 0.35 * digit_bias)
    jitter = project_to_image_plane(rng.normal(0, 1.25, size=pose.xyz.shape))
    out = pose.xyz + jitter + depth_error[..., None] * RAY
    return PoseInput(np.where(pose.visible[..., None], out, 0), pose.visible)


def smooth(pose):
    """Light contact-free smoothing with the same starting pose in both refinements."""
    weight = gaussian_filter1d(pose.visible.astype(float), 1.0, axis=0, radius=2)
    filtered = gaussian_filter1d(pose.xyz * pose.visible[..., None], 1.0, axis=0, radius=2)
    return PoseInput(filtered / np.maximum(weight[..., None], 1e-8), pose.visible)


def to_local(obs, plane):
    xyz = (obs.xyz_mm - plane.origin) @ plane.basis
    return PoseInput(np.where(obs.visible[..., None], xyz, 0), obs.visible)


def to_observation(pose, time, plane):
    xyz = pose.xyz @ plane.basis.T + plane.origin
    return Observation(time, xyz, pose.visible)


def event_indices(events):
    times, targets, digits = events.T
    return np.rint(times / STEP_MS).astype(int), targets.astype(int), digits.astype(int)


def fit_marker_offsets(training, centers):
    """Learn the marker's likely height above the key center on training people only."""
    samples = [[] for _ in range(10)]
    for pose, events in training:
        f, k, d = event_indices(events)
        use = (d >= 0) & (f >= 0) & (f < len(pose.xyz))
        for t, key, digit in zip(f[use], k[use], d[use], strict=True):
            if pose.visible[t, digit]:
                samples[digit].append(pose.xyz[t, digit, 2] - centers[key, 2])
    global_offset = np.median([z for sample in samples for z in sample])
    return np.array(
        [
            (len(s) * np.median(s) + 30 * global_offset) / (len(s) + 30) if s else global_offset
            for s in samples
        ]
    )


def fit_marker_spread(training, centers, offsets):
    """Estimate event-to-marker scatter from contact-free smoothing on training tracks."""
    residuals = []
    for pose, events in training:
        f, k, d = event_indices(events)
        supported = (d >= 0) & (f >= 0) & (f < len(pose.xyz))
        f, k, d = f[supported], k[supported], d[supported]
        pose_smoothed = smooth(pose)
        valid = pose.visible[f, d]
        residuals.extend(pose_smoothed.xyz[f, d, 2][valid] - (centers[k, 2] + offsets[d])[valid])
    scale = 1.4826 * np.median(np.abs(residuals - np.median(residuals)))
    return float(max(2, scale) / RAY[2])


def shared_update(weight, shift, event_spread, *, zero_prior):
    """Posterior depth bias with an optional point mass at zero correction."""
    prior_sd = 8.0
    precision = weight / event_spread**2
    information = shift / event_spread**2
    # Bayes factor between a Gaussian depth shift and exactly zero shift.
    # Temper the event likelihood since neighboring keystrokes are correlated.
    precision *= 0.65
    information *= 0.65
    estimate = information / (precision + prior_sd**-2)
    if not zero_prior:
        return estimate, np.ones_like(estimate)
    log_bayes_factor = 0.5 * (information * estimate - np.log1p(precision * prior_sd**2))
    reliability = expit(log_bayes_factor - np.log(4.0))
    return estimate, reliability


def refine(
    pose,
    events,
    centers,
    offsets,
    pitch,
    *,
    gated,
    event_spread=None,
    zero_prior=False,
    rays=RAY,
    shared_sigma=5,
    local_fraction=1.0,
    event_weights=None,
):
    """Fuse event-conditioned depth corrections and preserve the smoothed projection."""
    n, fingers = pose.xyz.shape[:2]
    f, k, d = event_indices(events)
    use = (d >= 0) & (f >= 0) & (f < n)
    f, k, d = f[use], k[use], d[use]
    visible = pose.visible[f, d]
    f, k, d = f[visible], k[visible], d[visible]
    rays = np.broadcast_to(rays, pose.xyz.shape)
    clear = np.abs(rays[f, d, 2]) >= 0.1
    f, k, d = f[clear], k[clear], d[clear]
    points = pose.xyz[f, d]
    directions = rays[f, d]
    correction = (centers[k, 2] + offsets[d] - points[:, 2]) / directions[:, 2]
    intersection = points + correction[:, None] * directions
    proximity = np.linalg.norm(intersection[:, :2] - centers[k, :2], axis=1)
    if gated:
        # We downweight a poor in-plane fit and limit updates far from the observation.
        weight = np.exp(-0.5 * (proximity / (0.50 * pitch)) ** 2)
        correction = np.clip(correction, -20.0, 20.0)
    else:
        weight = np.ones(len(f))
    if event_weights is not None:
        weight *= np.asarray(event_weights)[use][visible][clear]
    shared_weight = np.zeros(n)
    shared_shift = np.zeros(n)
    digit_weight = np.zeros((n, fingers))
    digit_shift = np.zeros_like(digit_weight)
    np.add.at(shared_weight, f, weight)
    np.add.at(shared_shift, f, correction * weight)
    np.add.at(digit_weight, (f, d), weight)
    np.add.at(digit_shift, (f, d), correction * weight)
    # Shared scale is wider because modeled camera-depth drift affects both hands.
    radius = round(2.4 * shared_sigma)
    sg = dict(sigma=shared_sigma, radius=radius, axis=0, mode="constant")
    dg = dict(sigma=2.0, radius=5, axis=0, mode="constant")
    shared = gaussian_filter1d(shared_shift, **sg) / (
        gaussian_filter1d(shared_weight, **sg) + 0.025
    )
    reliability = np.ones(n)
    if event_spread is not None:
        kernel = np.zeros(2 * radius + 1)
        kernel[radius] = 1
        peak_weight = gaussian_filter1d(kernel, **sg)[radius]
        shared, reliability = shared_update(
            gaussian_filter1d(shared_weight, **sg) / peak_weight,
            gaussian_filter1d(shared_shift, **sg) / peak_weight,
            event_spread,
            zero_prior=zero_prior,
        )
    # Residual local updates can make a digit-specific correction without dragging other tips.
    residual = digit_shift - shared[:, None] * digit_weight
    local = gaussian_filter1d(residual, **dg) / (gaussian_filter1d(digit_weight, **dg) + 0.055)
    shift = reliability[:, None] * (shared[:, None] + local_fraction * local)
    result = pose.xyz + shift[..., None] * rays
    return np.where(pose.visible[..., None], result, pose.xyz)


def adaptive_pooling(start, shared, separate):
    """Favor per-hand correction when the two estimates disagree about depth."""
    shift = (separate - start.xyz) @ RAY
    by_hand = shift.reshape(len(shift), 2, 5)
    visible = start.visible.reshape(by_hand.shape)
    center = (by_hand * visible).sum(axis=2) / visible.sum(axis=2).clip(min=1)
    disagreement = np.abs(center[:, 0] - center[:, 1])
    # With weak or similar estimates the shared update provides shrinkage.
    # The 3 mm pilot width is close to the development marker scatter.
    mix = (1 - np.exp(-0.5 * (disagreement / 3.0) ** 2))[:, None, None]
    return shared + mix * (separate - shared)


def evaluate_pose(reference, xyz, smooth_xyz, refs, centers, offsets):
    """Evaluate against measured marker positions and score onset-conditioned readout."""
    frame, key, digit = event_indices(refs)
    use = (digit >= 0) & (frame >= 0) & (frame < len(xyz))
    frame, key, digit = frame[use], key[use], digit[use]
    use = reference.visible[frame, digit]
    frame, key, digit = frame[use], key[use], digit[use]
    delta = xyz - reference.xyz
    error = np.linalg.norm(delta, axis=-1)
    active = error[frame, digit]
    baseline = np.linalg.norm(smooth_xyz[frame, digit] - reference.xyz[frame, digit], axis=-1)
    depth = np.abs((delta @ RAY)[frame, digit])
    distance = xyz[frame, :, None] - centers
    distance[:, :, :, 2] -= offsets[None, :, None]
    norm = np.linalg.norm(distance, axis=-1)
    norm[~reference.visible[frame]] = np.inf
    which = norm.reshape(len(frame), -1).argmin(axis=1)
    norm_known_finger = norm[np.arange(len(frame)), digit]
    px_drift = np.linalg.norm(project_to_image_plane(xyz - smooth_xyz), axis=-1)
    return dict(
        events=len(active),
        active_median_mm=float(np.median(active)),
        active_p95_mm=float(np.percentile(active, 95)),
        active_depth_median_mm=float(np.median(depth)),
        marker_median_mm=float(np.median(error[reference.visible])),
        harmful_fraction=float(np.mean(active > baseline + 2)),
        helped_fraction=float(np.mean(active < baseline - 2)),
        oracle_finger_target_accuracy=float(np.mean(norm_known_finger.argmin(axis=1) == key)),
        joint_at_known_time=float(np.mean(which == digit * len(centers) + key)),
        projection_change_max_mm=float(px_drift[reference.visible].max()),
    )
