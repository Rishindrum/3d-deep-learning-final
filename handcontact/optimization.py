"""Batched energy minimization across alternative single-contact explanations."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import softmax
from scipy.spatial.transform import Rotation

from .geometry import ContactEvent, Prediction

ABLATIONS = (
    "local_only",
    "global_only",
    "fixed_scale",
    "no_image",
    "single",
    "no_collision",
    "forced",
)


@dataclass(frozen=True)
class Settings:
    steps: int = 36
    image_px: float = 6.0
    contact_mm: float = 1.0
    collision_mm: float = 0.5
    displacement_mm: float = 20.0


def candidates(obs, finger=None, variant="M1"):
    d3 = obs.obj.distances(obs.hand.points)
    d2 = obs.obj.image_distances(obs.camera, obs.pixels)
    pairs = []
    for i in range(len(d3)):
        if finger is not None and i != finger:
            continue
        ids = set(np.argsort(d3[i], kind="stable")[:5])
        if obs.visible[i] and variant != "no_image":
            ids.update(np.argsort(d2[i], kind="stable")[:5])
        pairs.extend((i, int(j)) for j in sorted(ids))
    if variant == "single":
        pairs = [min(pairs, key=lambda ij: d3[ij])]
    return pairs + [(-1, -1)]


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


def project(points, camera):
    from .baselines import legacy

    return legacy.project(
        points,
        dict(
            camera_matrix=camera.matrix,
            distortion_coefficients=dict(zip(legacy.DISTORTION, camera.distortion)),
        ),
    )


def bounded_vector(x, limit):
    # Projection onto a ball constrains the vector norm, including diagonal steps.
    norm = x.norm(dim=1, keepdim=True)
    return x * (limit / norm.clamp_min(limit))


def rotate(points, w):
    angle = w.norm(dim=-1, keepdim=True)[:, None]
    cross = torch.linalg.cross(w[:, None], points)
    return (
        points
        + torch.sinc(angle / np.pi) * cross
        + 0.5 * torch.sinc(angle / (2 * np.pi)).square() * torch.linalg.cross(w[:, None], cross)
    )


def collision_loss(points, boxes):
    centers, axes, extent = boxes
    delta = points[:, :, None] - centers
    q = torch.einsum("bpni,nji->bpnj", delta, axes).abs() - extent
    inside = torch.relu(-q.amax(-1)).amax(-1)
    return inside.square().mean(1)


def fit(obs, settings=Settings(), variant="M1", finger=None):
    """Optimize each candidate's 10 parameters. One extra row represents free motion."""
    hand, obj = obs.hand, obs.obj
    pairs = candidates(obs, finger, variant)
    digits, regions = np.array(pairs).T
    active = tensor(digits >= 0)[:, None]
    digits = digits.clip(0)
    center = hand.vertices.mean(0)
    # Sample the tips and the deepest point of the original mesh for collision.
    normal = obj.axes[0, 2]
    lowest = (hand.vertices @ normal).argmin()
    ids = np.r_[hand.tips, lowest]
    base = tensor(hand.vertices[ids] - center)
    weights = tensor(hand.weights[digits][:, ids])[:, :, None]
    target = tensor(obj.centers[regions])
    axes = tensor(obj.axes[regions, :2])
    half = tensor(obj.half[regions])
    image = tensor(obs.pixels)
    visible = tensor(obs.visible)
    boxes = obj.boxes()
    if boxes is not None:
        boxes = tuple(map(tensor, boxes))
    # The integrated squared gradient of the local displacement field is
    # quadratic in its amplitude. Precompute its coefficient per finger.
    faces = hand.faces
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    lengths = np.linalg.norm(hand.vertices[a] - hand.vertices[b], axis=1).clip(1e-6)
    gradients = (hand.weights[:, a] - hand.weights[:, b]) / lengths
    strain = tensor(np.mean(gradients**2, axis=1)[digits] / 0.06**2)
    params = torch.zeros((len(pairs), 10), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [params], max_iter=settings.steps, history_size=10, line_search_fn="strong_wolfe"
    )

    def energy():
        global_on = float(variant != "local_only")
        translation = bounded_vector(params[:, :3] * 10, 60.0) * global_on
        angles = bounded_vector(params[:, 3:6] * 0.09, np.deg2rad(15)) * global_on
        scale = (
            (0.04 * params[:, 6:7]).clamp(-0.15, 0.15) * global_on * float(variant != "fixed_scale")
        )
        local = params[:, 7:] * 8 * active * float(variant != "global_only")
        moved = rotate(base[None], angles) * (1 + scale[:, None]) + tensor(center)
        moved = moved + translation[:, None] + weights * local[:, None]
        tip = moved[torch.arange(len(pairs)), digits]
        delta = tip - target
        uv = (delta[:, None] * axes).sum(-1).clamp(-half, half)
        residual = delta - (uv[:, :, None] * axes).sum(1)
        cost = (residual / settings.contact_mm).square().sum(1) * active[:, 0]
        cost += (translation / settings.displacement_mm).square().sum(1)
        cost += (angles / 0.14).square().sum(1) + (scale[:, 0] / 0.08).square()
        cost += local.square().sum(1) * (1 / settings.displacement_mm**2 + strain)
        if variant != "no_image":
            error = (project(moved[:, :-1], obs.camera) - image) / settings.image_px
            robust = 2 * (torch.sqrt(1 + error.square().sum(-1)) - 1)
            cost += (robust * visible).sum(1) / visible.sum().clamp_min(1)
        if boxes is not None and variant != "no_collision":
            cost += collision_loss(moved, boxes) / settings.collision_mm**2
        return cost, torch.cat([translation, angles, scale, local], dim=1)

    def closure():
        optimizer.zero_grad()
        objective = energy()[0].sum()
        objective.backward()
        return objective

    optimizer.step(closure)
    with torch.no_grad():
        cost, motion = energy()
        if not torch.isfinite(cost).all():
            raise FloatingPointError("Invalid hypothesis cost")
        return np.array(pairs), cost.numpy(), motion.numpy(), optimizer.state[params]["n_iter"]


def select(obs, fitted, prior, temperature, variant="M1", finger=None):
    pairs, costs, motion, iterations = fitted
    valid = np.ones(len(pairs), bool)
    if finger is not None:
        valid = pairs[:, 0] == finger
    elif variant == "forced":
        valid = pairs[:, 0] >= 0
    scores = np.where(valid, costs + prior * (pairs[:, 0] < 0), np.inf)
    probability = softmax(-scores / temperature)
    best = np.argsort(scores, kind="stable")[: min(5, int(valid.sum()))]
    winner = best[0]
    alternatives = [
        dict(
            finger=int(pairs[k, 0]),
            region=int(pairs[k, 1]),
            energy=float(scores[k]),
            confidence=float(probability[k]),
        )
        for k in best
    ]
    finger, region = map(int, pairs[winner])
    params = motion[winner]
    shift, w, scale, local = params[:3], params[3:6], params[6], params[7:]
    hand = obs.hand
    center = hand.vertices.mean(0)
    vertices = Rotation.from_rotvec(w).apply(hand.vertices - center) * (1 + scale) + center + shift
    position = None
    if finger >= 0:
        vertices += hand.weights[finger, :, None] * local
        position = obs.obj.closest(vertices[hand.tips[finger]][None])[0, region]
    margin = float(probability[winner] - probability[best[1]]) if len(best) > 1 else 1.0
    limits = [
        np.linalg.norm(shift) >= 59.999,
        np.linalg.norm(w) >= np.deg2rad(14.999),
        abs(scale) >= 0.14999,
    ]
    diagnostics = dict(
        iterations=iterations,
        confidence=float(probability[winner]),
        margin=margin,
        motion=params.tolist(),
        bounds=list(map(bool, limits)),
    )
    return Prediction(vertices, ContactEvent(finger, region, position), diagnostics, alternatives)


def refine(obs, prior, temperature, settings=Settings(), variant="M1"):
    return select(obs, fit(obs, settings, variant), prior, temperature, variant)
