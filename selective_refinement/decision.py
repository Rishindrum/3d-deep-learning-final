"""Rank active geometric fits and independently decide whether to apply one."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.transform import Rotation

from handcontact.optimization import select


@dataclass
class Evidence:
    pairs: np.ndarray
    energy: np.ndarray
    free: int
    choice_cost: np.ndarray
    displacement: np.ndarray
    reprojection: np.ndarray
    visible: np.ndarray
    free_gap: np.ndarray

    def rank(self, weight):
        active = np.flatnonzero(self.pairs[:, 0] >= 0)
        cost = self.energy[active] + weight * self.choice_cost[active]
        order = np.lexsort((self.pairs[active, 1], self.pairs[active, 0], cost))
        return active[order]

    def features(self, ranked):
        best = ranked[0]
        active_energy = np.sort(self.energy[ranked])
        margin = active_energy[1] - active_energy[0] if len(ranked) > 1 else 0
        return np.array([
            self.energy[self.free] - self.energy[best],
            margin,
            self.displacement[best],
            self.visible[best],
            self.reprojection[best],
            self.reprojection[self.free],
            self.free_gap[best],
        ])


def evidence(obs, fitted):
    pairs, energy, motion, _ = fitted
    free = int(np.flatnonzero((pairs == (-1, -1)).all(axis=1)).item())
    finger, region = pairs.clip(0).T
    hand = obs.hand
    center = hand.vertices.mean(0)
    rotation = Rotation.from_rotvec(motion[:, 3:6]).as_matrix()
    tips = np.einsum("bij,tj->bti", rotation, hand.points - center)
    tips = tips * (1 + motion[:, 6, None, None]) + center + motion[:, None, :3]
    weights = hand.weights[finger][:, hand.tips]
    tips += weights[:, :, None] * motion[:, None, 7:] * (pairs[:, :1] >= 0)[:, :, None]

    count = np.arange(len(pairs))
    target_tip = tips[count, finger]
    delta = target_tip - obs.obj.centers[region]
    axes = obs.obj.axes[region, :2]
    uv = np.einsum("bi,bji->bj", delta, axes).clip(-obs.obj.half[region], obs.obj.half[region])
    target = obs.obj.centers[region] + np.einsum("bj,bji->bi", uv, axes)
    px = np.linalg.norm(obs.camera.project(tips) - obs.pixels, axis=-1)
    visible = obs.visible[finger]
    target_px = np.linalg.norm(obs.camera.project(target) - obs.pixels[finger], axis=-1)
    reprojection = px[:, obs.visible].mean(1) if obs.visible.any() else np.zeros(len(pairs))
    displacement = np.linalg.norm(tips - hand.points, axis=-1).mean(1)
    observed_gap = obs.obj.distances(hand.points)[finger, region]
    free_gap = obs.obj.distances(tips[free])[finger, region]
    choice_cost = (
        np.log1p(np.where(visible, target_px, 0) / 6)
        + np.log1p(reprojection / 6)
        + np.log1p(observed_gap / 10)
        + np.log1p(displacement / 10)
    )
    return Evidence(pairs, energy, free, choice_cost, displacement, reprojection, visible, free_gap)


@dataclass(frozen=True)
class Gate:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def probability(self, features):
        return expit((features - self.mean) / self.scale @ self.coefficients[:-1]
                     + self.coefficients[-1])

    def as_dict(self):
        return {name: getattr(self, name).tolist() for name in ("mean", "scale", "coefficients")}


def train_gate(features, labels, l2):
    mean = features.mean(0)
    scale = features.std(0).clip(1e-9)
    if np.all(labels == labels[0]):
        # A small smoke fold may have no negatives. Smooth its intercept.
        probability = (labels.sum() + 0.5) / (len(labels) + 1)
        return Gate(mean, scale, np.r_[np.zeros(len(mean)), np.log(probability / (1-probability))])
    x = (features - mean) / scale

    def loss(beta):
        logits = x @ beta[:-1] + beta[-1]
        residual = expit(logits) - labels
        value = np.sum(np.logaddexp(0, logits) - labels * logits)
        value += l2 / 2 * (beta[:-1] @ beta[:-1])
        return value, np.r_[x.T @ residual + l2 * beta[:-1], residual.sum()]

    fitted = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return Gate(mean, scale, fitted.x)


def prediction(obs, fitted, index, *, activation=None, threshold=None):
    pairs, energy, motion, iterations = fitted
    chosen = select(obs, (pairs[[index]], energy[[index]], motion[[index]], iterations), 0, 1)
    # The shared scorer interprets confidence as correctness of the full event.
    chosen.diagnostics.pop("confidence")
    chosen.diagnostics.pop("margin")
    chosen.alternatives = None
    chosen.diagnostics["selected_energy"] = float(energy[index])
    if activation is not None:
        chosen.diagnostics.update(activation_probability=float(activation), activation_threshold=threshold)
    return chosen


def predict(obs, fitted, gate, weight, threshold, *, external_activation=None):
    """An optional aligned probability replaces the local gate for this observation."""
    return gated_prediction(obs, fitted, evidence(obs, fitted), gate, weight, threshold,
                            external_activation=external_activation)


def gated_prediction(obs, fitted, info, gate, weight, threshold, *, external_activation=None):
    ranked = info.rank(weight)
    activation = (float(gate.probability(info.features(ranked))) if external_activation is None
                  else float(external_activation))
    if not 0 <= activation <= 1:
        raise ValueError("Activation probability must be in [0, 1]")
    return prediction(obs, fitted, ranked[0] if activation >= threshold else info.free,
                      activation=activation, threshold=threshold)
