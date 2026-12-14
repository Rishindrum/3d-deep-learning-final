"""Object regions use an orthonormal (u, v, outward normal) frame."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Camera:
    matrix: np.ndarray
    distortion: np.ndarray

    @classmethod
    def from_record(cls, record):
        coeff = record["distortion_coefficients"]
        return cls(
            np.asarray(record["camera_matrix"], float),
            np.array([coeff[k] for k in ("k1", "k2", "p1", "p2", "k3")]),
        )

    def project(self, points):
        points = np.asarray(points, dtype=float)
        if np.any(points[..., 2] <= 0):
            raise ValueError("Point behind camera")
        xy, _ = cv2.projectPoints(
            np.ascontiguousarray(points.reshape(-1, 3)),
            np.zeros(3),
            np.zeros(3),
            self.matrix,
            self.distortion,
        )
        return xy.reshape(*points.shape[:-1], 2)


@dataclass
class InteractionObject:
    centers: np.ndarray  # region x 3
    axes: np.ndarray  # region x 3 x 3, axes in rows
    half: np.ndarray  # region x 2, second extent zero for lines
    labels: list
    thickness: float | None = None  # None when the solid is unknown
    clearance: float = 0.0

    def closest(self, points):
        """All pairs of points and bounded contact regions."""
        delta = np.asarray(points)[:, None] - self.centers
        uv = np.einsum("pri,rji->prj", delta, self.axes[:, :2])
        uv = np.clip(uv, -self.half, self.half)
        return self.centers + np.einsum("prj,rji->pri", uv, self.axes[:, :2])

    def distances(self, points):
        return np.linalg.norm(self.closest(points) - np.asarray(points)[:, None], axis=-1)

    def image_distances(self, camera, pixels):
        """Distance to projected quadrilaterals, including their interiors."""
        offsets = self.half[:, None] * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        corners = self.centers[:, None] + offsets @ self.axes[:, :2]
        start = camera.project(corners)
        edges = np.roll(start, -1, axis=1) - start
        delta = pixels[:, None, None] - start
        length2 = np.maximum((edges**2).sum(-1), 1e-12)
        t = np.clip((delta * edges).sum(-1) / length2, 0.0, 1.0)
        distance = np.linalg.norm(delta - t[..., None] * edges, axis=-1).min(-1)
        cross = edges[..., 0] * delta[..., 1] - edges[..., 1] * delta[..., 0]
        inside = ((cross >= 0).all(-1) | (cross <= 0).all(-1)) & (self.half[:, 1] > 0)
        return np.where(inside, 0.0, distance)

    def boxes(self):
        """Oriented solids under the contact regions, or one board below the strings."""
        if self.thickness is None:
            return None
        axes, centers, half = self.axes, self.centers, self.half
        if np.all(half[:, 1] == 0):
            axes = axes[:1]
            ends = (
                centers[:, None]
                + np.array([-1.0, 1.0])[None, :, None] * self.axes[:, None, 0] * half[:, None, :1]
            )
            bounds = ends.reshape(-1, 3) @ axes[0].T
            centers = ((bounds.min(0) + bounds.max(0)) / 2 @ axes[0])[None]
            half = np.ptp(bounds, axis=0)[None, :2] / 2 + 3
        center = centers - (self.clearance + self.thickness / 2) * axes[:, 2]
        return center, axes, np.column_stack([half, np.full(len(half), self.thickness / 2)])

    def signed_distance(self, points):
        boxes = self.boxes()
        if boxes is None:
            return None
        center, axes, extent = boxes
        delta = np.asarray(points)[:, None] - center
        q = np.abs(np.einsum("pri,rji->prj", delta, axes)) - extent
        distances = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
        return distances.min(-1)


@dataclass
class HandState:
    vertices: np.ndarray
    faces: np.ndarray
    tips: np.ndarray
    names: tuple
    weights: np.ndarray  # per-digit smooth displacement weights
    joints: np.ndarray | None = None

    @property
    def points(self):
        return self.vertices[self.tips]


@dataclass
class Observation:
    hand: HandState
    camera: Camera
    obj: InteractionObject
    pixels: np.ndarray
    visible: np.ndarray


@dataclass(frozen=True)
class ContactEvent:
    finger: int
    region: int
    position: np.ndarray | None

    @property
    def active(self):
        return self.finger >= 0

    @property
    def key(self):
        return (self.finger, self.region)


@dataclass
class Prediction:
    vertices: np.ndarray
    event: ContactEvent
    diagnostics: dict
    alternatives: list | None = None


def frame(u, n):
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    n = np.broadcast_to(n, u.shape)
    return np.stack([u, np.cross(n, u), n], axis=-2)


def layout(family, origin, rotation):
    """Canonical local xy target plane with outward +z."""
    if family == "guitar":
        wires = 640 * (1 - 2.0 ** (-np.arange(13) / 12))
        cells = [(s, f) for s in range(1, 7) for f in range(1, 13)]
        xyz = [[(wires[f] + wires[f - 1]) / 2 - 160, (s - 3.5) * 7.5, 0] for s, f in cells]
        half = [[(wires[f] - wires[f - 1]) / 2, 0] for _, f in cells]
    elif family == "keyboard":
        cells = list(range(12))
        xyz = [[(k - 5.5) * 19, 0, 0] for k in cells]
        half = [[9.0, 26.0]] * len(cells)
    elif family == "buttons":
        cells = [(r, c) for r in range(4) for c in range(5)]
        xyz = [[(c - 2) * 19, (r - 1.5) * 19, 0] for r, c in cells]
        half = [[6.0, 6.0]] * len(cells)
    else:
        raise ValueError(f"Unknown object family {family}")
    return InteractionObject(
        np.asarray(xyz) @ rotation.T + origin,
        np.tile(rotation.T, (len(cells), 1, 1)),
        np.array(half),
        cells,
        16.0,
        2.0 if family == "guitar" else 0.0,
    )
