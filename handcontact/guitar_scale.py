"""Projection-preserving refinement for isolated fretted notes."""

from dataclasses import dataclass

import numpy as np

from .ray_refinement import FREE, closest_along_rays


@dataclass(frozen=True)
class ScaleFit:
    vertices: np.ndarray
    pair: tuple[int, int]
    scale: float


def refine_note(obs, pitch=None):
    """Select a contact in the image and fit uniform scale about the camera center."""
    distance = obs.obj.image_distances(obs.camera, obs.pixels)
    distance[~obs.visible] = np.inf
    if pitch is not None:
        # Pitch narrows the geometry and leaves other frets available if
        # the microphone estimate is wrong or the view is ambiguous.
        string, fret = np.asarray(obs.obj.labels).T
        note = np.array([64, 59, 55, 50, 45, 40])[string - 1] + fret
        distance += np.minimum(np.abs(note - pitch), 3) * 4
    pair = tuple(map(int, np.unravel_index(distance.argmin(), distance.shape)))
    if not np.isfinite(distance[pair]):
        pair = FREE
        return ScaleFit(obs.hand.vertices, pair, 1.0)
    finger, region = pair
    tip = obs.hand.points[finger : finger + 1]
    obj = obs.obj
    shift, _ = closest_along_rays(
        tip,
        obj.centers[region : region + 1],
        obj.axes[region : region + 1],
        obj.half[region : region + 1],
    )
    scale = max(0.5, 1.0 + float(shift[0, 0]) / np.linalg.norm(tip))
    return ScaleFit(obs.hand.vertices * scale, pair, scale)
