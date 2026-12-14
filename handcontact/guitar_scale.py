"""Projection-preserving refinement for isolated fretted notes."""

from dataclasses import dataclass

import numpy as np

from .baselines import nearest
from .ray_refinement import FREE, closest_along_rays


@dataclass(frozen=True)
class ScaleFit:
    vertices: np.ndarray
    pair: tuple[int, int]
    scale: float


def refine_note(obs):
    """Select a contact in the image and fit uniform scale about the camera center."""
    pair = nearest(obs, "B1").event.key
    if pair == FREE:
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
