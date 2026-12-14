"""Paired perturbations of clean synthetic configurations, in camera millimeters."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .adapters import HAMER, calibration, template
from .geometry import Camera, Observation, layout


@lru_cache
def supports():
    """Outward directions for which the chosen pad is the only supporting vertex."""
    pool = [[] for _ in range(5)]
    for path in sorted(HAMER.glob("*/baseline_hand.json")):
        hand = template(path.parent.name, True)
        hull = ConvexHull(hand.vertices)
        for finger, idx in enumerate(hand.tips):
            normals = hull.equations[(hull.simplices == idx).any(1), :3]
            if len(normals):
                direction = normals.mean(0)
                direction /= np.linalg.norm(direction)
                depth = (hand.vertices - hand.vertices[idx]) @ direction
                if np.delete(depth, idx).max() < -1e-6:
                    pool[finger].append((path.parent.name, direction))
    if not all(pool):
        raise ValueError("Missing supporting digit in mesh templates")
    return pool


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def clean_scene(family, finger, hover, rng, config):
    pool = supports()[finger]
    name, outward = pool[rng.integers(len(pool))]
    hand = template(name, True)
    view = rng.uniform(*config["view_deg"])
    rot = Rotation.from_euler("ZYX", [rng.uniform(-180, 180), view, 180], degrees=True).as_matrix()
    origin = np.array([rng.uniform(-40, 40), rng.uniform(-30, 30), rng.uniform(440, 650)])
    obj = layout(family, origin, rot)
    region = int(rng.integers(len(obj.centers)))
    local = rng.uniform(-0.99, 0.99, 2) * obj.half[region]
    position = obj.centers[region] + local @ rot.T[:2]
    if hover:
        position += rng.choice([3.0, 8.0, 15.0, 30.0]) * rot[:, 2]
    align, _ = Rotation.align_vectors(-rot[:, 2], outward)
    spin = Rotation.from_rotvec(rot[:, 2] * rng.uniform(-np.pi, np.pi))
    R = (spin * align).as_matrix()
    offset = position - R @ hand.points[finger]
    vertices = hand.vertices @ R.T + offset
    # All source vertices are in the outward half-space. Convexity extends
    # this guarantee to every triangle, including the gaps between keys.
    if np.min((vertices - origin) @ rot[:, 2]) < -1e-7:
        raise ValueError("Clean hand intersects the object")
    if not hover and obj.distances(vertices[hand.tips])[finger, region] > 1e-6:
        raise ValueError("Incorrect target placement")
    return name, hand, R, offset, origin, rot, vertices, region, view


def generate(config):
    camera = Camera.from_record(calibration())
    count = config["per_family"]
    if count % 40:
        raise ValueError("per_family must be divisible by 40 to stratify paired examples")
    for family_index, family in enumerate(config["families"]):
        for i in range(count // 2):
            rng = np.random.default_rng([config["seed"], family_index, i])
            finger = (i // 5) % 5
            hover = (i // 5) % 4 == 3
            name, hand, R, t, origin, rot, vertices, region, view = clean_scene(
                family, finger, hover, rng, config
            )
            group = f"{family}-{i:04d}"
            for replica in range(2):
                sample = f"{group}-{replica}"
                noise = {
                    k: float(rng.choice(config[k]))
                    for k in (
                        "tip_mm",
                        "depth_mm",
                        "scale",
                        "pixel_px",
                        "translation_mm",
                        "angle_deg",
                    )
                }
                scale = 1 + noise["scale"]
                shift = np.array([0.0, 0.0, noise["depth_mm"]])
                tip_noise = np.stack([unit(rng) for _ in hand.tips]) * noise["tip_mm"]
                error = Rotation.from_rotvec(unit(rng) * np.deg2rad(noise["angle_deg"]))
                pixels = (
                    camera.project(vertices[hand.tips])
                    + rng.normal(size=(5, 2)) * noise["pixel_px"]
                )
                visible = np.ones(5, bool)
                if rng.random() < 0.35:
                    visible[rng.choice(5, 2, replace=False)] = False
                    pixels[~visible] = 0
                inputs = dict(
                    id=sample,
                    family=family,
                    template=name,
                    matrix=R * scale,
                    offset=t * scale + shift,
                    offsets=tip_noise,
                    center=origin + unit(rng) * noise["translation_mm"],
                    axes=error.as_matrix() @ rot,
                    pixels=pixels,
                    visible=visible,
                )
                truth = dict(
                    id=sample,
                    group=group,
                    split="dev" if i % 5 == 0 else "test",
                    finger=-1 if hover else finger,
                    region=-1 if hover else region,
                    matrix=R,
                    offset=t,
                    center=origin,
                    axes=rot,
                    view=view,
                    noise=noise,
                    occluded=not bool(visible[finger]),
                )
                yield inputs, truth


def observe(row):
    hand = template(row["template"], True)
    v = hand.vertices @ np.array(row["matrix"]).T + row["offset"]
    v += hand.weights.T @ row["offsets"]
    obj = layout(row["family"], np.array(row["center"]), np.array(row["axes"]))
    return Observation(
        replace(hand, vertices=v),
        Camera.from_record(calibration()),
        obj,
        np.array(row["pixels"]),
        np.array(row["visible"]),
    )


def ground_truth(row, truth):
    if row["id"] != truth["id"]:
        raise ValueError("Mismatched observation and reference")
    hand = template(row["template"], True)
    clean = hand.vertices @ np.array(truth["matrix"]).T + truth["offset"]
    obj = layout(row["family"], np.array(truth["center"]), np.array(truth["axes"]))
    return clean, obj
