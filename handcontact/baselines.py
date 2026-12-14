"""Simple readouts and a compatibility wrapper for the team's guitar optimizer."""

import sys

import numpy as np

from .adapters import ROOT
from .geometry import ContactEvent, Prediction

# Legacy scripts import siblings as top-level modules.
sys.path.insert(0, str(ROOT / "scripts"))
import refine_contact as legacy


def nearest(obs, method, finger=None, cutoff=np.inf):
    hand = obs.hand
    if method == "B1":
        distance = obs.obj.image_distances(obs.camera, obs.pixels)
        distance[~obs.visible] = np.inf
    else:
        distance = obs.obj.distances(hand.points)
    if finger is not None:
        distance[np.arange(len(distance)) != finger] = np.inf
    i, j = map(int, np.unravel_index(distance.argmin(), distance.shape))
    gap = float(distance[i, j])
    vertices = hand.vertices.copy()
    if not np.isfinite(gap) or (method == "B2" and gap > cutoff):
        event = ContactEvent(-1, -1, None)
    else:
        point = obs.obj.closest(hand.points)[i, j]
        event = ContactEvent(i, j, point)
        if method == "B3":
            vertices[hand.tips[i]] = point
    return Prediction(vertices, event, {"gap": gap if np.isfinite(gap) else None})


def legacy_records(obs):
    hand, obj = obs.hand, obs.obj
    uv = np.where(obs.visible[:, None], obs.pixels, obs.camera.project(hand.points))
    tips = {
        name: dict(
            point_mm=hand.points[i].tolist(),
            vertex_index=int(hand.tips[i]),
            hamer_target_pixel=uv[i].tolist(),
        )
        for i, name in enumerate(hand.names)
    }
    record = dict(
        vertices_mm=hand.vertices.tolist(),
        faces=hand.faces.tolist(),
        fingertips=tips,
        mesh_indexing="zero-based MANO vertex order",
        sample_id="synthetic.png",
        coordinate_system="camera",
        pixel_coordinates="original_distorted",
    )
    wires = {}
    for (s, f), c, axis, half in zip(obj.labels, obj.centers, obj.axes, obj.half):
        wires[s, f - 1] = c - axis[0] * half[0]
        wires[s, f] = c + axis[0] * half[0]
    board = dict(
        string_plane=dict(
            point_mm=obj.centers[0].tolist(), normal_toward_camera=obj.axes[0, 2].tolist()
        ),
        fret_wire_points_mm=[
            dict(string=s, fret=f, point_mm=p.tolist()) for (s, f), p in wires.items()
        ],
    )
    return record, board


def original(obs, image=None, finger=None):
    hand = obs.hand
    record, board = legacy_records(obs)
    candidates = legacy.segments(board)
    surface = legacy.plane(board)
    tips = {
        name: t
        for i, (name, t) in enumerate(record["fingertips"].items())
        if name != "thumb" and (finger is None or i == finger)
    }
    if not tips:
        raise ValueError("B4 excludes thumb contacts")
    camera = dict(
        camera_matrix=obs.camera.matrix,
        distortion_coefficients=dict(zip(legacy.DISTORTION, obs.camera.distortion)),
    )
    proposal = legacy.solve(tips, candidates, camera, surface)
    chosen = proposal["selected_contact"]
    i = hand.names.index(chosen["finger"])
    segment = candidates[chosen["string"], chosen["fret"]]
    vertices, stats = legacy.refine_mesh(record, camera, surface, {chosen["finger"]: segment}, image)
    # Apply the common readout to the final pose, independent of the internal choice.
    point = vertices[hand.tips[i]][None]
    j = int(obs.obj.distances(point).argmin())
    event = ContactEvent(i, j, obs.obj.closest(point)[0, j])
    return Prediction(vertices, event, {"iterations": stats["iterations"], "proposal": chosen})
