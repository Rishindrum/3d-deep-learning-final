"""Import the original exchange format without depending on evaluation labels."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull

from .geometry import Camera, HandState, InteractionObject, Observation, frame

ROOT = Path(__file__).resolve().parents[1]
HAMER = ROOT / "outputs/hamer"
REAL = ("01_Pilot_index", "11_String_1_fret_1", "12_String_1_fret_3", "13_String_1_fret_2")


def read(path):
    return json.loads(path.read_text())


@lru_cache
def calibration():
    return read(HAMER / "camera.json")


@lru_cache
def template(name, support=False):
    data = read(HAMER / name / "baseline_hand.json")
    vertices = np.array(data["vertices_mm"])
    faces = np.array(data["faces"])
    tips = np.array([t["vertex_index"] for t in data["fingertips"].values()])
    if support:
        # A nominal MANO tip may be inside the convex hull of its distal pad.
        # Use one fixed nearby hull vertex per digit for all synthetic trials.
        hull = ConvexHull(vertices).vertices
        d = np.linalg.norm(vertices[tips, None] - vertices[hull], axis=-1)
        tips = np.where(d.min(1) <= 6, hull[d.argmin(1)], tips)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    lengths = np.linalg.norm(vertices[i] - vertices[j], axis=1)
    graph = csr_matrix((lengths, (i, j)), shape=(len(vertices), len(vertices)))
    distances = dijkstra(graph, directed=False, indices=tips)
    radius = np.minimum(65.0, np.min(distances[:, tips] + 1000 * np.eye(len(tips)), axis=1) * 0.75)
    s = (1 - distances / radius[:, None]).clip(0, 1)
    weights = s**2 * (3 - 2 * s)
    return HandState(vertices, faces, tips, tuple(data["fingertips"]), weights)


def guitar(name):
    from scripts.contact_geometry import segments, plane, check_frame

    board = read(HAMER / name / "fretboard.json")
    record = read(HAMER / name / "baseline_hand.json")
    check_frame(name + ".png", calibration(), board, record)
    grid = segments(board)
    a, b = np.array(list(grid.values())).transpose(1, 0, 2)
    obj = InteractionObject(
        (a + b) / 2,
        frame(b - a, plane(board)[1]),
        np.column_stack([np.linalg.norm(b - a, axis=1) / 2, np.zeros(len(a))]),
        list(grid),
    )
    pixels = np.array([t["hamer_target_pixel"] for t in record["fingertips"].values()])
    return Observation(
        template(name), Camera.from_record(calibration()), obj, pixels, np.ones(5, bool)
    )
