"""Shared conventions for single-note guitar frames and finite string segments."""

import json
from pathlib import Path

import numpy as np

HAMER = Path("outputs/hamer")
CAMERA_FRAME = "OpenCV camera, x right, y down, z away from camera, millimeters"
DISTORTION = ("k1", "k2", "p1", "p2", "k3")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_frame(sample_id, camera, *records):
    if camera["pixel_coordinates"] != "original_distorted":
        raise ValueError("Expected original distorted pixels")
    for record in records:
        if record["sample_id"] != sample_id or record["pixel_coordinates"] != camera["pixel_coordinates"]:
            raise ValueError(f"Sample or pixel convention mismatch for {sample_id}")
        if record["coordinate_system"] != CAMERA_FRAME:
            raise ValueError(f"Unexpected coordinate frame for {sample_id}")


def vector(values, size=3):
    a = np.asarray(values, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {size} finite coordinates")
    return a


def plane(board):
    surface = board["string_plane"]
    normal = vector(surface["normal_toward_camera"])
    if not np.isclose(np.linalg.norm(normal), 1):
        raise ValueError("String plane requires a unit normal")
    return vector(surface["point_mm"]), normal


def segments(board):
    """Enumerate (string, played fret) in tie-breaking order, starting at the nut."""
    grid = {}
    for wire in board["fret_wire_points_mm"]:
        key = wire["string"], wire["fret"]
        if key in grid or key[0] not in range(1, 7) or key[1] < 0:
            raise ValueError(f"Invalid or duplicate wire {key}")
        grid[key] = vector(wire["point_mm"])
    result = {}
    for s, f in sorted(grid):
        if f:
            if (s, f-1) not in grid or np.allclose(grid[s, f-1], grid[s, f]):
                raise ValueError(f"Missing or degenerate segment at {(s, f)}")
            result[s, f] = (grid[s, f-1], grid[s, f])
    if not result:
        raise ValueError("No playable string segments")
    return result


def read_contact(point, candidates):
    """Nearest finite segment in 3D. Ignore any optimizer choice or plane residual."""
    a, b = np.array(list(candidates.values())).transpose(1, 0, 2)
    delta = b - a
    t = ((point - a) * delta).sum(1) / (delta ** 2).sum(1)
    closest = a + t.clip(0, 1)[:, None] * delta
    distances = np.linalg.norm(closest - point, axis=1)
    # Endpoints shared by adjacent frets may differ by roundoff.
    i = np.flatnonzero(distances <= distances.min() + 1e-9)[0]
    s, f = list(candidates)[i]
    return {"string": s, "fret": f, "distance_mm": float(distances[i])}
