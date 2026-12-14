"""Register the fretting-hand mesh from batched HaMeR video frame exports."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from handcontact.adapters import read
from handcontact.io import save
from scripts.contact_geometry import segments
from scripts.register_pilot_hand import FINGERTIPS, load_mano_obj, register
from handcontact.geometry import Camera


def select_mesh(meshes, board, camera, image_size):
    """Use fingertip image proximity to distinguish the fretting hand from the picking hand."""
    if not meshes:
        return None
    width, height = image_size
    focal = (5000 / 256) * max(width, height)
    lines = camera.project(np.array(list(segments(board).values())))
    starts = lines[:, 0]
    span = lines[:, 1] - starts
    denominator = np.sum(span**2, axis=1).clip(1e-6)
    scores = []
    for mesh in meshes:
        vertices, _ = load_mano_obj(mesh)
        tips = vertices[list(FINGERTIPS.values())[1:]] * [1, -1, -1]
        if np.any(tips[:, 2] <= 0):
            continue
        pixels = tips[:, :2] / tips[:, 2:] * focal + np.array([width, height]) / 2
        offset = pixels[:, None] - starts
        t = (np.sum(offset * span, axis=-1) / denominator).clip(0, 1)
        nearest = np.linalg.norm(offset - t[..., None] * span, axis=-1).min(axis=1)
        # Two close fingertips are stronger evidence than one stray prediction.
        distance = float(np.sort(nearest)[:2].mean())
        scores.append((distance, mesh))
    if not scores:
        return None
    scores.sort()
    distance, mesh = scores[0]
    if (
        distance > max(width, height) * 0.07
        or len(scores) > 1
        and scores[1][0] - distance < 6
    ):
        return None
    return mesh


def run(work, meshes, calibration, poses):
    timeline = read(work / "timeline.json")
    camera_data = read(calibration)
    camera = Camera.from_record(camera_data)
    size = (camera_data["image_width_px"], camera_data["image_height_px"])
    results = []
    for frame in range(timeline["frames"]):
        name = f"{frame:08d}"
        image = work / "frames" / f"{name}.png"
        directory = poses / name
        board_path = directory / "fretboard.json"
        status = "missing_fretboard"
        mesh = None
        if board_path.is_file():
            board = read(board_path)
            mesh = select_mesh(list(meshes.glob(f"{name}_*.obj")), board, camera, size)
            status = "ambiguous_or_missing_fretting_hand"
            if mesh is not None:
                try:
                    register(
                        SimpleNamespace(
                            image=image,
                            mesh=mesh,
                            calibration=calibration,
                            fretboard=board_path,
                            output=directory,
                            demo_focal_px=(5000 / 256) * max(size),
                            hand_scale=1.0,
                            no_overlay=True,
                        )
                    )
                    status = "registered"
                except ValueError:
                    status = "camera_registration_failed"
        if status != "registered" and (directory / "baseline_hand.json").exists():
            raise ValueError(
                f"Stale hand export for {image.name}. Use a fresh poses directory."
            )
        results.append(
            dict(frame=frame, status=status, mesh=mesh.name if mesh else None)
        )
    poses.mkdir(parents=True, exist_ok=True)
    save(poses / "registration.json", results)
    print(
        f"Calibrated {sum(r['status'] == 'registered' for r in results)} of {len(results)} frames"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("poses", type=Path)
    args = parser.parse_args()
    run(args.work, args.meshes, args.calibration, args.poses)
