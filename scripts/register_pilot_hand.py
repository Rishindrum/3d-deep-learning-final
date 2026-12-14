"""Transfer the pilot HaMeR mesh from its demo camera to the calibrated camera."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


FINGERTIPS = {"thumb": 744, "index": 320, "middle": 443, "ring": 555, "little": 672}
DISTORTION_ORDER = ("k1", "k2", "p1", "p2", "k3")


def load_mano_obj(path):
    vertices = []
    faces = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == "v":
            vertices.append([float(value) for value in fields[1:4]])
        elif fields and fields[0] == "f":
            faces.append([int(value.split("/")[0]) - 1 for value in fields[1:]])

    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int32)
    if vertices.shape != (778, 3) or faces.shape != (1552, 3):
        raise ValueError("Expected the standard HaMeR MANO mesh topology")
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Invalid vertex coordinates or face indices in the HaMeR OBJ")
    return vertices, faces


def register(args):
    calibration = json.loads(args.calibration.read_text())
    fretboard = json.loads(args.fretboard.read_text())
    if (args.image.name != fretboard["sample_id"]
            or calibration["pixel_coordinates"] != fretboard["pixel_coordinates"]):
        raise ValueError("Pilot image, camera calibration, and fretboard must use the same sample convention")
    image = cv2.imread(str(args.image))
    height = calibration["image_height_px"]
    width = calibration["image_width_px"]
    if image is None or image.shape[:2] != (height, width):
        raise ValueError("Pilot image is missing or its dimensions differ from calibration")

    vertices, faces = load_mano_obj(args.mesh)
    # The demo OBJ is y-up and looks down negative z. Undo the export rotation.
    demo_camera = vertices * [1, -1, -1]
    if np.any(demo_camera[:, 2] <= 0) or args.hand_scale <= 0 or args.demo_focal_px <= 0:
        raise ValueError("Expected positive demo depth, hand scale, and focal length")
    targets = (demo_camera[:, :2] / demo_camera[:, 2, None] * args.demo_focal_px
               + [width / 2, height / 2])
    centered_mm = (demo_camera - demo_camera.mean(axis=0)) * (1000 * args.hand_scale)
    camera = np.asarray(calibration["camera_matrix"], dtype=float)
    distortion = np.array([calibration["distortion_coefficients"][key] for key in DISTORTION_ORDER])
    found, rotation, translation = cv2.solvePnP(centered_mm, targets, camera, distortion)
    if not found:
        raise ValueError("Could not fit the HaMeR mesh in the calibrated camera")
    rotation, translation = cv2.solvePnPRefineLM(
        centered_mm, targets, camera, distortion, rotation, translation
    )
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    camera_vertices = centered_mm @ rotation_matrix.T + translation.reshape(3)
    if not np.isfinite(camera_vertices).all() or np.any(camera_vertices[:, 2] <= 0):
        raise ValueError("Fit did not produce a finite mesh in front of the camera")
    pixels, _ = cv2.projectPoints(centered_mm, rotation, translation, camera, distortion)
    pixels = pixels.reshape(-1, 2)
    errors = np.linalg.norm(pixels - targets, axis=1)
    plane = fretboard["string_plane"]
    signed_distance = ((camera_vertices - plane["point_mm"])
                       @ np.asarray(plane["normal_toward_camera"]))

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "sample_id": args.image.name,
        "source_mesh": args.mesh.name,
        "coordinate_system": fretboard["coordinate_system"],
        "pixel_coordinates": fretboard["pixel_coordinates"],
        "mesh_indexing": "zero-based MANO vertex order",
        "hand_scale": args.hand_scale,
        "hamer_demo_focal_px": args.demo_focal_px,
        "fit_description": "Rigid pose fit to HaMeR demo projection, with no contact labels or board constraints",
        "fit_rms_px_against_hamer_projection": float(np.sqrt(np.mean(errors**2))),
        "vertices_mm": camera_vertices.tolist(),
        "faces": faces.tolist(),
        "fingertips": {
            name: {
                "vertex_index": index,
                "point_mm": camera_vertices[index].tolist(),
                "projected_pixel": pixels[index].tolist(),
                "hamer_target_pixel": targets[index].tolist(),
                "signed_distance_to_flat_string_plane_mm": float(signed_distance[index]),
            }
            for name, index in FINGERTIPS.items()
        },
    }
    (args.output / "baseline_hand.json").write_text(json.dumps(report, indent=2) + "\n")
    # A frame may be exported directly into the method folder or to a custom directory.
    method_folder = DEFAULT_SAMPLE.parent.resolve()
    camera_folder = args.output.parent if args.output.parent.resolve() == method_folder else args.output
    camera_copy = camera_folder / "camera.json"
    for source, destination in ((args.calibration, camera_copy),
                                (args.fretboard, args.output / "fretboard.json")):
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)

    if getattr(args, "no_overlay", False):
        return

    silhouette = np.zeros((height, width), dtype=np.uint8)
    screen = np.rint(pixels).astype(np.int32)
    for face in faces:
        cv2.fillConvexPoly(silhouette, screen[face], 255)
    color = image.copy()
    color[silhouette != 0] = (255, 174, 30)
    overlay = cv2.addWeighted(image, 0.65, color, 0.35, 0)
    grid = np.asarray([point["point_mm"] for point in fretboard["fret_wire_points_mm"]])
    board_pixels, _ = cv2.projectPoints(grid, np.zeros(3), np.zeros(3), camera, distortion)
    board_pixels = np.rint(board_pixels).astype(np.int32).reshape(-1, 6, 2)
    for wire in board_pixels:
        cv2.polylines(overlay, [wire], False, (25, 165, 245), 2, cv2.LINE_AA)
    for string in np.ascontiguousarray(board_pixels.transpose(1, 0, 2)):
        cv2.polylines(overlay, [string], False, (245, 210, 40), 2, cv2.LINE_AA)
    for index in FINGERTIPS.values():
        cv2.circle(overlay, screen[index], 5, (255, 80, 20), -1, cv2.LINE_AA)
    if not cv2.imwrite(str(args.output / "pilot_overlay.png"), overlay):
        raise OSError("Could not save pilot overlay")

    print(f"Reprojection against HaMeR's original projection: {report['fit_rms_px_against_hamer_projection']:.2f} px RMS")
    print(f"Pilot hand and fretboard saved under {args.output}")


DEFAULT_SAMPLE = Path("outputs/hamer/01_Pilot_index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("data/guitar/frames/01_Pilot_index.png"))
    parser.add_argument("--mesh", type=Path, default=DEFAULT_SAMPLE / "raw/01_Pilot_index_0.obj")
    parser.add_argument("--calibration", type=Path, default=Path("outputs/calibration-reviewed/camera.json"))
    parser.add_argument("--fretboard", type=Path, default=DEFAULT_SAMPLE / "fretboard.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--demo-focal-px", type=float, default=37500.0)
    parser.add_argument("--hand-scale", type=float, default=1.0)
    register(parser.parse_args())
