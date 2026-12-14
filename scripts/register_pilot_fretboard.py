"""Align a flat fret grid to visible string and fret-wire intersections."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


def board_points(longitudinal, fractions, spans, scale_length):
    widths = spans[0] + (spans[1] - spans[0]) * longitudinal / (scale_length / 2)
    return np.column_stack((longitudinal, fractions * widths, np.zeros_like(widths)))


def project(points, pose, camera, distortion):
    projected, _ = cv2.projectPoints(points, pose[:3], pose[3:6], camera, distortion)
    return projected.reshape(-1, 2)


def register(calibration_path, output_dir, measured_spans, landmarks_path,
             frame_dir=Path("data/guitar/frames")):
    landmarks = json.loads(landmarks_path.read_text())
    guitar = json.loads(Path("measurements.json").read_text())["guitar"]
    calibration = json.loads(calibration_path.read_text())
    camera = np.array(calibration["camera_matrix"], dtype=float)
    distortion = np.array([calibration["distortion_coefficients"][key]
                           for key in ("k1", "k2", "p1", "p2", "k3")])
    image = cv2.imread(str(frame_dir / landmarks["sample_id"]))
    size = (calibration["image_height_px"], calibration["image_width_px"])
    if image is None or image.shape[:2] != size:
        raise ValueError("Guitar image is missing or its size differs from calibration")
    if calibration["pixel_coordinates"] != landmarks["pixel_coordinates"]:
        raise ValueError("Landmarks and calibration use different pixel conventions")

    scale_length = guitar["scale_length_mm"]
    rows = np.array(landmarks["intersections"], dtype=float)
    distances = scale_length * (1 - 2.0 ** (-np.arange(13) / 12))
    longitudinal = np.repeat(distances[rows[:, 0].astype(int)], 2)
    fractions = np.tile((-0.5, 0.5), len(rows))
    observed = rows[:, 1:].reshape(-1, 2)
    spans = np.array(measured_spans if measured_spans is not None else (35.0, 45.0))
    initial_points = board_points(longitudinal, fractions, spans, scale_length)
    found, rotation, translation = cv2.solvePnP(initial_points, observed, camera, distortion)
    if not found:
        raise ValueError("Could not initialize the board pose")
    initial_pose = np.concatenate((rotation.ravel(), translation.ravel()))

    def residual(parameters):
        fit_spans = parameters[6:] if measured_spans is None else spans
        points = board_points(longitudinal, fractions, fit_spans, scale_length)
        return (project(points, parameters[:6], camera, distortion) - observed).ravel()

    initial = np.concatenate((initial_pose, spans)) if measured_spans is None else initial_pose
    fit = least_squares(residual, initial, x_scale="jac")
    pose = fit.x[:6]
    if measured_spans is None:
        spans = fit.x[6:]
    if not fit.success or not np.isfinite(fit.x).all() or np.any(spans <= 0):
        raise ValueError("Fretboard fit failed or produced invalid string spans")
    rms = float(np.sqrt(np.mean(np.sum(fit.fun.reshape(-1, 2)**2, axis=1))))

    rotation_matrix, _ = cv2.Rodrigues(pose[:3])
    origin = pose[3:6]
    normal = rotation_matrix[:, 2]
    if normal @ origin > 0:
        normal = -normal
    fractions = np.linspace(0.5, -0.5, 6)
    grid = board_points(np.repeat(distances, 6), np.tile(fractions, len(distances)), spans,
                        scale_length)
    grid_camera = (grid @ rotation_matrix.T + origin).reshape(13, 6, 3)
    if np.any(grid_camera[:, :, 2] <= 0):
        raise ValueError("Fretboard fit placed points behind the camera")
    projected = np.rint(project(grid, pose, camera, distortion)).astype(np.int32).reshape(13, 6, 2)
    for fret_line in projected:
        cv2.polylines(image, [fret_line], False, (15, 165, 245), 2, cv2.LINE_AA)
    for string_line in np.ascontiguousarray(projected.transpose(1, 0, 2)):
        cv2.polylines(image, [string_line], False, (245, 220, 30), 2, cv2.LINE_AA)
    for x, y in observed:
        cv2.circle(image, (round(x), round(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)

    output_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_dir / "fretboard_overlay.png"), image):
        raise OSError("Could not save fretboard overlay")
    report = {
        "sample_id": landmarks["sample_id"],
        "pixel_coordinates": landmarks["pixel_coordinates"],
        "coordinate_system": "OpenCV camera, x right, y down, z away from camera, millimeters",
        "status": "Provisional flat string plane; fret height, string action, and radius not modeled",
        "span_source": "measured" if measured_spans is not None else "estimated from image pixels",
        "outer_string_spans_mm": {"nut": float(spans[0]), "fret_12": float(spans[1])},
        "landmark_count": len(observed),
        "landmark_rms_px": rms,
        "string_plane": {"point_mm": origin.tolist(), "normal_toward_camera": normal.tolist()},
        "fret_wire_points_mm": [
            {"fret": fret, "string": string, "point_mm": point.tolist()}
            for fret, wire in enumerate(grid_camera)
            for string, point in enumerate(wire, start=1)
        ],
    }
    (output_dir / "fretboard.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(observed)} intersections, RMS {rms:.2f} px")
    print(f"Outer strings: {spans[0]:.1f} mm at the nut, {spans[1]:.1f} mm at fret 12")
    print(f"Fretboard overlay and JSON: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path,
                        default=Path("outputs/calibration-reviewed/camera.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/hamer/01_Pilot_index"))
    parser.add_argument("--landmarks", type=Path, default=Path("docs/pilot_fretboard_landmarks.json"))
    parser.add_argument("--spans-mm", type=float, nargs=2, metavar=("NUT", "FRET12"))
    parser.add_argument("--frame-dir", type=Path, default=Path("data/guitar/frames"))
    arguments = parser.parse_args()
    register(arguments.calibration, arguments.output, arguments.spans_mm, arguments.landmarks, arguments.frame_dir)
