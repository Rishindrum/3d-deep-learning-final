"""Fit and check camera intrinsics from the project's checkerboard frames."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def load_frames(dataset):
    with (dataset / "timestamps.csv").open(newline="", encoding="utf-8-sig") as manifest:
        filenames = [row["file"] for row in csv.DictReader(manifest)]
    paths = sorted((dataset / "frames").glob("*.png"))
    if len(filenames) != len(paths) or set(filenames) != {path.name for path in paths}:
        raise ValueError(f"Frame files and timestamp manifest differ in {dataset}")

    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        yield path.name, image


def detect_corners(gray, pattern):
    found, corners = cv2.findChessboardCornersSB(gray, pattern)
    if found:
        return corners, "sb_full"

    height, width = gray.shape
    smaller = cv2.resize(gray, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(smaller, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        scale = np.array([width / smaller.shape[1], height / smaller.shape[0]], dtype=np.float32)
        # Map pixel centers back to the original image before fitting.
        return (corners + 0.5) * scale - 0.5, "sb_half"

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria), "classic_subpixel"
    return None, None


def reprojection_rms(grid, corners, rotation, translation, matrix, distortion):
    predicted, _ = cv2.projectPoints(grid, rotation, translation, matrix, distortion)
    residuals = predicted.reshape(-1, 2) - corners.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))


def calibrate(data_dir, output_dir, excluded_frames):
    checkerboard = data_dir / "checkerboard"
    board = json.loads((checkerboard / "board.json").read_text(encoding="utf-8"))
    columns = board["inner_corners_columns"]
    rows = board["inner_corners_rows"]
    pattern = (columns, rows)
    grid = np.zeros((columns * rows, 3), dtype=np.float32)
    x, y = np.meshgrid(np.arange(columns), np.arange(rows))
    grid[:, :2] = np.column_stack((x.ravel(), y.ravel())) * board["nominal_square_size_mm"]

    output_dir.mkdir(parents=True, exist_ok=True)
    overlays = output_dir / "corners"
    overlays.mkdir(exist_ok=True)
    detections = {}
    methods = {}
    missed = []
    sizes = set()
    for name, image in load_frames(checkerboard):
        sizes.add(image.shape[1::-1])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, method = detect_corners(gray, pattern)
        if corners is not None:
            detections[name] = corners
            methods[name] = method
            cv2.drawChessboardCorners(image, pattern, corners, True)
            if not cv2.imwrite(str(overlays / name), image):
                raise OSError(f"Could not save overlay for {name}")
        else:
            missed.append(name)

    guitar_sizes = {image.shape[1::-1] for _, image in load_frames(data_dir / "guitar")}
    if len(sizes) != 1 or guitar_sizes != sizes:
        raise ValueError(f"Expected one shared frame size, got board={sizes}, guitar={guitar_sizes}")
    size = sizes.pop()
    unknown = excluded_frames - (detections.keys() | set(missed))
    if unknown:
        raise ValueError(f"Unrecognized exclusion names: {sorted(unknown)}")
    names = [name for name in detections if name not in excluded_frames]
    if len(names) < 6:
        raise ValueError(f"Only {len(names)} usable views. Check the board and excluded frames.")

    image_points = [detections[name] for name in names]
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        [grid] * len(names), image_points, size, None, None
    )
    per_frame = {
        name: reprojection_rms(grid, corners, rotation, translation, matrix, distortion)
        for name, corners, rotation, translation in zip(names, image_points, rotations, translations)
    }
    if not all(np.isfinite(value).all() for value in (rms, matrix, distortion, list(per_frame.values()))):
        raise ValueError("Calibration produced non-finite values")

    report = {
        "opencv_version": cv2.__version__,
        "image_width_px": size[0],
        "image_height_px": size[1],
        "pixel_coordinates": "original_distorted",
        "camera_matrix": matrix.tolist(),
        "distortion_coefficients": dict(
            zip(("k1", "k2", "p1", "p2", "k3"), distortion.ravel().tolist())
        ),
        "checkerboard_inner_corners": [columns, rows],
        "checkerboard_square_size_mm": board["nominal_square_size_mm"],
        "rms_reprojection_px": float(rms),
        "per_frame_rms_px": per_frame,
        "corner_detection_methods": methods,
        "no_corner_detection": missed,
        "excluded_frames": sorted(excluded_frames),
    }
    (output_dir / "camera.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"OpenCV RMS: {rms:.3f} px across {len(names)} of {len(detections) + len(missed)} views")
    for name in sorted(per_frame, key=per_frame.get, reverse=True):
        print(f"  {name}: {per_frame[name]:.3f} px")
    print(f"No corner detection: {', '.join(missed) or 'none'}")
    print(f"Saved {output_dir / 'camera.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/calibration"))
    parser.add_argument("--exclude", action="append", default=[], metavar="FRAME.png")
    args = parser.parse_args()
    try:
        calibrate(args.data, args.output, set(args.exclude))
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Calibration failed: {error}\n")


if __name__ == "__main__":
    main()
