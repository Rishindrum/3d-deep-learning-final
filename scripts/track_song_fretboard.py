"""Track a seed fretboard registration through a short continuous shot."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from handcontact.adapters import read
from handcontact.geometry import Camera
from handcontact.io import save
from scripts.contact_geometry import plane


def board_pose(seed, name, rotation, translation, inlier_count, residual):
    matrix = cv2.Rodrigues(rotation)[0]
    offset = translation.ravel()

    def transform(point):
        return (matrix @ point + offset).tolist()

    origin, normal = plane(seed)
    return dict(
        seed,
        sample_id=name,
        landmark_count=inlier_count,
        landmark_rms_px=residual,
        string_plane=dict(
            point_mm=transform(origin), normal_toward_camera=(matrix @ normal).tolist()
        ),
        fret_wire_points_mm=[
            dict(wire, point_mm=transform(wire["point_mm"]))
            for wire in seed["fret_wire_points_mm"]
        ],
    )


def track(sequence, first, image, pixels, anchors, seed, camera, output):
    previous = image
    pixels = pixels.copy()
    rvec, tvec = np.zeros((3, 1)), np.zeros((3, 1))
    kept = 0
    for frame in sequence:
        file = first.parent / f"{frame:08d}.png"
        current = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        if current is None or current.shape != previous.shape:
            raise ValueError(f"Missing or mismatched frame {file}")
        forward, success, _ = cv2.calcOpticalFlowPyrLK(previous, current, pixels, None)
        if forward is None:
            break
        backward, back_success, _ = cv2.calcOpticalFlowPyrLK(
            current, previous, forward, None
        )
        if backward is None:
            break
        valid = success[:, 0].astype(bool) & back_success[:, 0].astype(bool)
        valid &= np.linalg.norm(backward[:, 0] - pixels[:, 0], axis=1) < 1.5
        points = np.ascontiguousarray(forward[valid, 0])
        anchors = np.ascontiguousarray(anchors[valid])
        if len(anchors) < 10 or cv2.contourArea(cv2.convexHull(points)) < 200:
            break
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            anchors,
            points,
            camera.matrix,
            camera.distortion,
            rvec,
            tvec,
            useExtrinsicGuess=True,
            reprojectionError=2.5,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if (
            not ok
            or inliers is None
            or len(inliers) < 10
            or len(inliers) < 0.55 * len(anchors)
        ):
            break
        use = inliers[:, 0]
        good = anchors[use]
        observed = points[use]
        rvec, tvec = cv2.solvePnPRefineLM(
            good, observed, camera.matrix, camera.distortion, rvec, tvec
        )
        if cv2.contourArea(cv2.convexHull(observed)) < 200:
            break
        projected = cv2.projectPoints(
            good, rvec, tvec, camera.matrix, camera.distortion
        )[0][:, 0]
        rms = float(np.sqrt(np.mean(np.sum((projected - observed) ** 2, axis=1))))
        if not np.isfinite(rms) or rms > 2.5:
            break
        record = board_pose(seed, file.name, rvec, tvec, len(use), rms)
        write_pose(output, record, file)
        previous, pixels, anchors = current, observed[:, None], good
        kept += 1
    return kept


def write_pose(output, pose, file):
    target = output / file.stem
    target.mkdir(parents=True, exist_ok=True)
    save(target / "fretboard.json", pose)


def run(work, calibration, seed_path, seed_frame, output):
    sequence = read(work / "timeline.json")
    count = sequence["frames"]
    if not 0 <= seed_frame < count:
        raise ValueError("Seed frame is outside the clip")
    first = work / "frames" / f"{seed_frame:08d}.png"
    camera_record = read(calibration)
    camera = Camera.from_record(camera_record)
    seed = read(seed_path)
    if seed["pixel_coordinates"] != camera_record["pixel_coordinates"]:
        raise ValueError("The seed and calibration use different pixel conventions")
    image = cv2.imread(str(first), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (
        camera_record["image_height_px"],
        camera_record["image_width_px"],
    ):
        raise ValueError("The seed frame and calibration have different dimensions")
    origin, normal = plane(seed)
    wire_points = [wire["point_mm"] for wire in seed["fret_wire_points_mm"]]
    outline = cv2.convexHull(np.rint(camera.project(wire_points)).astype(np.int32))
    mask = np.zeros(image.shape, np.uint8)
    cv2.fillConvexPoly(mask, outline, 255)
    pixels = cv2.goodFeaturesToTrack(
        image, maxCorners=160, qualityLevel=0.01, minDistance=7, mask=mask
    )
    if pixels is None or len(pixels) < 10:
        raise ValueError("Too few visible fretboard features in the seed frame")
    normalized = cv2.undistortPoints(pixels, camera.matrix, camera.distortion)[:, 0]
    rays = np.column_stack((normalized, np.ones(len(pixels))))
    scale = (origin @ normal) / (rays @ normal)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(
            "Fretboard feature rays do not intersect the seed plane in front of the camera"
        )
    anchors = rays * scale[:, None]
    write_pose(output, dict(seed, sample_id=first.name), first)
    forward = track(
        range(seed_frame + 1, count),
        first,
        image,
        pixels,
        anchors,
        seed,
        camera,
        output,
    )
    backward = track(
        range(seed_frame - 1, -1, -1),
        first,
        image,
        pixels,
        anchors,
        seed,
        camera,
        output,
    )
    print(f"Registered {forward + backward + 1} of {count} frames from this seed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("seed_board", type=Path)
    parser.add_argument("seed_frame", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.work, args.calibration, args.seed_board, args.seed_frame, args.output)
