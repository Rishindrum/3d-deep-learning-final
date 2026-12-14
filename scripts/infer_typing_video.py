"""Infer fingertip image positions and depth from the typing reference video."""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def run(video, calibration, model_path, output):
    record = json.loads(calibration.read_text())["models"]["joint_fixed_clock"]
    K = np.array(record["K"])
    dist = np.array(record["distortion"])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or (cap.get(3), cap.get(4)) != (1280, 720):
        raise ValueError("Expected the 1280 by 720 typing reference video")
    fps = cap.get(cv2.CAP_PROP_FPS) * 4
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        num_hands=2,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    xyz = []
    pixels = []
    times = []
    fit_cost = []
    with mp.tasks.vision.HandLandmarker.create_from_options(opts) as model:
        for i in range(4320):
            if not cap.grab():
                break
            if i % 4:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            # The determined lens model operates at source pixel coordinates. The crop is
            # only for the detector and its landmark coordinates are mapped back to source.
            crop = cv2.cvtColor(frame[150:620, 200:965], cv2.COLOR_BGR2RGB)
            result = model.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=crop), round(i / fps * 1000)
            )
            if len(result.hand_landmarks) != 2:
                continue
            tracks = []
            for p, q in zip(result.hand_landmarks, result.hand_world_landmarks, strict=True):
                uv = np.array([(200 + 765 * j.x, 150 + 470 * j.y) for j in p], np.float64)
                shape = np.array([(j.x, j.y, j.z) for j in q], np.float64) * 1000
                ok, r, t = cv2.solvePnP(shape, uv, K, dist, flags=cv2.SOLVEPNP_SQPNP)
                if not ok:
                    break
                points = shape @ cv2.Rodrigues(r)[0].T + t.ravel()
                recon = cv2.projectPoints(shape, r, t, K, dist)[0][:, 0]
                discrepancy = np.linalg.norm(recon - uv, axis=1).mean()
                if points[:, 2].min() < 150 or points[:, 2].max() > 900 or discrepancy > 20:
                    break
                tip = [4, 8, 12, 16, 20]
                xy = cv2.undistortPoints(uv[tip], K, dist)[:, 0]
                on_ray = np.column_stack([xy, np.ones(len(tip))]) * points[tip, 2, None]
                tracks.append((uv[:, 0].mean(), uv[tip], on_ray, discrepancy))
            if len(tracks) != 2:
                continue
            tracks.sort(key=lambda r: -r[0])
            # Far-side camera view shows anatomical left on image right.
            times.append(i / fps)
            pixels.append(np.concatenate([t[1] for t in tracks]))
            xyz.append(np.concatenate([t[2] for t in tracks]))
            fit_cost.append([t[3] for t in tracks])
            if i % 600 == 0:
                print(i, len(times), flush=True)
    np.savez_compressed(
        output,
        time=np.array(times),
        pixels=np.array(pixels),
        camera_xyz=np.array(xyz),
        residual=np.array(fit_cost),
    )
    cap.release()
    if not times:
        raise RuntimeError("No frames had two admissible hands")
    print("Accepted", len(times), "out of", 4320 // 4, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=Path("data/how_we_type/005307_sentences.MP4"))
    parser.add_argument(
        "--calibration", type=Path, default=Path("runs/remaining/camera/calibration.json")
    )
    parser.add_argument("--model", type=Path, default=Path("runs/typing_pose/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, default=Path("runs/remaining/camera/video_pose.npz"))
    args = parser.parse_args()
    run(args.video, args.calibration, args.model, args.output)
