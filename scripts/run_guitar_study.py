"""Reproduce the four reference frames and sweep registration and loss scales."""

import os
import sys
from pathlib import Path

# Each benchmark worker owns one compute thread.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np

from handcontact.adapters import REAL, ROOT, guitar, read
from handcontact.baselines import legacy, nearest, original
from handcontact.evaluation import strain
from handcontact.io import metadata, options, save
from handcontact.optimization import Settings, refine


def perturbed(obs, parameter, value):
    hand = obs.hand
    v = hand.vertices.copy()
    if parameter == "scale":
        v *= value
    elif parameter == "depth_mm":
        v[:, 2] += value
    elif parameter == "tip_mm":
        v += hand.weights[hand.names.index("index"), :, None] * [0, value, 0]
    elif parameter == "object_mm":
        return replace(obs, obj=replace(obs.obj, centers=obs.obj.centers + [0, value, 0]))
    elif parameter == "focal_factor":
        k = obs.camera.matrix.copy()
        k[0, 0] *= value
        k[1, 1] *= value
        return replace(obs, camera=replace(obs.camera, matrix=k))
    return replace(obs, hand=replace(hand, vertices=v))


def run_case(task):
    sample, method, parameter, value, params, steps = task
    obs = perturbed(guitar(sample), parameter, value)
    image = cv2.imread(str(ROOT / "data/guitar/frames" / (sample + ".png")), 0)
    if image is None:
        raise ValueError(sample)
    row = dict(sample=sample, method=method, parameter=parameter, value=value)
    start = perf_counter()
    try:
        if method == "B4":
            saved = legacy.SCALES.copy()
            mesh = legacy.MESH_SETTINGS.copy()
            try:
                if parameter in ("image_px", "displacement_mm", "contact_mm"):
                    legacy.SCALES[parameter] *= value
                    if parameter == "contact_mm":
                        legacy.MESH_SETTINGS["string_mm"] *= value
                pred = original(obs, image)
            finally:
                legacy.SCALES.update(saved)
                legacy.MESH_SETTINGS.update(mesh)
        elif method == "M1":
            settings = Settings(steps=steps)
            if parameter in ("image_px", "displacement_mm", "contact_mm"):
                settings = replace(settings, **{parameter: getattr(settings, parameter) * value})
            pred = refine(obs, params["prior"], params["temperature"], settings)
        else:
            pred = nearest(obs, method, cutoff=params["cutoff"])
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return dict(row, error=str(exc), runtime_ms=(perf_counter() - start) * 1000)
    row.update(runtime_ms=(perf_counter() - start) * 1000, **strain(obs.hand, pred.vertices))
    i, j = pred.event.key
    tips = pred.vertices[obs.hand.tips]
    delta = obs.camera.project(tips) - obs.pixels
    row.update(
        finger=obs.hand.names[i] if i >= 0 else None,
        contact=obs.obj.labels[j] if j >= 0 else None,
        reprojection_px=float(np.linalg.norm(delta, axis=1).mean()),
        gap_mm=float(obs.obj.distances(tips)[i, j]) if i >= 0 else None,
        shift_mm=float(np.linalg.norm(tips - obs.hand.points, axis=1).max()),
        diagnostics=pred.diagnostics,
    )
    index = obs.hand.names.index("index")
    row["index_gap_mm"] = float(obs.obj.distances(tips)[index].min())
    if parameter == "base":
        # Apply the legacy reference-finger readout separately, after inference.
        ref = read(ROOT / "outputs/evaluation" / sample / "reference.json")
        idx = obs.hand.names.index(ref["finger"])
        key = int(obs.obj.distances(tips)[idx].argmin())
        expected = (ref["string"], ref["fret"])
        eligible = ref["contact_status"] in ("visible", "verified")
        row.update(
            reference_status=ref["contact_status"],
            pixel_status=ref["pixel_status"],
            correct=(row["finger"] == ref["finger"] and row["contact"] == expected)
            if eligible
            else None,
            reference_finger_contact=obs.obj.labels[key],
            reference_finger_gap_mm=float(obs.obj.distances(tips)[idx, key]),
            ref_tip_reprojection_px=float(np.linalg.norm(delta[idx])),
            reference_finger_match=(obs.obj.labels[key] == expected) if eligible else None,
        )
    return row


def main():
    cfg, out, _ = options(__doc__)
    params = read(out / "calibration.json")["mixed"]
    sweeps = dict(
        base=[1],
        scale=[0.9, 0.95, 1.0, 1.05, 1.1],
        depth_mm=cfg["depth_mm"],
        object_mm=[-5, -2, 2, 5],
        tip_mm=[-20, -10, 10, 20],
        focal_factor=[0.95, 1.05],
        image_px=[0.5, 2.0],
        contact_mm=[0.5, 2.0],
        displacement_mm=[0.5, 2.0],
    )
    tasks = []
    for sample in REAL:
        for param, values in sweeps.items():
            methods = (
                ["B0", "B1", "B2", "B3", "B4", "M1"] if param == "base" else ["B0", "B4", "M1"]
            )
            if param in ("image_px", "contact_mm", "displacement_mm"):
                methods = ["B4", "M1"]
            for value in values:
                tasks.extend((sample, m, param, value, params, cfg["steps"]) for m in methods)
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        results = list(pool.map(run_case, tasks))
    save(out / "guitar.json", dict(metadata(cfg), results=results))
    print(len(results), "guitar trials;", sum("error" in r for r in results), "failures")


if __name__ == "__main__":
    main()
