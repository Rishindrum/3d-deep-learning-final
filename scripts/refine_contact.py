"""PyTorch single-note contact refinement. No evaluation files are inputs."""

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import torch
from scipy.optimize import Bounds, minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from contact_geometry import (DISTORTION, HAMER, check_frame, plane, read_contact,
                              read_json, save_json, segments, vector)

# Fixed scales, in the units of each residual. The prior breaks ties between
# otherwise plausible contacts requiring very different fingertip displacements.
SCALES = dict(contact_mm=1.0, image_px=6.0, collision_mm=0.5, displacement_mm=20.0)
SETTINGS = dict(residual_scales=SCALES, solver="LBFGS", max_iter=100,
                line_search_fn="strong_wolfe", dtype="float64")


def tensor(values):
    return torch.as_tensor(np.asarray(values), dtype=torch.float64)


def project(x, camera):
    """Differentiable OpenCV projection including radial and tangential distortion."""
    k = camera["camera_matrix"]
    k1, k2, p1, p2, k3 = (camera["distortion_coefficients"][c] for c in DISTORTION)
    u, v = (x[..., :2] / x[..., 2:3]).unbind(-1)
    r2 = u.square() + v.square()
    radial = 1 + r2 * (k1 + r2 * (k2 + k3 * r2))
    xd = u * radial + 2*p1*u*v + p2*(r2 + 2*u.square())
    yd = v * radial + p1*(r2 + 2*v.square()) + 2*p2*u*v
    return torch.stack((k[0][0]*xd + k[0][2], k[1][1]*yd + k[1][2]), dim=-1)


def solve(tips, candidates, camera, surface, clearance_mm=None):
    """Optimize one point per finger/segment hypothesis, then take minimum energy.

    A board exists only in the controlled scene, where its plane is infinite
    and its known positive clearance is measured along the string normal.
    """
    hypotheses = [(name, key) for name in sorted(tips) for key in candidates]
    start = tensor([vector(tips[name]["point_mm"]) for name, _ in hypotheses])
    target = tensor([vector(tips[name]["hamer_target_pixel"], 2) for name, _ in hypotheses])
    a, b = tensor([candidates[key] for _, key in hypotheses]).unbind(1)
    origin, normal = map(tensor, surface)
    if (start[:, 2] <= 0).any() or (a[:, 2] <= 0).any() or (b[:, 2] <= 0).any():
        raise ValueError("Points must be in front of the camera")
    delta = b - a
    x = start.clone().requires_grad_()
    optimizer = torch.optim.LBFGS([x], max_iter=SETTINGS["max_iter"],
                                  line_search_fn=SETTINGS["line_search_fn"])

    def residuals(y):
        t = ((y-a)*delta).sum(1) / delta.square().sum(1)
        closest = a + t.clamp(0, 1)[:, None]*delta
        res = {"contact_mm": (y-closest).norm(dim=1),
               "image_px": (project(y, camera)-target).norm(dim=1),
               "displacement_mm": (y-start).norm(dim=1)}
        if clearance_mm is not None:
            height = (y-origin) @ normal + clearance_mm
            res["collision_mm"] = torch.relu(-height)
        return res

    def energy(res):
        return sum((v / SCALES[k]).square() for k, v in res.items())

    def closure():
        optimizer.zero_grad()
        loss = energy(residuals(x)).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        costs = energy(residuals(x))
        if not torch.isfinite(costs).all() or (x[:, 2] <= 0).any():
            raise RuntimeError("Optimization returned invalid coordinates or loss")
        i = int(costs.argmin())
        name, (s, f) = hypotheses[i]

        def describe(y):
            row = {k: float(v[i]) for k, v in residuals(y).items()}
            row["signed_string_plane_mm"] = float((y[i]-origin) @ normal)
            row["point_mm"] = y[i].tolist()
            row["projected_pixel"] = project(y[i], camera).tolist()
            return row

        return {"selected_contact": {"finger": name, "string": s, "fret": f},
                "hypothesis_count": len(hypotheses), "energy": float(costs[i]),
                "before": describe(start), "after": describe(x)}


def controlled(camera):
    # Frontoparallel synthetic setup, off the optical axis so depth affects pixels.
    contact = np.array([60., -30., 400.])
    normal = np.array([0., 0., -1.])
    clearance = 2.0
    segment = {(1, 1): (contact - [15, 0, 0], contact + [15, 0, 0])}
    target = project(tensor(contact), camera).tolist()
    cases = {}
    for name, offset in (("hover", 10.), ("penetration", -clearance-8.)):
        tip = {"point_mm": contact + offset*normal, "hamer_target_pixel": target}
        run = solve({"index": tip}, segment, camera, (contact, normal), clearance)
        run["initial_offset_from_string_mm"] = offset
        run["final_error_to_known_point_mm"] = float(np.linalg.norm(run["after"]["point_mm"]-contact))
        cases[name] = run
    return {"synthetic": True, "known_point_mm": contact.tolist(), "target_px": target,
            "board_clearance_mm": clearance, "settings": SETTINGS, "cases": cases}


MESH_SETTINGS = {
    "solver": "L-BFGS-B with PyTorch gradients",
    "max_iter": 800,
    "support_mm": 70.0,
    "pad_mm": 20.0,
    "string_mm": 0.35,
    "projection_px": 6.0,
    "edge_search_px": 32,
    "contour_px": 4.0,
    "edge_strain": 0.06,
    "strain_threshold": 0.10,
    "excess_strain_weight": 30.0,
    "edge_direction_change": 0.25,
    "laplacian_mm": 0.5,
}


def finger_region(vertices, faces, tip_ids, selected):
    """Surface distances prevent the deformation jumping to adjacent fingers."""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    lengths = np.linalg.norm(vertices[i]-vertices[j], axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError("Degenerate mesh edge")
    graph = csr_matrix((lengths, (i, j)), shape=(len(vertices), len(vertices)))
    distances = dijkstra(graph, directed=False, indices=tip_ids)
    geo = distances[selected]
    active = (geo < MESH_SETTINGS["support_mm"]) & (distances.argmin(0) == selected)
    pad = active & (geo <= MESH_SETTINGS["pad_mm"])
    touching = active[i] | active[j]
    return active, pad, i[touching], j[touching]


def contour_targets(image, uv, faces, active, pad):
    """Find strong local image edges along exposed fingertip outline normals.

    The convex hull approximates the rounded distal outline. Reject points whose
    outward ray is still inside the projected hand (e.g. an occluded finger).
    """
    if image is None:
        return None
    hull = cv2.convexHull(uv[active].astype(np.float32), returnPoints=False).ravel()
    ids = np.flatnonzero(active)[hull]
    xy = uv[ids]
    tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    outward = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-8)
    mask = np.zeros_like(image)
    screen = np.rint(uv).astype(np.int32)
    for face in faces:
        cv2.fillConvexPoly(mask, screen[face], 1)
    radius = MESH_SETTINGS["edge_search_px"]
    samples = np.arange(-radius, radius+1)
    lines = xy[:, None, :] + outward[:, None, :] * samples[None, :, None]
    height, width = image.shape
    inside = ((lines >= 0) & (lines < [width-1, height-1])).all(axis=(1, 2))
    blurred = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 4)
    profiles = cv2.remap(blurred, lines.astype(np.float32), None, cv2.INTER_LINEAR)
    strength = np.abs(np.gradient(profiles, axis=1))
    keep, offsets = [], []
    for k in np.flatnonzero(pad[ids] & inside):
        x, y = np.rint(xy[k]+outward[k]*4).astype(int)
        peak = int(strength[k].argmax())
        if mask[y, x] or peak < 8 or peak+8 >= len(samples):
            continue
        contrast = abs(float(profiles[k, peak+8]-profiles[k, peak-8]))
        if contrast >= 60 and strength[k, peak] >= 5:
            keep.append(k)
            offsets.append(samples[peak])
    if len(keep) < 3:
        return None
    return ids[keep], tensor(outward[keep]), tensor(offsets)


def refine_mesh(hand, camera, surface, segment, proposal, image):
    """Fit the selected digit, holding its base and the other digits fixed.

    The distal pad approaches the chosen string from the camera-facing side.
    This local tangent approximation is separate from physical board collision.
    """
    cfg = MESH_SETTINGS
    xyz = np.asarray(hand["vertices_mm"], dtype=float)
    faces = np.asarray(hand["faces"], dtype=int)
    tips = hand["fingertips"]
    name = proposal["selected_contact"]["finger"]
    ids = [t["vertex_index"] for t in tips.values()]
    tip = tips[name]["vertex_index"]
    if not np.allclose(xyz[ids], [t["point_mm"] for t in tips.values()], atol=1e-5):
        raise ValueError("Fingertip and mesh coordinates disagree")
    active, pad, i, j = finger_region(xyz, faces, ids, ids.index(tip))
    a, b = segment
    normal = surface[1]
    along = (b-a) / np.linalg.norm(b-a)
    if abs(along @ normal) > 1e-5:
        raise ValueError("String segment must lie in the registered string plane")
    # Express local motion in a string-aligned orthonormal basis. The normal
    # component has a lower bound on the pad, even when another vertex sticks
    # out beyond the nominal MANO fingertip.
    basis = np.stack([along, np.cross(normal, along), normal])
    lower = np.full((active.sum(), 3), -np.inf)
    lower[pad[active], 2] = (a-xyz[pad]) @ normal
    base = tensor(xyz)
    target = tensor(tips[name]["hamer_target_pixel"])
    baseline_uv = project(base, camera)
    original_uv = baseline_uv[active]
    contour = contour_targets(image, baseline_uv.numpy(), faces, active, pad)

    def edge_error(vertices):
        idx, direction_uv, offset_px = contour
        change = project(vertices[idx], camera) - baseline_uv[idx]
        return (change * direction_uv).sum(1) - offset_px

    edges = base[i]-base[j]
    lengths = edges.norm(dim=1)
    src = torch.as_tensor(np.r_[i, j])
    dst = torch.as_tensor(np.r_[j, i])
    degree = torch.bincount(src, minlength=len(xyz))[active, None]
    local_basis = tensor(basis)
    seg_start, direction = tensor(a), tensor(along)
    length = float(np.linalg.norm(b-a))

    def objective(flat):
        variables = tensor(flat).requires_grad_()
        shift = torch.zeros_like(base)
        shift[active] = variables.reshape(-1, 3) @ local_basis
        updated = base + shift
        uv = project(updated[active], camera)
        offset = updated[tip]-seg_start
        nearest = (offset @ direction).clamp(0., length) * direction
        edge_change = shift[i]-shift[j]
        strain = (edges + edge_change).norm(dim=1)/lengths - 1
        sums = torch.zeros_like(base).index_add_(0, src, shift[dst])
        laplacian = shift[active]-sums[active]/degree
        cost = (
            ((offset-nearest)/cfg["string_mm"]).square().sum()
            + ((project(updated[tip], camera)-target)/SCALES["image_px"]).square().sum()
            + ((uv-original_uv)/cfg["projection_px"]).square().sum(1).mean()
            + (shift[active]/SCALES["displacement_mm"]).square().sum(1).mean()
            + (strain/cfg["edge_strain"]).square().mean()
            + cfg["excess_strain_weight"] * (
                torch.relu(strain.abs()-cfg["strain_threshold"])/cfg["edge_strain"]
            ).square().mean()
            + (edge_change.norm(dim=1)/lengths/cfg["edge_direction_change"]).square().mean()
            + (laplacian/cfg["laplacian_mm"]).square().sum(1).mean()
        )
        if contour is not None:
            # Pseudo-Huber limits the influence of a stray string or fret edge.
            residual = edge_error(updated)/cfg["contour_px"]
            cost = cost + (8*(torch.sqrt(1+(residual/2).square())-1)).mean()
        cost.backward()
        return cost.item(), variables.grad.numpy()

    initial = np.zeros_like(lower)
    result = minimize(objective, initial.ravel(), jac=True, method="L-BFGS-B",
                      bounds=Bounds(lower.ravel(), np.inf), options={"maxiter": cfg["max_iter"]})
    if not result.success:
        raise RuntimeError(f"Mesh optimization failed: {result.message}")
    fitted = xyz.copy()
    fitted[active] += result.x.reshape(-1, 3) @ basis
    if not np.isfinite(fitted).all() or (fitted[:, 2] <= 0).any():
        raise ValueError("Invalid refined hand coordinates")
    uv_shift = project(tensor(fitted[active]), camera)-original_uv
    strain = np.linalg.norm(fitted[i]-fitted[j], axis=1)/lengths.numpy()-1
    stats = dict(iterations=result.nit, energy=result.fun, active_vertices=int(active.sum()),
                 active_indices=np.flatnonzero(active).tolist(), pad_indices=np.flatnonzero(pad).tolist(),
                 pad_vertices=int(pad.sum()), min_pad_offset_before_mm=float(((xyz[pad]-a)@normal).min()),
                 min_pad_offset_after_mm=float(((fitted[pad]-a)@normal).min()),
                 active_projection_rms_shift_px=float(uv_shift.square().sum(1).mean().sqrt()),
                 rms_edge_strain=float(np.sqrt(np.mean(strain**2))),
                 max_abs_edge_strain=float(np.abs(strain).max()))
    stats["contour_samples"] = 0 if contour is None else len(contour[0])
    if contour is not None:
        stats["contour_rms_before_px"] = float(edge_error(base).square().mean().sqrt())
        stats["contour_rms_after_px"] = float(edge_error(tensor(fitted)).square().mean().sqrt())
    return fitted, stats


def refine(hand, board, camera, image=None):
    candidates = segments(board)
    # Single-note fretting with the four fingers. The thumb supports the neck.
    tips = {k: t for k, t in hand["fingertips"].items() if k != "thumb"}
    if not tips:
        raise ValueError("No candidate fretting fingers")
    result = solve(tips, candidates, camera, plane(board))
    output = {k: deepcopy(hand[k]) for k in ("sample_id", "coordinate_system",
                                              "pixel_coordinates", "fingertips")}
    choice = result["selected_contact"]
    tip = output["fingertips"][choice["finger"]]
    segment = candidates[choice["string"], choice["fret"]]
    surface = plane(board)
    fitted, stats = refine_mesh(hand, camera, surface, segment, result, image)
    point = fitted[tip["vertex_index"]]
    uv = project(tensor(point), camera).numpy()
    signed = float((point-surface[0]) @ surface[1])
    after = dict(point_mm=point.tolist(), projected_pixel=uv.tolist(), signed_string_plane_mm=signed,
                 image_px=float(np.linalg.norm(uv-tip["hamer_target_pixel"])),
                 displacement_mm=float(np.linalg.norm(point-tip["point_mm"])),
                 contact_mm=read_contact(point, {(choice["string"], choice["fret"]): segment})["distance_mm"])
    tip.update(point_mm=point.tolist(), projected_pixel=uv.tolist(),
               signed_distance_to_flat_string_plane_mm=signed)
    output.update(selected_contact=choice, hypothesis_count=result["hypothesis_count"],
                  before=result["before"], after=after, proposal_energy=result["energy"],
                  settings={**SETTINGS, "mesh": MESH_SETTINGS}, mesh_diagnostics=stats,
                  representation="mesh", vertices_mm=fitted.tolist(), faces=hand["faces"],
                  mesh_indexing=hand["mesh_indexing"],
                  board_collision="disabled: unverified clearance and board surface",
                  pose_contact=read_contact(point, candidates))
    return output


def write_comparison(folder, hand, refined, board, camera):
    """Save a synchronized photo and 3D comparison without reading annotations."""
    def coordinates(points):
        return dict(xyz=np.round(points, 5).tolist(),
                    uv=project(tensor(points), camera).numpy().round(3).tolist())

    grid = board["fret_wire_points_mm"]
    name = refined["selected_contact"]["finger"]
    image = Path("data/guitar/frames") / hand["sample_id"]
    data = dict(sample=hand["sample_id"], choice=refined["selected_contact"],
                vertex=hand["fingertips"][name]["vertex_index"], faces=hand["faces"],
                normal=plane(board)[1].tolist(), image=quote(Path(os.path.relpath(image, folder)).as_posix()),
                grid=coordinates([p["point_mm"] for p in grid]),
                keys=[[p["string"], p["fret"]] for p in grid], stats=refined["mesh_diagnostics"],
                baseline=coordinates(hand["vertices_mm"]), refined=coordinates(refined["vertices_mm"]),
                readings=[read_contact(vector(pose["fingertips"][name]["point_mm"]), segments(board))
                          for pose in (hand, refined)])
    template = Path(__file__).with_name("mesh_comparison.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (folder/"comparison.html").write_text(template.replace("__MESH_DATA__", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("controlled", "refine"))
    parser.add_argument("samples", type=Path, nargs="*", help="Single-note HaMeR directories")
    args = parser.parse_args()
    camera = read_json(HAMER/"camera.json")
    if args.command == "controlled":
        report = controlled(camera)
        save_json(Path("outputs/optimizer/controlled.json"), report)
        for name, row in report["cases"].items():
            print(name, row["before"], row["after"])
        return
    for folder in args.samples or [HAMER/"01_Pilot_index"]:
        hand = read_json(folder/"baseline_hand.json")
        board = read_json(folder/"fretboard.json")
        check_frame(folder.name+".png", camera, hand, board)
        image = cv2.imread(str(Path("data/guitar/frames")/hand["sample_id"]), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (camera["image_height_px"], camera["image_width_px"]):
            raise ValueError("Expected original frame at the calibrated resolution")
        output = refine(hand, board, camera, image)
        save_json(folder/"refined_hand.json", output)
        write_comparison(folder, hand, output, board, camera)
        print(output["sample_id"], output["selected_contact"], output["pose_contact"])
        print("Mesh comparison:", folder/"comparison.html")


if __name__ == "__main__":
    main()
