"""Inspect coarse HaMeR predictions or evaluate saved note and chord pairs."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote

import cv2
import numpy as np

from contact_geometry import (DISTORTION, HAMER, check_frame, plane, read_contact,
                              read_json, save_json, segments, vector)
from register_pilot_hand import load_mano_obj

EVALUATION = Path("outputs/evaluation")
FRAMES = Path("data/guitar/frames")
POSES = ("baseline", "refined")
SCORABLE_CONTACT = ("visible", "verified")


def pixels(points, camera):
    xyz = np.asarray(points, dtype=float).reshape(-1, 3)
    if (xyz[:, 2] <= 0).any():
        raise ValueError("Projection requires positive depth")
    distortion = np.array([camera["distortion_coefficients"][c] for c in DISTORTION])
    uv, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3),
                              np.array(camera["camera_matrix"], dtype=float), distortion)
    return uv.reshape(-1, 2)


def validate_reference(reference, candidates, camera):
    sample = reference["sample_id"]
    label = reference["string"], reference["fret"]
    contact_ok = reference["contact_status"] in SCORABLE_CONTACT
    if contact_ok and label not in candidates:
        raise ValueError(f"Reference outside registered grid for {sample}")
    mark = reference.get("fingertip_pixel")
    pixel_ok = reference["pixel_status"] == "verified"
    if pixel_ok and mark is None:
        raise ValueError(f"Missing verified pixel for {sample}")
    if mark is not None:
        x, y = vector(mark, 2)
        if not (0 <= x < camera["image_width_px"] and 0 <= y < camera["image_height_px"]):
            raise ValueError(f"Reference pixel outside image for {sample}")
    return contact_ok, pixel_ok


def measure(point, candidates, surface, camera, ref=None):
    """Same 3D readout and image projection for every saved pose."""
    origin, normal = surface
    uv = pixels(point, camera)[0]
    row = read_contact(point, candidates)
    row["projected_pixel"] = uv.tolist()
    row["signed_string_plane_mm"] = float((point-origin) @ normal)
    mark = ref.get("fingertip_pixel") if ref else None
    eligible = ref and ref["contact_status"] in SCORABLE_CONTACT
    row["exact_match"] = (row["string"], row["fret"]) == (ref["string"], ref["fret"]) if eligible else None
    row["mark_distance_px"] = float(np.linalg.norm(uv-mark)) if mark is not None else None
    return row


def compare(reference, baseline, refined, board, camera):
    sample = reference["sample_id"]
    check_frame(sample, camera, baseline, refined, board)
    finger = reference["finger"]
    candidates = segments(board)
    contact_ok, pixel_ok = validate_reference(reference, candidates, camera)
    result = dict(sample_id=sample, finger=finger, contact_eligible=contact_ok,
                  pixel_eligible=pixel_ok, contact_status=reference["contact_status"],
                  pixel_status=reference["pixel_status"], optimizer_choice=refined.get("selected_contact"))
    for name, pose in zip(POSES, (baseline, refined)):
        tip = pose["fingertips"][finger]
        if tip["vertex_index"] != baseline["fingertips"][finger]["vertex_index"]:
            raise ValueError(f"Fingertip index mismatch for {sample}")
        result[name] = measure(vector(tip["point_mm"]), candidates, plane(board), camera, reference)
    return result


def compare_chord(reference, baseline, refined, board, camera):
    rows = {}
    for contact in reference["contacts"]:
        finger = contact["finger"]
        if finger in rows or finger not in baseline["fingertips"]:
            raise ValueError(f"Invalid or duplicate reference finger for {reference['sample_id']}: {finger}")
        label = dict(contact, sample_id=reference["sample_id"])
        rows[finger] = compare(label, baseline, refined, board, camera)
    if not rows:
        raise ValueError(f"No labeled chord fingers for {reference['sample_id']}")
    eligible = reference.get("contacts_complete") is True and all(
        row["contact_eligible"] for row in rows.values()
    )
    source = refined.get("contact_source")
    choices = refined.get("selected_contacts", [])
    result = dict(sample_id=reference["sample_id"], fingers=rows, contact_source=source,
                  optimizer_choices=choices, chord_eligible=eligible,
                  exact_match={name: all(row[name]["exact_match"] for row in rows.values())
                               if eligible else None for name in POSES})
    if eligible and source in ("automatic_chord", "guessed_chord"):
        expected = {(c["finger"], c["string"], c["fret"]) for c in reference["contacts"]}
        actual = {(c["finger"], c["string"], c["fret"]) for c in choices}
        result["selection"] = dict(correct=len(expected & actual), extra=len(actual - expected),
                                   missed=len(expected - actual), exact_match=actual == expected,
                                   count_supplied=refined["contact_selection"]["requested_count"] is not None)
    return result


def summarize_chords(rows):
    paired = [row for row in rows if "fingers" in row]
    eligible = [row for row in paired if row["chord_eligible"]]
    fingers = [finger for row in paired for finger in row["fingers"].values()]
    contacts = [row for row in fingers if row["contact_eligible"]]
    marked = [row for row in fingers if row["pixel_eligible"]]
    summary = dict(references=len(rows), paired=len(paired), chord_n=len(eligible),
                   contact_n=len(contacts), pixel_n=len(marked),
                   exclusions={row["sample_id"]: row.get("reason", "Incomplete or uncertain chord labels")
                               for row in rows if not row.get("chord_eligible")})
    for name in POSES:
        summary[name] = dict(
            contact_accuracy=sum(row[name]["exact_match"] for row in contacts)/len(contacts)
            if contacts else None,
            exact_chord_accuracy=sum(row["exact_match"][name] for row in eligible)/len(eligible)
            if eligible else None,
            median_error_px=median(row[name]["mark_distance_px"] for row in marked) if marked else None,
        )
    selection = [(row["contact_source"], row["selection"]) for row in eligible if "selection" in row]
    if selection:
        summary["automatic_selection"] = {}
        for name, source, count_supplied in (("inferred_count", "automatic_chord", False),
                                             ("supplied_count", "automatic_chord", True),
                                             ("guessed_chord", "guessed_chord", False)):
            selected = [row for method, row in selection
                        if method == source and row["count_supplied"] == count_supplied]
            if selected:
                summary["automatic_selection"][name] = dict(
                    chord_n=len(selected), exact_matches=sum(row["exact_match"] for row in selected),
                    correct=sum(row["correct"] for row in selected),
                    extra=sum(row["extra"] for row in selected), missed=sum(row["missed"] for row in selected),
                )
    return summary


def summarize(rows):
    pairs = [r for r in rows if "baseline" in r]
    contacts = [r for r in pairs if r["contact_eligible"]]
    marked = [r for r in pairs if r["pixel_eligible"]]
    summary = dict(references=len(rows), paired=len(pairs), contact_n=len(contacts),
                   pixel_n=len(marked), exclusions={})
    for r in rows:
        if "reason" in r:
            reasons = [r["reason"]]
        else:
            reasons = [f"{k}: {r[k+'_status']}" for k in ("contact", "pixel")
                       if not r[k+"_eligible"]]
        if reasons:
            summary["exclusions"][r["sample_id"]] = reasons
    for name in POSES:
        count = sum(r[name]["exact_match"] for r in contacts)
        summary[name] = {
            "correct": count if contacts else None,
            "accuracy": count / len(contacts) if contacts else None,
            "median_error_px": median(r[name]["mark_distance_px"] for r in marked) if marked else None,
        }
    summary["corrections"] = [r["sample_id"] for r in contacts
                              if not r["baseline"]["exact_match"] and r["refined"]["exact_match"]]
    summary["regressions"] = [r["sample_id"] for r in contacts
                              if r["baseline"]["exact_match"] and not r["refined"]["exact_match"]]
    summary["refined_misses"] = [r["sample_id"] for r in contacts if not r["refined"]["exact_match"]]
    return summary


def overlay(image, reference, row, board, camera):
    """Common crop. Rings locate predictions and crosses locate image marks."""
    h, w = image.shape[:2]
    if (w, h) != (camera["image_width_px"], camera["image_height_px"]):
        raise ValueError("Frame size differs from camera calibration")
    candidates = segments(board)
    lines = pixels(list(candidates.values()), camera).reshape(-1, 2, 2)
    mark = reference.get("fingertip_pixel")
    points = [row[k]["projected_pixel"] for k in POSES]
    if mark is not None:
        points.append(mark)
    center = np.mean(points, axis=0)
    width = min(w, max(600, int(2*np.max(np.abs(np.array(points)[:, 0]-center[0])))+100))
    height = min(h, max(360, int(2*np.max(np.abs(np.array(points)[:, 1]-center[1])))+100))
    left = int(np.clip(center[0]-width/2, 0, w-width))
    top = int(np.clip(center[1]-height/2, 0, h-height))
    panels = []
    for name in POSES:
        result = row[name]
        color = (255, 191, 50) if name == "baseline" else (108, 244, 98)
        grid = image.copy()
        for line in lines:
            a, b = np.rint(line).astype(int)
            cv2.line(grid, a, b, (200, 194, 65), 1, cv2.LINE_AA)
        canvas = cv2.addWeighted(grid, 0.65, image, 0.35, 0)
        segment = candidates[result["string"], result["fret"]]
        a, b = np.rint(pixels(segment, camera)).astype(int)
        cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)
        point = np.rint(result["projected_pixel"]).astype(int)
        for stroke, thickness in [((15, 15, 15), 6), (color, 3)]:
            cv2.circle(canvas, point, 8, stroke, thickness, cv2.LINE_AA)
        if mark is not None:
            for stroke, thickness in [((255, 255, 255), 6), ((140, 0, 205), 3)]:
                cv2.drawMarker(canvas, np.rint(mark).astype(int), stroke, cv2.MARKER_CROSS,
                               18, thickness, cv2.LINE_AA)
        crop = canvas[top:top+height, left:left+width]
        panel = cv2.copyMakeBorder(crop, 60, 85, 0, 0, cv2.BORDER_CONSTANT, value=(34, 27, 22))
        title = f"{name.title()}    {row['finger']}    string {result['string']}, fret {result['fret']}"
        cv2.putText(panel, title, (18, 39), 0, .82, color, 2, cv2.LINE_AA)
        caption = f"Ring to string segment in 3D   {result['distance_mm']:.2f} mm"
        cv2.putText(panel, caption, (18, height+92), 0, .64, (245, 245, 245), 1, cv2.LINE_AA)
        if mark is not None:
            label = f"Ring to cross ({row['pixel_status']} mark)   {result['mark_distance_px']:.1f} px"
            cv2.putText(panel, label, (18, height+124), 0, .64, (245, 245, 245), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)


def evaluate(folder, camera):
    ref = read_json(folder/"reference.json")
    sample = folder.name+".png"
    if ref["sample_id"] != sample or ref["pixel_coordinates"] != camera["pixel_coordinates"]:
        raise ValueError(f"Reference mismatch for {sample}")
    source = HAMER/folder.name
    paths = [source/f for f in ("baseline_hand.json", "refined_hand.json", "fretboard.json")]
    missing = [p.name for p in paths+[FRAMES/sample] if not p.is_file()]
    chord = "contacts" in ref
    if missing:
        row = dict(sample_id=sample, reason="Pending: " + ", ".join(missing))
        if chord:
            row["chord_eligible"] = False
        return row
    if not chord and not ref["finger"]:
        return dict(sample_id=sample, reason="Unknown finger")
    baseline, refined, board = map(read_json, paths)
    image = cv2.imread(str(FRAMES/sample))
    if image is None:
        raise ValueError(f"Could not decode {sample}")
    if chord:
        row = compare_chord(ref, baseline, refined, board, camera)
        overlays = [(folder/f"paired_{label['finger']}.png", label, row["fingers"][label["finger"]])
                    for label in ref["contacts"]]
    else:
        row = compare(ref, baseline, refined, board, camera)
        overlays = [(folder/"paired.png", ref, row)]
    for path, label, finger_row in overlays:
        if not cv2.imwrite(str(path), overlay(image, label, finger_row, board, camera)):
            raise OSError(f"Could not write {path}")
    save_json(folder/"metrics.json", row)
    return row


def baseline_metrics(hand, board, camera, reference=None):
    """Inspect every tip, using a reference only to score its specified finger."""
    sample = hand["sample_id"]
    check_frame(sample, camera, hand, board)
    grid, surface = segments(board), plane(board)
    finger = reference.get("finger") if reference else None
    if reference and (reference["sample_id"] != sample or
                      reference["pixel_coordinates"] != camera["pixel_coordinates"]):
        raise ValueError(f"Reference mismatch for {sample}")
    if finger and finger not in hand["fingertips"]:
        raise ValueError(f"Unknown reference finger for {sample}")
    eligible = validate_reference(reference, grid, camera) if finger else (False, False)
    report = dict(sample_id=sample, reference_finger=finger, contact_eligible=eligible[0],
                  pixel_eligible=eligible[1], fingertips={})
    for key in ("contact_status", "pixel_status"):
        report[key] = reference[key] if finger else "no labeled finger"
    for name, tip in hand["fingertips"].items():
        point = vector(tip["point_mm"])
        target = vector(tip["hamer_target_pixel"], 2)
        row = measure(point, grid, surface, camera, reference if name == finger else None)
        row.update(vertex_index=tip["vertex_index"], point_mm=point.tolist(),
                   hamer_target_pixel=target.tolist(),
                   registration_shift_px=float(np.linalg.norm(target - row["projected_pixel"])))
        if row["mark_distance_px"] is not None:
            row["raw_mark_distance_px"] = float(np.linalg.norm(target-reference["fingertip_pixel"]))
        report["fingertips"][name] = row
    if not report["fingertips"]:
        raise ValueError(f"No fingertips for {sample}")
    return report


def baseline_summary(rows):
    ready = [r for r in rows if "fingertips" in r]

    def scored(metric):
        return [r["fingertips"][r["reference_finger"]] for r in ready if r[metric+"_eligible"]]

    contacts, marked = scored("contact"), scored("pixel")
    correct = sum(t["exact_match"] for t in contacts)
    exclusions = {}
    for row in rows:
        reasons = [row["reason"]] if "reason" in row else [
            f"{metric}: {row[metric+'_status']}" for metric in ("contact", "pixel")
            if not row[metric+"_eligible"]]
        if reasons:
            exclusions[row["sample_id"]] = reasons
    return dict(frames=len(rows), ready=len(ready), contact_n=len(contacts), pixel_n=len(marked),
                correct=correct if contacts else None, accuracy=correct/len(contacts) if contacts else None,
                median_raw_error_px=median(t["raw_mark_distance_px"] for t in marked) if marked else None,
                median_registered_error_px=median(t["mark_distance_px"] for t in marked) if marked else None,
                exclusions=exclusions)


def viewer_data(source, folder, hand, board, camera, metrics, ref):
    """Prepare the offline viewer. Raw OBJ vertices use the demo's y-up camera."""
    def relative(path):
        return quote(Path(os.path.relpath(path, folder)).as_posix())

    xyz = np.asarray(hand["vertices_mm"], dtype=float)
    registered = pixels(xyz, camera)
    raw = None
    obj = source/"raw"/Path(hand.get("source_mesh", "")).name
    if obj.is_file() and "hamer_demo_focal_px" in hand:
        vertices, _ = load_mano_obj(obj)
        vertices = vertices * [1, -1, -1]
        center = np.array([camera["image_width_px"], camera["image_height_px"]])/2
        raw = vertices[:, :2] / vertices[:, 2:3] * hand["hamer_demo_focal_px"] + center
        for tip in hand["fingertips"].values():
            if not np.allclose(raw[tip["vertex_index"]], tip["hamer_target_pixel"], atol=.01):
                raise ValueError("Raw mesh and saved HaMeR projections disagree")
    grid = board["fret_wire_points_mm"]
    wires = np.array([p["point_mm"] for p in grid])
    orbit = source/"combined_viewer.html"
    return dict(metrics=metrics, reference=ref, image=relative(FRAMES/hand["sample_id"]),
                viewer=relative(orbit) if orbit.is_file() else None,
                registered=registered.round(3).tolist(), raw=raw.round(3).tolist() if raw is not None else None,
                xyz=xyz.round(4).tolist(), faces=hand["faces"], grid=grid,
                gridPixels=pixels(wires, camera).round(3).tolist(), normal=plane(board)[1].tolist())


def evaluate_baseline(image_path, camera):
    source, folder = HAMER/image_path.stem, EVALUATION/image_path.stem
    paths = [source/"baseline_hand.json", source/"fretboard.json"]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        return dict(sample_id=image_path.name, reason="Pending: " + ", ".join(missing))
    image = cv2.imread(str(image_path))
    if image is None or image.shape[:2] != (camera["image_height_px"], camera["image_width_px"]):
        raise ValueError(f"Missing or incorrectly sized frame {image_path}")
    hand, board = map(read_json, paths)
    check_frame(image_path.name, camera, hand, board)
    ref_path = folder/"reference.json"
    ref = read_json(ref_path) if ref_path.is_file() else None
    metrics = baseline_metrics(hand, board, camera, ref)
    data = viewer_data(source, folder, hand, board, camera, metrics, ref)
    template = Path(__file__).with_name("baseline_viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    save_json(folder/"baseline_metrics.json", metrics)
    (folder/"baseline.html").write_text(template.replace("__REPORT_DATA__", payload), encoding="utf-8")
    print(f"{image_path.name}   {folder/'baseline.html'}")
    print("Finger    String  Fret   Gap (mm)   Plane (mm)   Registration shift (px)")
    for name, tip in metrics["fingertips"].items():
        print(f"{name:9} {tip['string']:>6} {tip['fret']:>5} {tip['distance_mm']:>10.2f}"
              f" {tip['signed_string_plane_mm']:>+12.2f} {tip['registration_shift_px']:>25.2f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true",
                        help="Inspect all coarse HaMeR exports without requiring labels or refinement")
    parser.add_argument("--sample", help="Limit --baseline to one original PNG filename")
    args = parser.parse_args()
    camera = read_json(HAMER/"camera.json")
    if args.sample and not args.baseline:
        parser.error("--sample requires --baseline")
    if args.baseline:
        frames = sorted(FRAMES.glob("*.png"))
        if args.sample:
            frames = [path for path in frames if path.name == args.sample]
        if not frames:
            parser.error("No matching original PNG frames")
        rows = [evaluate_baseline(path, camera) for path in frames]
        report = baseline_summary(rows)
        if not args.sample:
            save_json(EVALUATION/"baseline_summary.json", report)
        elif "reason" in rows[0]:
            print(rows[0]["reason"])
        print(f"Ready {report['ready']}/{len(rows)}. Eligible for contact: {report['contact_n']}, "
              f"pixel error: {report['pixel_n']}.")
        return
    rows = [evaluate(p.parent, camera) for p in sorted(EVALUATION.glob("*/reference.json"))]
    if not rows:
        raise ValueError("No reference files")
    summary = summarize([row for row in rows if "chord_eligible" not in row])
    chords = [row for row in rows if "chord_eligible" in row]
    if chords:
        summary["chords"] = summarize_chords(chords)
    save_json(EVALUATION/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
