# Team handoff

The goal is to recover the **interaction** from one photo. For this project, that means identifying which string and fret the player presses. HaMeR provides the starting hand. The registered guitar supplies possible contacts and a surface constraint. The experiment tests whether those constraints recover the played contact more reliably while keeping the hand aligned with the image.

The synthetic test uses known hover and penetration offsets to check the optimizer. The real-frame test compares baseline and refined contact predictions against withheld labels. A smaller surface penalty on its own shows that the optimizer followed the constraint. Independent string/fret agreement tests whether it recovered the interaction.

## Get started

Clone [the repo](https://github.com/Rishindrum/3d-deep-learning-final) or update your workstream branch from `main`. The hand and fretboard exports live under `outputs/hamer/`. Open the repo in Codex and use your assignment prompt below. Start with [01_Pilot_index.png](data/guitar/frames/01_Pilot_index.png).

## Message to the team

> Pull the branch with the pilot from https://github.com/Rishindrum/3d-deep-learning-final. We're testing whether adding guitar contact constraints helps HaMeR recover the played string and fret while staying aligned with the photo. Open the repo in Codex and use your assignment prompt below. Start with `01_Pilot_index.png`. The hand, grid, and `combined_viewer.html` are already in `outputs/hamer/`.

## Rishindra · data-geometry

The pilot has reviewed camera calibration, an exported HaMeR baseline, and a registered fretboard grid. The fit uses ruler spans of about 36 mm at the nut and 43.5 mm at the 12th fret. Confirm the string-clearance units and endpoints before applying surface offsets. Inspect the overlay and register the board separately for any additional working frames.

> Work on `data-geometry`. Read the project handoff and implement camera calibration, the HaMeR baseline export, and pilot fretboard registration. Document how to reproduce each step, inspect the projected grid on the pilot, and share the pilot outputs described below.

## Teammate 2 · optimizer

Start with two small PyTorch cases with known offsets, one hovering above the target string and one below the modeled board. Use separate string-contact and board-collision terms, plus a reprojection term to keep the fingertip near the image observation. Report the before/after distances, pixel error, and loss settings. Then run on the actual pilot, infer contact from the grid and model observations, and preserve the baseline coordinate system and fingertip indices.

> Work on `optimizer`. Test the known hovering and penetrating cases, then run the same refinement on the pilot in `outputs/hamer/`. Save the refined pose and inferred string/fret. Document how to reproduce both tests and keep the evaluation labels out of refinement and tuning.

## Teammate 3 · evaluation

Start with `01_Pilot_index.png` and the three single-note frames `11_String_1_fret_1.png`, `12_String_1_fret_3.png`, and `13_String_1_fret_2.png`. Inspect the frames to record the fretting finger, string, and fret where visible. Record a 2D fingertip reference where it can be annotated reliably. Use filenames as cues and record uncertainty for ambiguous labels. Build a side-by-side baseline/refined overlay and paired metrics with clearly marked placeholder predictions. Prepare a slide outline and results table.

> Work on `evaluation`. Label the pilot and three single-note frames independently and record uncertainty. Build a runnable before/after overlay and compare string/fret correctness and visible fingertip pixel error. Apply the same geometric contact-reading rule to both poses. Report the eligible sample count and one failure case. Synthetic or placeholder predictions should be labeled explicitly.

## Pilot exchange

| Owner | What to share |
| --- | --- |
| Data and geometry | `outputs/hamer/camera.json` for shared intrinsics and distortion. In `outputs/hamer/<frame-stem>/`, share `baseline_hand.json`, `fretboard.json`, and the overlays. The image is `data/guitar/frames/<frame-stem>.png`. |
| Optimizer | Write `refined_hand.json` beside `baseline_hand.json` with the same sample ID, coordinate convention, and vertex order if returning a mesh. If returning only fingertip corrections, retain their names and vertex indices. Include the selected contact and loss settings and document the runnable command. |
| Evaluation | Keep reference labels in `outputs/evaluation/<frame-stem>/` with the paired overlay, baseline/refined metrics, units, sample counts, and exclusions. |

| Input | Fields to use |
| --- | --- |
| `camera.json` | `camera_matrix`, `distortion_coefficients` in OpenCV order `k1, k2, p1, p2, k3`, image width and height, and `pixel_coordinates`. |
| `baseline_hand.json` | `vertices_mm`, zero-based `faces`, and named `fingertips`. Each fingertip has a `vertex_index`, `point_mm`, `projected_pixel`, and `hamer_target_pixel`. Use `hamer_target_pixel` as the model-derived optimizer target and reserve independently annotated pixels for evaluation. |
| `fretboard.json` | `string_plane.point_mm`, its unit `normal_toward_camera`, and `fret_wire_points_mm` keyed by `fret` and `string`. Each entry is a string/fret-wire intersection. Use the space between wires `n-1` and `n` when proposing a contact that plays fret `n`. Fret 0 is the nut. |

Use the original PNG filename as the sample ID. Pilot pixels are measured from the top-left of the original distorted image. The 3D values are millimeters in the OpenCV camera frame with x right, y down, and z away from the camera. Number strings 1 through 6 from high E to low E. The current geometry models a flat string plane. Its signed distances are useful for debugging. Physical penetration measurements require the surface below the strings and a hand depth check. Keep the evaluation labels separate from optimizer inputs.

The evaluator opens the original single-note image and records the played string and fret, the finger if visible, and the visible fingertip pixel if it can be located confidently. The optimizer uses HaMeR's prediction and the grid without these answers. Once baseline and refined poses are saved, apply the same candidate-reading rule to both using the same fingertip and grid. Compare the resulting string/fret predictions and pixel errors on the same eligible frames. Report any contact selected internally by the optimizer separately if it differs from the contact read from the final pose. Mark ambiguities and report the count per metric. With one view, plane violations are a model-based diagnostic. Physical penetration requires independent depth and surface validation.

All 13 frames have fretboard exports, and the 12 fretting-hand frames have selected HaMeR baselines. The pilot and the three single-note frames (`11_` through `13_`) are the first evaluation set to label and score. Use `pilot_overlay.png` for the combined image check. Use the chord frames as additional examples or failure cases while their individual contacts are unlabeled. For paired scores, use only frames with independent labels and both predictions. Use `06_Empty_fretboard` as a geometry control without a hand baseline.

Finish the current rigid-geometry comparison first. A later string-pressing experiment can add a supplied finger/string/fret target and a model of the string seating against the fret crown. For that experiment, compare generic contact and functional fretting as separate outputs. A supplied target is scored for attainment. The existing blind experiment scores whether the refinement recovers the held-out string and fret.
