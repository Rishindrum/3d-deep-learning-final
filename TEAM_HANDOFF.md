# Team handoff

We are comparing HaMeR’s baseline reconstruction of a fretting hand with a contact-aware refinement. The demo should show both reconstructions on the same guitar frame and measure how refinement affects image reprojection, fretboard penetration, and string/fret prediction.

## Get started

Clone [the repo](https://github.com/Rishindrum/3d-deep-learning-final) or fetch the branch containing the pilot. The repo includes the frames and the pilot outputs under `outputs/hamer/`. Use `data-geometry` as the integration branch until the pilot is merged into `main`. Open the cloned repo in Codex and use your assignment prompt below. Start with [01_Pilot_index.png](data/guitar/frames/01_Pilot_index.png).

## Message to the team

> Pull the branch with the pilot from https://github.com/Rishindrum/3d-deep-learning-final. The pilot files are already in `outputs/hamer/`. Open the repo in Codex and use your assignment prompt below. Start integration on `01_Pilot_index.png`. Open `combined_viewer.html` in the pilot folder to see the hand and fretboard together.

## Rishindra · data-geometry

The pilot has reviewed camera calibration, an exported HaMeR baseline, and a registered fretboard grid. The fit uses ruler spans of about 36 mm at the nut and 43.5 mm at the 12th fret. Confirm the string-clearance units and endpoints before applying surface offsets. Inspect the overlay and register the board separately for any additional working frames.

> Work on `data-geometry`. Read the project handoff and implement camera calibration, the HaMeR baseline export, and pilot fretboard registration. Document how to reproduce each step, inspect the projected grid on the pilot, and share the pilot outputs described below.

## Teammate 2 · optimizer

Start with a small PyTorch example containing a fingertip, a fretboard plane, a target image observation, and candidate string/fret contacts. Implement reprojection, non-penetration, and a candidate-contact term. Test that the synthetic refinement reduces penetration and stays near the image observation. Report the starting and ending errors and loss settings. Then connect the same refinement to the real pilot exports and preserve the baseline coordinate system and joint ordering. Use geometric candidates and image observations to infer contact.

> Work on `optimizer`. Read the project handoff and build the reproducible synthetic fingertip refinement first. Print before/after reprojection and penetration. Make the implementation accept the shared pilot inputs when they arrive, and document dependencies and a runnable command. The evaluation labels are held out.

## Teammate 3 · evaluation

Start with `01_Pilot_index.png` and the three single-note frames `11_String_1_fret_1.png`, `12_String_1_fret_3.png`, and `13_String_1_fret_2.png`. Inspect the frames to record the fretting finger, string, and fret where visible. Record a 2D fingertip reference where it can be annotated reliably. Use filenames as cues and record uncertainty for ambiguous labels. Build a side-by-side baseline/refined overlay and paired metrics with clearly marked placeholder predictions. Prepare a slide outline and results table.

> Work on `evaluation`. Read the project handoff, label the four single-note images, and build a runnable overlay and metrics tool using placeholder predictions. Document the inputs and commands. Report reprojection error in pixels, penetration in millimeters, and string/fret accuracy on confidently labeled contacts. Report the sample count for each metric.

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

The evaluator opens the original single-note image and records the played string and fret, the finger if visible, and the visible fingertip pixel if it can be located confidently. The optimizer uses HaMeR's prediction and the grid without these answers. Once baseline and refined predictions are saved, compare their string/fret choices and their pixel distances to the independent label on the same frames. Mark ambiguities and report the count per metric. With one view, use plane violations as a model-based diagnostic. Physical penetration requires independent depth and surface validation.

The pilot folder is the first complete export. Other frame directories are pending until both the baseline and the per-frame fretboard are available. Use `06_Empty_fretboard` as a geometry control. Run baseline and refinement on the pilot and check the projected grid and fingertip alignment together before processing the remaining usable frames.
