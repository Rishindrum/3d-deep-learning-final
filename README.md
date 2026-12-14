# Contact-aware guitar hand reconstruction

**Can the guitar's geometry help us recover which string and fret a player is pressing from one photo?** HaMeR gives us the initial 3D hand. Two poses can look similar in the photo while placing the fingertip on different strings, above the string, or through the modeled board. Our contribution is to register the guitar and refine the hand using the possible string/fret contacts, the board surface model, and the original image alignment.

We test the refinement in two ways:

- **Controlled 3D test.** Start with known hovering and penetration errors. Measure how the refinement changes those errors and the fingertip's projected position.
- **Real guitar frames.** Compare baseline and refined string/fret predictions against independently labeled frames. Use the same rule to read a contact from each pose, and report fingertip pixel error and the number of eligible frames. Report cases where the pose looks more plausible but selects the wrong contact.

The string is the contact target. The surface below it is the collision boundary. Distances to the current estimated string plane describe the model's geometry. A physical depth claim would require an independently validated hand position and board surface. See [the team handoff](TEAM_HANDOFF.md) for the shared experiment and each person's role.

## Generalization benchmark

The [held-out typing and sensor experiments](docs/heldout_and_sensor_evidence.md) report the frozen six-person evaluation, the real typing video pilot, microphone-derived guitar pitch cues and piano timing robustness.

The [latest ablations and presentation figure](docs/depth_ablation.md) compare pooling presses across both hands with estimating one depth correction per hand. They also test when better synthetic guitar pose estimates yield the right finger, string and fret.

The [typing pose pilot](docs/typing_pose.md) measures real motion-capture fingertip recovery under controlled depth errors and checks how often a correction causes harm. It builds on the [team's typing motion benchmark](docs/typing_motion.md).

The [guitar transfer experiment](docs/guitar_transfer.md) tests how a depth correction calibrated on synthetic keys behaves on strings, including abstention, ambiguous pitch evidence and the existing guitar frames.

The [research direction](docs/research_direction.md) sets out how to test whether object transitions improve 3D hand estimates. The [video attribution experiments](docs/pianovam_attribution.md) establish the key-motion controls and a strong piano event baseline. The [3D constraint audit](docs/contact_constraint_audit.md) measures the effect of correct and wrong contact evidence in simulation.

See the [research sprint and agent assignments](docs/handoffs/README.md) for the typing, 3D refinement and piano experiments.

The [first research milestone](docs/milestone_1_results.md) compares automatic finger and target selection with absolute pose recovery on synthetic strings, keys and buttons. The [experiment protocol](docs/research_plan.md) includes commands for generating the 3,000 examples, running the baselines and ablations, and reproducing the guitar sensitivity study.

The [PianoVAM benchmark](docs/pianovam_results.md) measures whether a brief sequence of video-derived hand landmarks helps recover when a key was pressed and which finger pressed it. It includes a performer-disjoint comparison and reproduction commands.

The [piano video experiment](docs/pianovam_video.md) compares hand landmarks with local RGB changes at the keys on five development performers. It includes shifted controls, threshold selection and a failure analysis.

## Three-note guitar demo

The [guitar demo](docs/guitar_demo.md) shows the team's source frames alongside baseline and contact-refined meshes from the same side angle. It includes a render command and a comparison against the original guitar optimizer.

## Inspect the coarse HaMeR result first

Open the [interactive pilot report](outputs/evaluation/01_Pilot_index/baseline.html) in a local browser. Keep it in this checkout so it can load the original PNG. Choose **Photo**, **Raw HaMeR**, then **Registered** to compare the same crop. Select **Index** and switch to **Side view** to see the gap along the string-plane normal. **Orbit in 3D** opens the existing full-scene viewer.

To regenerate the reports from the repository root, use Python with NumPy and OpenCV. This works before refinement, without PyTorch or reference annotations.

```sh
python3 -m pip install numpy opencv-python-headless
python3 scripts/evaluate_contact.py --baseline
```

On macOS, run `open outputs/evaluation/01_Pilot_index/baseline.html`. To inspect just one frame, append `--sample 01_Pilot_index.png` to the evaluation command. The [batch summary](outputs/evaluation/baseline_summary.json) counts available frames and eligible labels separately. See [how to interpret the measurements](docs/contact_experiment.md#baseline-evaluation).

## Run contact refinement and evaluation

Open the [side-by-side mesh viewer](outputs/hamer/01_Pilot_index/comparison.html) in a local browser. **Side view** looks along the strings. The white dot marks the index tip and gold marks the closest string. Drag either panel to rotate both poses together. Choose **Photo** to inspect outline alignment and **Full hand** to see what stayed fixed.

The tracked pilot is ready to use. From the repository root in an activated Python environment, run

```sh
python3 -m pip install torch numpy scipy opencv-python-headless
python3 scripts/refine_contact.py controlled
python3 scripts/refine_contact.py refine
python3 scripts/evaluate_contact.py
python3 -m unittest discover -s tests -v
```

For a chord frame, repeat `--contact FINGER STRING FRET` to fit multiple supplied contacts in one mesh. See the [chord commands, output fields, and evaluation format](docs/contact_experiment.md#fit-a-supplied-chord-hypothesis).

Use `--auto-chord` to infer the fingers, strings, and frets from the registered hand and fretboard. The selector can leave any finger free. See the [automatic chord example](docs/contact_experiment.md#infer-chord-contacts).

Use `--guess-chord` to compare 52 fingerings across 47 chord forms at every fret offset that fits the registered grid. It guesses the shape, offset, and targets from the observed hand and fretboard. See the [shape-guided comparison](docs/contact_experiment.md#guess-a-chord-shape).

On macOS run `open outputs/hamer/01_Pilot_index/comparison.html`. The optimizer uses the original PNG and registered geometry to deform the selected finger while preserving mesh topology. It writes the full mesh to `refined_hand.json` beside the baseline. The [optimizer and evaluator notes](docs/contact_experiment.md) explain the loss and results. Both poses predict string 2, fret 2. The index tip moves from 11.05 mm to 0.14 mm away from that modeled segment. The tentative pilot label cannot establish an accuracy gain.

## Inputs

Clone or pull the repository to get the selected frames, contact sheets, and timestamp manifests. Guitar frames are in `data/guitar/frames/`, and calibration frames are in `data/checkerboard/frames/`. Keep the original videos, frame archives, and model weights outside Git.

`measurements.json` records the checkerboard and guitar dimensions. Repeat ruler readings gave outer-string spans of about 36 mm at the nut and 43.5 mm at the 12th fret. Reported low-E string-to-board distances still need their units and endpoints confirmed.

## Check the camera calibration

From the repo root in PowerShell, run:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install opencv-python-headless
& .\.venv\Scripts\python.exe .\scripts\calibrate_camera.py --exclude checkerboard_13.png --output outputs/calibration-reviewed
```

The script checks both timestamp manifests and verifies that the frames decode at a common resolution. It fits the checkerboard intrinsics and saves overall and per-frame RMS reprojection error, the camera matrix, and named distortion coefficients in `outputs/calibration-reviewed/camera.json`. Check the detected-corner overlays in the output directory's `corners/` folder. The command above excludes `checkerboard_13.png` because its overlay showed detections on the outer border. The detector also missed views 08 and 09 on OpenCV 5.1.0. The remaining 12 views gave 0.262 px fit RMS and 0.280 px leave-one-view-out RMS with a separately fitted pose for each held-out view.

Confirm that both videos used the same phone lens, zoom, and capture mode. Matching resolutions alone cannot establish this. Validate transfer to the guitar footage by projecting the fitted fretboard grid into the original pilot image and checking alignment with the visible fret wires and strings. Use the empty fretboard frame to identify landmarks, and verify their positions again on the pilot.

## First integration target

To reproduce the pilot fretboard alignment from the repo root in PowerShell:

```powershell
& .\.venv\Scripts\python.exe -m pip install scipy
& .\.venv\Scripts\python.exe .\scripts\register_pilot_fretboard.py --spans-mm 36 43.5
```

The script uses the reviewed camera calibration and the visible outer-string and fret-wire intersections in `docs/pilot_fretboard_landmarks.json`. It saves an overlay and `fretboard.json` in `outputs/hamer/01_Pilot_index/`. By default it estimates both outer-string spans from the pilot image. To use ruler measurements, add `--spans-mm` followed by the nut span and the 12th-fret span, in millimeters. The fit describes a flat string plane and provides fret-wire intersections. Final penetration measurements require a fretboard surface model and a hand export registered with the same camera.

Run the HaMeR demo on `01_Pilot_index.png` with `--save_mesh` and `--out_folder` pointing to `outputs/hamer/01_Pilot_index/raw/`. After it produces `01_Pilot_index_0.obj`, run:

```powershell
& .\.venv\Scripts\python.exe .\scripts\register_pilot_hand.py
& .\.venv\Scripts\python.exe -m pip install plotly
& .\.venv\Scripts\python.exe .\scripts\view_hamer_sample.py
```

The pilot image and outputs under `outputs/hamer/` are versioned together. Open the HTML in a browser and drag to orbit around the hand and the estimated string plane. The viewer works offline. Click a legend item to toggle the corresponding part. See [the pilot exchange](TEAM_HANDOFF.md#pilot-exchange) for the complete directory layout and JSON fields.

The hand export contains a zero-indexed MANO mesh in calibrated camera coordinates, five fingertip vertices, and their original HaMeR pixel targets. The script fits a rigid hand pose to those targets. It preserves HaMeR's hand scale by default and uses the demo focal length for the pilot (`5000 / 256 × 1920` pixels). It uses no fretboard contact information to move the hand. The hand fit error compares two model projections. It is distinct from a comparison against manual image labels.

The shared camera frame allows integration on the pilot. Treat signed distances to the string plane as diagnostics until the hand scale and depth are checked and a physical fretboard surface is available. For final penetration metrics, use the surface under the strings, the board footprint, and measurements of string clearance and fret height. Keep evaluation labels separate from baseline registration and refinement.

Run one real sample end to end using `01_Pilot_index.png`.

| Workstream | First deliverable |
| --- | --- |
| Data and geometry | Detect checkerboard corners, fit camera intrinsics and check reprojection error. Run HaMeR on the pilot, then overlay registered fret and string lines. |
| Optimization | Build a synthetic plane and fingertip case, then refine the real pilot using reprojection, non-penetration, and contact terms. |
| Evaluation | Label the pilot and three single-note frames independently. Compare string/fret matches and pixel error on paired baseline and refined results. Report estimated-plane distances as diagnostics. |

## Pilot data contract

The three additional single-note frames have independently fitted fretboard grids. Their landmarks are in `docs/single_note_fretboard_landmarks/`, and each frame's `outputs/hamer/<frame-stem>/` folder contains its fretboard JSON and overlay. To reproduce any of these fits, pass its JSON as `--landmarks` to `register_pilot_fretboard.py` with `--spans-mm 36 43.5`, `--calibration outputs/hamer/camera.json`, and the corresponding frame folder as `--output`.

The eight chord frames and the empty-board control use landmarks in `docs/chord_fretboard_landmarks/`. The fit uses visible intersections and projects the grid through the regions covered by the hand.

From WSL, run `bash scripts/run_hamer_frames.sh` from the project root to process the fretting-hand frames. It skips complete exports and skips the empty-board control. Use `bash scripts/run_single_note_hamer.sh` to limit it to the three additional single-note frames. Both scripts use the Linux Python in `~/miniforge3/envs/hamer/bin/python` directly. Set `HAMER_PYTHON` if your environment is elsewhere. The HaMeR checkout defaults to `~/hamer`, or you can pass its path as the first argument. Review combined overlays and select the fretting hand manually if a frame produces multiple meshes. Finished frame folders have both `fretboard.json` and `baseline_hand.json`.

- Use the original PNG filename as the sample identifier. Store image dimensions and report 2D points in pixels from the top-left, with x to the right and y down.
- Share camera intrinsics, distortion coefficients, and whether the image and points are in the distorted or undistorted pixel coordinates. Use the same convention in all projections for a given sample.
- Export the hand joints or mesh and fretboard geometry in a shared camera frame in millimeters. Use x right, y down, and positive z away from the camera. Convert the model outputs into that convention and document the joint ordering.
- The geometry should expose the contact surface and candidate locations indexed by string and fret. Number strings 1 to 6 from high E to low E and use fret 0 for the nut.
- Save baseline and refined predictions separately for the same sample. Keep the manually labeled contact in the evaluation inputs so it does not leak into fret/string accuracy measurements.

Split work into branches `data-geometry`, `optimizer`, and `evaluation`. Merge when each piece runs on the shared pilot, then evaluate the rest of the frames.

See the [team handoff](TEAM_HANDOFF.md) for branch assignments, Codex prompts, and pilot integration. See [Presentation preparation](PRESENTATION_PLAN.md) for later milestones and the [string-span diagram](docs/guitar_string_span.png) for guitar measurements.
