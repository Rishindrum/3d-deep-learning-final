# Team handoff

We are comparing HaMeR’s baseline reconstruction of a fretting hand with a contact-aware refinement. The demo should show both reconstructions on the same guitar frame and measure how refinement affects image reprojection, fretboard penetration, and string/fret prediction.

## Get started

Clone [the repo](https://github.com/Rishindrum/3d-deep-learning-final) or run `git pull --ff-only origin main` while on `main`. The pull includes 13 guitar frames and 15 checkerboard frames, with a timestamp manifest and a contact sheet for each. The first integration sample is [01_Pilot_index.png](data/guitar/frames/01_Pilot_index.png). Open the cloned repo folder in Codex and use the prompt for your assignment. Create your named branch from the updated `main`, or switch to it if it already exists.

## Message to the team

> Pull the latest `main` from https://github.com/Rishindrum/3d-deep-learning-final. The guitar and checkerboard frames are included. Open the repo in Codex and use your prompt in `TEAM_HANDOFF.md`. I’ll handle calibration, HaMeR, and fretboard geometry. The optimizer owner can start with the synthetic fingertip example, and the evaluation owner can start labeling the four single-note images and building the overlay and metrics. We’ll connect everything on `01_Pilot_index.png` once I share the baseline and fretboard exports.

## Rishindra · data-geometry

Calibrate the camera from `data/checkerboard/frames/` using the 7 × 7 inner-corner board described in `data/checkerboard/board.json`. Save image dimensions, camera intrinsics, distortion, and reprojection error. Check that camera settings and frame dimensions match the guitar footage, or document the conversion. Run HaMeR on the pilot and export the baseline hand and fingertip mapping. Register the fretboard and overlay projected fret and string lines on the pilot. Retake the nut and 12th-fret outer-string measurements before relying on the current taper values for final results.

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
| Data and geometry | Original PNG filename and dimensions, intrinsics and distortion, image-space convention, 2D observations used by the optimizer, baseline joints with their order and fingertip mapping, fretboard surface, and candidate contact positions keyed by string and fret |
| Optimizer | Same sample ID, refined joints in the baseline joint order, selected contact, loss settings, and a command to reproduce the result |
| Evaluation | Separate reference labels, paired overlay, baseline/refined metrics with units and sample counts, and any exclusions |

Use the original PNG filename as the sample ID. Use pixels measured from the top-left for 2D data and millimeters in camera coordinates for 3D data, with x right, y down, and z away from the camera. The geometry export should provide a point on the fretboard plane and a unit normal pointing toward the fretting hand. Use the same distorted or undistorted pixel convention for projections and observations. Number strings 1 through 6 from high E to low E and use fret 0 for the nut. Agree on the first exchange file layout with Rishindra before integrating, and record it here or in the relevant implementation README. Keep the evaluation labels separate from optimizer inputs.

For evaluation, use the 2D distance from the projected fingertip to the annotated pixel as reprojection error. Measure penetration as the depth below the board plane for points over the fretboard surface. A contact counts as correct when both the predicted string and fret match the reference. Compare baseline and refined predictions on the same eligible samples for each metric.

The synthetic and placeholder work can start immediately. Once the pilot exports arrive, run baseline and refinement on the same image and check the projected grid and fingertip alignment together. Then evaluate the remaining usable frames and prepare the paired result and one failure case for the talk.
