# Contact-aware guitar hand reconstruction

Reconstruct a fretting hand and guitar neck in 3D. Compare the HaMeR baseline with contact-aware refinement, including fingertip placement and penetration into the fretboard.

## Inputs

Clone or pull the repository to get the selected frames, contact sheets, and timestamp manifests. Guitar frames are in `data/guitar/frames/`, and calibration frames are in `data/checkerboard/frames/`. Keep the original videos, frame archives, and model weights outside Git.

`measurements.json` records the checkerboard and guitar dimensions. The outer-string spans are initial ruler readings. Both were reported as the same value, so verify the taper before using it for final quantitative results.

## First integration target

Run one real sample end to end using `01_Pilot_index.png`.

| Workstream | First deliverable |
| --- | --- |
| Data and geometry | Detect checkerboard corners, fit camera intrinsics and check reprojection error. Run HaMeR on the pilot, then overlay registered fret and string lines. |
| Optimization | Build a synthetic plane and fingertip case, then refine the real pilot using reprojection, non-penetration, and contact terms. |
| Evaluation | Start with a placeholder prediction and build a before/after overlay plus reprojection, penetration, and fret/string metrics. Label the pilot and the three single-note frames. |

## Pilot data contract

- Use the original PNG filename as the sample identifier. Store image dimensions and report 2D points in pixels from the top-left, with x to the right and y down.
- Share camera intrinsics, distortion coefficients, and whether the image and points are in the distorted or undistorted pixel coordinates. Use the same convention in all projections for a given sample.
- Export the hand joints or mesh and fretboard geometry in a shared camera frame in millimeters. Use x right, y down, and positive z away from the camera. Convert the model outputs into that convention and document the joint ordering.
- The geometry should expose the contact surface and candidate locations indexed by string and fret. Number strings 1 to 6 from high E to low E and use fret 0 for the nut.
- Save baseline and refined predictions separately for the same sample. Keep the manually labeled contact in the evaluation inputs so it does not leak into fret/string accuracy measurements.

Split work into branches `data-geometry`, `optimizer`, and `evaluation`. Merge when each piece runs on the shared pilot, then evaluate the rest of the frames.

See the [team handoff](TEAM_HANDOFF.md) for branch assignments, Codex prompts, and pilot integration. See [Presentation preparation](PRESENTATION_PLAN.md) for later milestones and the [string-span diagram](docs/guitar_string_span.png) for guitar measurements.
