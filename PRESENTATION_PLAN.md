# Presentation preparation

The demo should show how contact-aware refinement changes the HaMeR reconstruction on a guitar fretboard. Use one single-note pilot to integrate the pipeline, then evaluate the remaining usable frames.

## Presentation story

Ask whether the guitar's string and fret layout helps recover which contact was played from one photo. Credit HaMeR as the baseline. The project contribution is registering the guitar, building a contact-aware refinement, and testing it against independently labeled frames.

1. Show the original pilot and the HaMeR baseline.
2. Show the registered grid in the 3D viewer. Explain how it supplies possible contacts and how the image term keeps the hand close to what the camera saw.
3. Show the controlled test with known hovering and penetrating starts. Report how refinement changed those errors and the image projection.
4. Compare baseline and refinement on the same real labeled frames. Show string/fret matches, fingertip pixel error, and one failure case. A pose that stops crossing the plane but selects the wrong string illustrates the depth and contact ambiguity.
5. Explain that one photo leaves hand depth uncertain. Treat string-plane violations as a model-based diagnostic while physical depth and the surface are unvalidated.

| Milestone | Rishindra â€” data and geometry | Teammate 2 â€” optimization | Teammate 3 â€” evaluation and visuals |
| --- | --- | --- | --- |
| Start now | Share the repo with the selected frames included. Detect checkerboard corners, fit intrinsics, and run HaMeR on the pilot. Recheck the guitar's provisional measurements and register the fretboard in the pilot. | Build a runnable PyTorch test with an offset or penetrating fingertip and a fretboard plane. Implement reprojection and non-penetration, then add candidate-contact loss. | Label the pilot and three single-note frames. Build the overlay and metrics with placeholder predictions. Create a slide outline and results table. |
| Integrate on one frame | Share a pilot image, timestamp, camera parameters, hand baseline, and fretboard geometry in the agreed coordinate frame. Check the projected fret/string grid. | Read the pilot outputs and export a refined prediction in the same coordinate frame and joint order. Keep reference fret/string labels out of the refinement used for evaluation. | Compare baseline and refined predictions on the same pilot. Check that file identifiers, coordinate frames, and labels match. |
| Run the remaining takes | Register the fretboard per take as needed, inspect both A frames, and log unusable samples. | Run the same optimizer settings on the remaining usable frames and record failures. | Compute paired metrics on the same usable frames. Report reprojection, penetration, and fret/string accuracy only where labels support it. Build a side-by-side result and one failure case. |
| Assemble and rehearse | Present the problem, data capture, calibration, and the HaMeR baseline. Own the demo input files. | Present the contact objective, what each term changes, and the refinement demo. | Present the paired results, failure case, and limitations. Assemble the slides and coordinate a timed rehearsal. |

## Before the talk

- Freeze the results before making final slides. Record how many samples entered each metric and why any were excluded.
- Prepare a presentation flow of problem, data and calibration, HaMeR baseline, refinement, results, and limitations.
- Rehearse the handoffs and demo together using the actual presentation time limit.
- Export a PDF and keep a screenshot or recording of the demo for offline playback.
