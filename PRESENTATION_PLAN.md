# Presentation preparation

The demo should show how contact-aware refinement changes the HaMeR reconstruction on a guitar fretboard. Use one single-note pilot to integrate the pipeline, then evaluate the remaining usable frames.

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
