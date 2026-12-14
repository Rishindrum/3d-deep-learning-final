# Presentation preparation

The demo should show how contact-aware refinement changes the HaMeR reconstruction on a guitar fretboard. Use one single-note pilot to integrate the pipeline, then evaluate the remaining usable frames.

## Research presentation

**Can a hand look right in the image and still play the wrong note?** Start with the guitar viewer and rotate it to show how two fingertip depths share an image location. Use the [held-out results and figure](docs/heldout_and_sensor_evidence.md) for the quantitative part of the talk.

1. **Show the ambiguity.** Use a single-note photo. Show the same fingertip projection from the camera and the side. Explain how a small error can change the selected finger or target.
2. **Show the correction.** A predicted press supplies an estimated key and finger. Intersect the viewing ray with the expected contact height. Nearby presses vote on depth. Separate votes by hand and downweight weaker detections.
3. **Show the measured result.** On six held-out typists with independent simulated hand drift at 6 mm, active marker error fell from 3.81 to 3.14 mm and finger-plus-key agreement at logged times rose from 56.5% to 57.9%. Show the near-clean cost and the 3.29% of 6 mm onsets worsened by over 2 mm.
4. **Explain what transfers.** The same ray geometry works for strings. Multiple positions can sound the same note. Pair microphone-derived pitch estimates with separately simulated guitar poses at the same reference pitch. Geometry and soft pitch evidence selected the right finger, string and fret in 79.9% of these paired cases, compared with 38.4% for geometry alone. The fixed geometry rule skipped all four real photos.
5. **Close with the evidence needed next.** Measure actual estimator errors using video and independent 3D positions. The held-out typing result uses measured motion with simulated input errors. Show the single-recording video pilot. Keyboard-projected event features raised matched video onsets from 2 to 16 of 56 and reduced median fingertip error from 53.33 to 42.99 mm. The remaining error and the alignment outliers set the scope of that result.

## Three-note guitar demo

Use the [rendered comparison and scoring notes](docs/guitar_demo.md) just before the typing results. On three frames from the team's original recording, the side view shows exactly where the source-aligned fingertip moves relative to the string. HaMeR's nearest-3D readout calls all three contacts with the thumb. Both guitar refinements recover the index finger, string and fret. The uniform-scale version keeps the photo projection fixed. Play the three-note render as an extracted-frame demo with synthesized notes.

## Original guitar demo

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
