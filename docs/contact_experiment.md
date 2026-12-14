# Does a guitar constraint help us recover the played contact?

A pretrained hand model estimates the pose from one frame. We use a calibrated guitar grid and the visible finger outline to refine the mesh of one finger. We then ask whether that adjustment changes the predicted string and fret and how well the fingertip still lines up with the photo.

## Baseline evaluation

Run `python3 scripts/evaluate_contact.py --baseline` from the repository root. The evaluator scans the original PNGs and checks for both `baseline_hand.json` and `fretboard.json` under the matching HaMeR directory. It uses the shared camera calibration. Missing exports are listed as pending in [baseline_summary.json](../outputs/evaluation/baseline_summary.json). The command never loads a refined pose.

For a single frame use `python3 scripts/evaluate_contact.py --baseline --sample 01_Pilot_index.png`. This refreshes just that frame’s [HTML report](../outputs/evaluation/01_Pilot_index/baseline.html) and [baseline_metrics.json](../outputs/evaluation/01_Pilot_index/baseline_metrics.json), leaving the batch summary untouched.

### Reading the viewer

1. Select a fingertip and switch between **Photo** and **Raw HaMeR**. The cyan dot uses the original demo projection. The raw mesh comes from the saved OBJ when available. Without it the viewer still displays the exported target pixels. The guitar grid is a separate overlay you can turn off.
2. Choose **Registered** to inspect the hand after its rigid fit to the calibrated camera. **Shift** measures the pixel distance between the raw and registered projections. It describes how registration changed the prediction. Only the registered 3D coordinates share the guitar’s camera frame.
3. **Gap** measures 3D distance to the nearest finite string segment, shown in gold. Every finger has a nearest segment, including the thumb and fingers far from the neck. This is a candidate for the specified finger. The table does not infer which finger is pressing.
4. **Side view** looks across the neck. **Plane** measures perpendicular distance to the extended flat string plane, positive toward the camera. The dashed line can be shorter than the gap because the nearest point on the plane can lie between strings or outside the grid. **Orbit in 3D** opens the existing viewer when available.
5. **Image mark** shows a pink cross for the reference finger when a mark exists. Switch off **Focus on finger** for the full scene. All pixel measurements use the original resolution regardless of viewer zoom.

For scoring, use a separate [reference file](../outputs/evaluation/01_Pilot_index/reference.json) following the evaluation protocol below. The batch summary reports exact string/fret accuracy for eligible reference fingers and separate raw and registered median pixel errors on the same verified marks. The pilot mark is approximate. Its distances of 18.58 px to raw HaMeR and 14.19 px to the registered tip are descriptive only. Missing labels still allow inspection of all fingertips.

Run the baseline tests alone with `python3 -m unittest discover -s tests -p 'test_baseline.py' -v`.

## What ran

Follow the [commands in the README](../README.md#run-contact-refinement-and-evaluation). The scripts use the shared [calibration](../outputs/hamer/camera.json) and run on CPU. The pilot run used Python 3.12, PyTorch 2.7.1, NumPy 2.2.6 and OpenCV 4.12.

### Controlled tests with known synthetic geometry

The fingertip starts above a known string or inside a modeled board. In this synthetic scene only, the flat board sits 2 mm below the string. The target pixel is the projection of the original contact before perturbation. The solver knows the target segment in these tests.

| Synthetic case | String distance before / after (mm) | Board penetration before / after (mm) | Target error before / after (px) |
| --- | ---: | ---: | ---: |
| 10 mm hover | 10 / 0.025 | 0 / 0 | 5.700 / 0.005 |
| 8 mm inside board | 10 / 0.025 | 8 / 0 | 5.422 / 0.005 |

The [controlled report](../outputs/optimizer/controlled.json) checks recovery from known depth offsets. Correctly choosing among several possible strings requires a separate test.

### Pilot frame

Open the [mesh comparison](../outputs/hamer/01_Pilot_index/comparison.html). The two views share one camera. Use **Side view** for depth, **3D view** to orbit and **Photo** to inspect the outline. Each view isolates the adjusted finger by default. Turn on **Full hand** to restore the other vertices. The dashed line measures signed plane offset, and the gold ring identifies the nearest string in the end-on view.

![Side-by-side fingertip estimates on the same photograph](../outputs/evaluation/01_Pilot_index/paired.png)

| Pilot measurement | Registered HaMeR | Refined fingertip |
| --- | ---: | ---: |
| Nearest segment | String 2, fret 2 | String 2, fret 2 |
| Distance to nearest segment (mm) | 11.05 | 0.14 |
| Signed distance to estimated string plane (mm) | −10.95 | +0.03 |
| Lowest signed pad offset (mm) | −12.22 | 0.00 |
| RMS residual at seven fitted outline samples (px) | 14.30 | 2.71 |
| Error against HaMeR pixel target (px) | 9.37 | 9.06 |
| Distance to approximate image mark (px) | 14.19 | 12.59 |

The circle marks the projected fingertip. The cross marks an approximate visual reference. The fingertip moved 11.10 mm in 3D and 1.83 px in the photo. The fitted outline improved, and the contact prediction stayed the same. The outline samples and pad constraint enter the objective, so both are fitting diagnostics. The pilot lacks a validated board surface and independent hand depth.

The [summary](../outputs/evaluation/summary.json) covers four reference files and one paired reconstruction. **Zero pairs currently have a scorable contact and zero have a verified pixel.** The pilot pad hides the contact, and the annotator had seen the baseline. The other three single-note frames lack per-frame hand and guitar exports. Their filenames suggest the same string at different frets, so they provide limited testing of string identification.

## Teammate 2 · Optimization

[refine_contact.py](../scripts/refine_contact.py) reads the baseline hand, registered grid, calibration and original image. It never reads reference annotations. The single-note model assumes one non-thumb fretting finger.

**1. Choose a finger and string segment.** For each of four fingertips and 72 string segments, initialize a separate candidate at the original 3D fingertip and minimize the sum of squared, scaled residuals using batched PyTorch L-BFGS. All candidates share the solver but have separate coordinates. The lowest final energy wins.

| Residual | Scale | Purpose |
| --- | ---: | --- |
| Euclidean distance to finite string segment | 1 mm | Place the fingertip near the candidate string within its fret interval |
| Distance to the original HaMeR target after distorted camera projection | 6 px | Retain image evidence |
| Displacement from baseline fingertip | 20 mm | Discourage large corrections |
| Positive depth below the modeled board | 0.5 mm | Resist collisions in the controlled scene |

Each residual contributes its squared value divided by its squared scale. These fixed scales are modeling choices. The real run omits the physical collision term because the clearance is unverified.

**2. Fit the selected finger surface.** Use shortest paths along mesh edges to select vertices within 70 mm of the chosen tip that are closer to it than to other fingertips. On the pilot, 125 of 778 vertices can move. The remaining 653 stay fixed. The 42 vertices within 20 mm of the tip approximate the pad. We constrain the pad to approach the chosen string from the camera-facing side of a local tangent plane through the string. This conservative assumption ignores string deflection, finger compression and fret height.

The second pass uses PyTorch gradients with SciPy L-BFGS-B bounds on the pad. It penalizes fingertip distance to the finite segment (0.35 mm scale), reprojection, displacement and abrupt changes in neighboring vertex motion. Edge strain and changes to edge vectors discourage stretching and twisting. A stronger penalty applies above 10% absolute strain. The pilot's RMS edge strain is 5.5% and the maximum is 12.4%. This is local surface deformation with fixed connectivity. It does not infer joint rotations or certify anatomical feasibility.

The image term searches up to 32 pixels along outward normals of the projected finger outline in a blurred grayscale image. It rejects occluded and low-contrast samples. With at least three usable samples, a robust penalty encourages the projected vertices to follow the detected edges. False matches remain possible at fret wires. The pilot used seven samples. The [refined export](../outputs/hamer/01_Pilot_index/refined_hand.json) retains the complete vertex array, faces, fingertip indices and HaMeR targets. It records loss settings and mesh diagnostics separately from the held-out evaluation.

Once another single-note directory contains both input files, pass it explicitly, then evaluate again. For example, after the frame 11 export is ready, run

```sh
python scripts/refine_contact.py refine outputs/hamer/11_String_1_fret_1
python scripts/evaluate_contact.py
```

Multiple directories can follow `refine` in the single-contact experiment. Directory names determine paths and sample IDs. The solver does not parse contacts from filenames.

### Fit a supplied chord hypothesis

Repeat `--contact FINGER STRING FRET` for each selected finger. These example targets are illustrative hypotheses, not labels:

```sh
python scripts/refine_contact.py refine outputs/hamer/02_C1 --contact index 2 1 --contact middle 4 2 --contact ring 5 3
```

The Python entry point is `refine(hand, board, camera, image, contacts=contacts)`, where `contacts` is a list of objects with `finger`, `string`, and `fret`. Each non-thumb finger can appear once. The fit runs on a single mesh with one objective, including each target, each fingertip's reprojection and pad bound, and shared mesh penalties. It exports `selected_contacts`, `contact_source`, per-finger `contact_diagnostics`, and `mesh_diagnostics.fingers`. The viewer's finger selector shows diagnostics for each contact on the same fitted hand. The single-note command and legacy singular fields remain available for single-contact results.

### Infer chord contacts

```sh
python scripts/refine_contact.py refine outputs/hamer/02_C1 --auto-chord --output-root runs/automatic-chords
```

The automatic mode receives the source image, registered HaMeR hand, camera, and fretboard grid. It reuses the single-note fingertip solver to evaluate candidate contacts. It ranks each candidate by distance from the HaMeR fingertip pixel to the projected segment, normalized by local projected string spacing, plus a smaller penalty for costly 3D fits. It keeps the best fret on each string for each finger and minimizes the total cost across fingers. Each finger has a free option and each string can be selected once. The winning contacts go into one mesh solve. When every finger is free, the exported mesh is the starting HaMeR mesh.

Use `--contact-count 3` with `--auto-chord` to supply only the count. The selector still infers the fingers, strings, and frets. The optional `--output-root` writes `refined_hand.json` and `comparison.html` under a separate folder for each frame. Without it, the usual per-frame files are written beside the hand baseline. The JSON's `contact_selection` records the free fingers, candidate costs, and whether the count was supplied. The selector reads neither reference labels nor chord names. Its geometry scores are heuristics for ordinary chords with separate fretting fingers and strings. Confirming presses, including lightly touching or muted strings, needs additional evidence. Barre chords require a different contact representation.

### Guess a chord shape

```sh
python scripts/refine_contact.py refine outputs/hamer/07_A1 outputs/hamer/09_G1 --guess-chord --output-root runs/chord-shapes-extended
```

The mode compares 52 fingerings across 47 chord forms, with two to four fretting fingers. It includes major and minor sevenths, sixths, ninths, diminished shapes and alternate fingerings of A major, Cadd9, E minor, F major and G major. It translates each fingering by every nonnegative fret offset that keeps all its contacts on the registered grid. For example, an E minor shape uses fret 2 at the nut and absolute fret 5 if it starts three frets up. The output implies G minor under the corresponding capo tuning and voicing. A physical capo and which strings actually sound require separate evidence.

The ranking uses the projected fingertip locations and fit costs for the complete set of contacts. Two- and three-finger shapes need two contacts that beat their free costs. Four-finger shapes need three. The score includes the cost of leaving a finger free, which increases when that finger is near a possible contact. A logarithm reduces the influence of a poorly localized fingertip. The best supported shape supplies targets to the same mesh fitter. With no supported shape the solver falls back to the free assignment and records an empty chord guess. The export includes the full ranking, shape and offset, number of supporting fingers, and absolute string/fret targets.

Filenames, supplied targets and evaluation labels never enter the guess. The viewer also lists chord names that yield the exact same finger, string and fret assignment as the chosen shape. In one F major voicing, playing the open high E makes Fmaj7 and leaves all three fretted contacts identical. Barre chords and multiple simultaneous contacts from one finger need a different contact representation.

### Presentation comparisons

Package the four saved methods from the repository root. Pass the folder containing the original single-note and supplied-target runs. This example uses the path from the separate refinement checkout.

```sh
python scripts/refine_contact.py refine outputs/hamer/0[2345789]_* outputs/hamer/10_G2 --guess-chord --output-root runs/chord-shapes-extended
python scripts/build_chord_presentation.py --original-root ../../runs/before-after
```

The gallery defaults to `runs/chord-presentation-extended/index.html` and includes the single-note examples and all four methods on both takes of A, C, D, and G. It also exports three 1920 x 1080 PNGs for slides, including a controlled example with synthetic projected fingertips for shifted E minor and B diminished shapes. The one-finger chord fits live in `runs/chord-one-contact`. The four- and 20-shape runs are available in `runs/chord-shapes` and `runs/chord-shapes-expanded`, respectively, with galleries in `runs/chord-presentation` and `runs/chord-presentation-expanded`.

| Chord | Closest string or free | Guessed shape |
| --- | --- | --- |
| A | Both takes put the ring finger on string 1, fret 2 | Both move the ring finger to string 2, fret 2 |
| C and D | Both takes of each match the supplied sets | Same sets and fits |
| G | Both takes leave the ring finger free. Take 2 also puts the index finger on string 4, fret 2. | Both pick G6 and leave the ring finger free. Both put the index finger on string 5, fret 2. |

The closest-string/free mode matched 4 of 8 supplied contact sets. The 20-shape search matched 8 of 8 among 209 hypotheses per photo. The 52-fingering search matched 6 of 8 among 531 hypotheses per photo. Both G takes favored G6 because its two strong contacts explain the pose at lower cost than forcing the weak ring-finger contact. The current photos test unshifted chords. Higher-fret recovery was checked with synthetic fingertip positions.

For the demo, show A as a successful joint inference and G as a failure from adding a plausible alternative. For evaluation, freeze the catalogue and fit settings, collect independent contact references on new chords, capo positions, and hovers, then compare the contact sets and photo alignment across methods. Video or audio evidence could distinguish shapes that a still frame scores similarly. Independent 3D hand positions are needed to quantify metric pose improvement.

## Teammate 3 · Evaluation

[evaluate_contact.py](../scripts/evaluate_contact.py) scans `outputs/evaluation/<frame-stem>/reference.json`. It uses the same reference finger for both poses, checks the vertex index and reprojects the saved 3D points with OpenCV. This measures string/fret recovery for a specified finger. Inspect `optimizer_choice` separately to assess whether the optimizer chose that finger.

The [shared readout](../scripts/contact_geometry.py) takes the nearest finite 3D segment on the same grid for each pose. Fret n spans wires n−1 and n, starting at the nut. At equal distances within 1e−9 mm the lower string number wins, then the lower fret number. A finger hovering directly above a string can still predict that string.

For a fresh reference, inspect the original PNG without the overlay or predictions. Use the [pilot reference](../outputs/evaluation/01_Pilot_index/reference.json) as a schema. Preserve the PNG filename and original distorted pixel coordinates, measured from the upper left. Keep uncertain fields null if no estimate is possible and explain exclusions in `notes`.

- Record the visible fretting finger, string (1 is high E) and fret. Use `contact_status` of `visible` for an unambiguous image reading, `verified` for an independently confirmed label, or `tentative` for an uncertain one. Only the first two count toward exact-pair accuracy.
- Mark the center of the visible distal fingertip cap, a proxy for the mesh tip. Use `pixel_status` of `verified` for a reliable independent mark. An `approximate` mark can appear on the overlay but stays outside the median. Use `unavailable` when obscured.
- Keep labels out of candidate selection and tuning. The supplied draft marks are visual estimates from the original images. The pilot needs an independent review before use in a scored comparison.

The evaluator writes paired overlays and [per-frame metrics](../outputs/evaluation/01_Pilot_index/metrics.json) for complete pairs and lists exclusions in the summary. An empty denominator gives null. A **synthetic failure case** in [the tests](../tests/test_contact.py) puts the refined fingertip exactly on the wrong string. It has zero plane error and still counts as a regression. No verified real-frame miss is available yet.

### Score a chord frame

Save `outputs/evaluation/<frame-stem>/reference.json` with the original PNG's `sample_id`, `pixel_coordinates` set to `original_distorted`, and a `contacts` list. Each entry uses the single-note fields `finger`, `string`, `fret`, `contact_status`, `pixel_status`, and optional `fingertip_pixel`. Set `contacts_complete` to true only when all fretting fingers in the photo are accounted for. Keep these labels out of optimizer inputs, including the CLI contact arguments when measuring accuracy.

Run `python scripts/evaluate_contact.py` after saving the paired meshes beside the baseline files. It reports each labeled finger's nearest string and fret by the same rule on both meshes and writes one paired overlay per labeled finger. The chord summary includes per-contact agreement, verified pixel error, and exact agreement on all labeled fingers when the chord label is complete and all contacts are scorable. These metrics are conditional on the reference fingers. For automatic predictions with complete scorable labels, the evaluator separately counts correct, extra, and missed finger/string/fret choices and whole-set matches. It reports closest-string/free selection, supplied-count selection, and shape-guided selection separately. Supplied-target runs measure how well the fit followed the supplied contacts.
