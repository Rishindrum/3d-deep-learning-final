# Precision hand reconstruction · experiment protocol

The first milestone tests whether joint registration and local mesh adjustment improve the **identity of the contacting finger and target** and the absolute 3D pose. The original experiment remains available in [the guitar guide](contact_experiment.md). Read the [measured results](milestone_1_results.md) before extending this benchmark.

## Reproduce the run

Use Python 3.12 and the packages listed in the original README. This checkout has a CPU environment. Run from the repository root. The plotting command uses the machine's Python with Matplotlib, SciPy, NumPy and OpenCV. All calculations use CPU, camera-space millimeters and original distorted pixels.

```sh
.venv/bin/python -B scripts/generate_benchmark.py --config configs/milestone_1.yaml
.venv/bin/python -B scripts/run_benchmark.py --config configs/milestone_1.yaml --methods all
.venv/bin/python -B scripts/run_ablations.py --config configs/milestone_1.yaml
.venv/bin/python -B scripts/run_guitar_study.py
.venv/bin/python -B -m unittest discover -s tests -v
python3 -B scripts/plot_study.py
python3 -B scripts/plot_study.py --sample keyboard-0006-0
```

The config uses YAML's JSON subset. For a quick check, copy it, set `per_family` to 40 and use a new `output` path. Use the same config for every command. For a full run, allow roughly 20 MB for local results and several minutes on a multicore CPU. Each worker uses a single compute thread.

The ignored `runs/milestone_1/` folder holds the synthetic observations and references in separate compressed JSONL files, the development calibration, per-method summaries, hashed prediction chunks, paired bootstrap intervals, real-frame trials and plots. A method can resume from each completed 400-example chunk. Reuse a config with matching source and data to resume. Use a new output directory when changing Python packages or comparing independent timing runs. Seed, package versions, base Git revision and a Python source digest accompany the measurements. A rerun that reuses checkpoints preserves the original timings.

## Data and method interface

The reusable input is `Observation(hand, camera, obj, pixels, visible)`. A hand holds mesh vertices, faces, tip indices, digit names and smooth geodesic displacement weights. A camera contains intrinsics and distortion. Each object maps region IDs to labels, centers, local axes, half-extents and optional collision solids. A zero second extent represents a segment. Rectangular key tops and raised buttons use two positive extents. Regions support closest-point queries, projected distances and box signed distances.

```python
from handcontact.adapters import guitar, REAL, read
from handcontact.optimization import refine
from pathlib import Path

params = read(Path("runs/milestone_1/calibration.json"))["mixed"]
obs = guitar(REAL[0])
prediction = refine(obs, params["prior"], params["temperature"])
if prediction.event.active:
    print(obs.hand.names[prediction.event.finger], obs.obj.labels[prediction.event.region])
print(prediction.diagnostics, prediction.alternatives)
```

The return value includes vertices in the input order, a contact event with the estimated target point, diagnostics and up to five ranked explanations. Finger and region indices are zero-based. The pair (-1, -1) represents no contact. Each active hypothesis jointly fits a rotation vector, a translation, a scale adjustment and a smooth displacement centered on one digit. Bounds are 15°, 60 mm and ±15%. Local displacement is regularized by its magnitude and the integrated squared gradient of the displacement field. The regularizer uses original edges as a reference. The return value records edge changes separately during evaluation.

For each digit, M1 takes the union of its five nearest 3D targets and, when visible, five nearest projected targets. It fits all candidates plus free motion using batched float64 PyTorch L-BFGS with a 36-iteration budget. The hypotheses share a line search. Projection uses a robust pixel residual for visible tips. Collision samples five tips and the initially deepest vertex. Evaluation measures maximum penetration over all 778 vertices. Registered real strings have unknown board clearance, so the real experiment omits solid collision. The synthetic board is 2 mm below the strings.

B0 reads the nearest 3D finger-region pair. B1 uses visible 2D projections. B2 adds a 3D rejection threshold. B3 moves only the nearest tip vertex onto the target. B4 calls the original two-stage guitar solver, which excludes thumbs. Synthetic B4 receives the initialized projection for a missing pixel and runs without contour evidence. Real B4 uses the original grayscale image. The 2D baseline approximates each projected edge by its endpoint chord.

## Synthetic protocol

- Construct 500 clean configurations per family with two noisy observations each. Both observations stay together. Every fifth group is development. Each family has 200 development and 800 test observations. The generator balances the five digits and allocates 25% of trials to hovering.
- Sample guitar meshes as shape templates. Use a fixed hull point within 6 mm of a nominal tip where available, and orient the digit's supporting plane toward the target. Check that all vertices lie on the outward side of the clean surface. Hover heights are 3, 8, 15 and 30 mm. Only one template supports the little finger under this rule. Real frames keep their original MANO indices.
- Randomize camera-relative viewpoint, target location and in-plane orientation. Independently corrupt hand scale, camera-axis depth, individual fingers, object translation and object rotation. Generate image observations from the clean tips with independent pixel noise. Randomly mask two tips in 35% of observations. Visibility is simulated. Corruptions can put the initially nearest finger or target on the wrong side of a decision boundary.
- Reconstruct the corrupted mesh from its template and compact transforms before calling a predictor. The predictor receives numerical observations only. The scorer reconstructs the clean mesh from separate reference data and checks IDs. Oracle target selection with the active finger supplied runs after automatic inference.
- Hold residual scales fixed across domains. On development data choose the B2 threshold and M1 free-motion penalty by balanced contact detection accuracy. Fit a temperature by minimizing negative log likelihood on examples with the correct candidate in the shortlist. Document shortlist misses separately. Freeze all three values. For transfer, repeat calibration exclusively on guitar development examples and evaluate buttons and keys.
- High noise means at least 10 mm tip noise or at least 20 mm absolute depth offset. A 3D distance margin below 3 mm between the nearest two candidates defines ambiguity. Report masked-target results separately.

The clean and corrupted inputs model a controlled geometry problem. They reuse shapes across splits and share the underlying perturbation model. The test covers variation in targets, views and corruptions. Claims about anatomical accuracy, new users and real videos require separate measurements.

## Research decision

Continue to a broader reconstruction claim when the method beats the strongest simple baseline by five percentage points on difficult contacts, reduces median fingertip error by 20%, preserves whole-hand accuracy and lowers extreme local strain. Require consistent gains on at least two object families and measure transfer. Use separate metrics for hover false positives and functional contact selection. Keep the current test set frozen as a regression suite once results have informed design decisions.

## Candidate real data

These are initial local storage budgets for small pilots. Check file sizes and access before fetching a subset. No new personal recordings are required for this milestone.

| Priority | Evidence and access | Pilot budget |
| --- | --- | ---: |
| [PianoVAM v1.2](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) | Public, CC BY-NC 4.0. Synchronized video and MIDI with 1,800 manual finger labels over 11 recordings in `Fingering_GT`. MediaPipe landmarks are predictions. Start with manual TSVs, note events and a few corresponding clips. | 5 GB |
| [SKY-Piano](https://huggingface.co/datasets/SKY-Piano/SKY-Piano) | Gated access, CC BY-NC-ND 4.0 with additional research permission. Motion capture, MIDI and a subset of manual fingering. Check video availability for the requested release. | 2 GB |
| [ARCTIC](https://arctic.is.tue.mpg.de/license.html) | Registered access under noncommercial scientific research terms. Articulated objects, hand pose and multiview sequences. Start with one object and one camera. | 10 GB |
| [ContactPose](https://github.com/facebookresearch/ContactPose#licensing) | Sample available, larger data via IEEE DataPort. Hand and object poses, contact maps and RGB-D. Mesh licenses vary by model. Other data under MIT. | 2 GB |

MIDI establishes activation timing and key identity. Use human labels for the finger, and independent motion or multiview references for metric 3D accuracy. Keep event logs and evaluation labels out of the visual inference path.
