# Selective contact refinement

**Keep the matched M1 threshold as the benchmark reference.** The two-stage model missed the advancement criterion on the original regression and the fresh draw. It reduced hover false positives slightly, but it also recovered fewer exact finger/region pairs, and its median five-tip error was slightly higher. The learned gate and the simple threshold both retained a pose-error reduction relative to the starting mesh.

## Reproduce

```sh
python -B scripts/run_selective_refinement.py
```

Run from the repository root with the handoff's Python 3.12 environment activated. Add `--smoke` for a smaller run or `--workers N` to change CPU concurrency. The original configuration has 600 development and 2,400 regression observations. The fresh draw has 2,400 test observations and uses seed 84271. Two corruptions share a clean scene in all splits. The smoke run uses fewer grouped folds only when the source has fewer than five independent scenes.

This run used Python 3.13.5 and CPU torch 2.9.1, numpy 2.3.2, scipy 1.16.1, opencv-python-headless 5.1.0.95, plotly 6.5.0. The code uses Python 3.12-compatible APIs. Verification used the available 3.13 environment.

The runner stores per-scene fits and predictions, frozen parameters, aggregate JSON, clustered intervals and development tradeoff plots under ignored `runs/selective_refinement/`. Use `python -B -m unittest discover -s tests -v` for integration tests.

## Decision and controls

Every fitted method shares one call to `handcontact.optimization.fit` per observation. The candidate reranker adds a weighted sum of four log-scaled penalties to the original energy. It uses visible target reprojection, mean visible fingertip reprojection, observed tip-to-region distance, and mean five-tip displacement. A regularized logistic gate then estimates whether any contact is present. It sees the free-minus-active energy, the gap between the two lowest active energies, displacement, candidate visibility, active and free reprojection residuals, and the free-fit distance to the proposed region. The gate selects either the chosen active fit or the existing free-motion fit. Both keep the original vertex order.

The reranking weight was picked inside grouped development folds to maximize active-pair accuracy. The gate was trained on the same four folds and predicted the fifth. Out-of-fold scores chose the threshold with the best exact accuracy at or below a 60% hover false-positive budget. The final weight and gate were refit on the complete development split. The matched M1 baseline uses the original active-energy ranking and the nearest attainable development hover rate at or below the learned policy’s. M1 budget uses the same 60% cap directly. Rerank only holds the original M1 rejection decision fixed. Rejection only keeps the original active ranking. B1 and B2 use the same scenes as all fitted methods.

IDs and clean-scene groups are bookkeeping for paired scoring and folds. Inference consumes numerical observations only. Ground-truth labels supervise the gate and score predictions after inference. The benchmark never reads the real guitar evaluation labels. Independent calibration on the fresh draw would invalidate the check.

| Development fit | Rerank weight | Gate cutoff | Matched M1 dev hover FP | Selective dev hover FP | Matched M1 dev exact | Selective OOF exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 2 | 0.7369 | 60.00% | 60.00% | 33.33% | 31.11% |
| Guitar only | 2 | 0.7376 | 54.00% | 54.00% | 20.00% | 23.33% |

## Results

Exact means the right finger and region among all true contacts. High is the existing high-noise slice. Hover FP is the share of hovers called contacts. Coverage is the share of all scenes called contacts. Readout is a separate nearest-region prediction from the final vertices on the same true-contact denominator. Pose metrics are camera-space errors without alignment, aggregated as medians of per-observation mean errors. Strain is the 95th percentile of each observation’s maximum edge strain relative to its starting mesh. Reprojection is against the observed visible tips. Times are median ms and include the resumed batch’s measured per-scene fit cost for methods that use the shared solver. Failures and rejections count as misses on true contacts.

### Original regression

2,400 observations, 1,800 contacts, 600 hovers and 1,241 high-noise contacts.

| Method | Exact | High | Hover FP | Coverage | Readout | Tip mm | Mesh mm | Strain p95 | Reproj px | ms | Fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 2D nearest | 39.28% | 38.68% | 100.00% | 100.00% | 21.22% | 30.63 | 29.66 | 0.00% | 15.74 | 0.21 | 0 |
| B2 3D nearest + rejection | 15.33% | 13.30% | 49.67% | 61.12% | 21.22% | 30.63 | 29.66 | 0.00% | 15.74 | 0.09 | 0 |
| M1 original | 29.67% | 28.69% | 60.67% | 71.33% | 33.00% | 25.17 | 23.40 | 27.22% | 8.49 | 249.28 | 0 |
| M1 forced | 42.11% | 39.97% | 100.00% | 100.00% | 42.00% | 17.27 | 15.80 | 49.98% | 8.90 | 249.29 | 0 |
| Free motion | 0.00% | 0.00% | 0.00% | 0.00% | 22.33% | 29.98 | 28.79 | 3.26% | 9.46 | 249.23 | 0 |
| M1 budget | 32.33% | 30.94% | 66.50% | 76.67% | 34.61% | 22.67 | 21.44 | 29.72% | 8.50 | 249.71 | 0 |
| M1 matched | 32.33% | 30.94% | 66.50% | 76.67% | 34.61% | 22.67 | 21.44 | 29.72% | 8.50 | 249.69 | 0 |
| Rerank only | 29.00% | 29.17% | 60.67% | 71.33% | 32.61% | 25.17 | 23.90 | 27.83% | 8.59 | 249.70 | 0 |
| Rejection only | 31.17% | 30.70% | 65.00% | 75.12% | 35.00% | 22.64 | 21.44 | 32.41% | 8.52 | 249.70 | 0 |
| Selective | 29.94% | 31.02% | 64.00% | 73.67% | 34.17% | 23.26 | 22.20 | 32.77% | 8.55 | 249.70 | 0 |

### Fresh seed 84271

2,400 observations, 1,800 contacts, 600 hovers and 1,219 high-noise contacts.

| Method | Exact | High | Hover FP | Coverage | Readout | Tip mm | Mesh mm | Strain p95 | Reproj px | ms | Fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 2D nearest | 43.28% | 44.05% | 100.00% | 100.00% | 21.83% | 31.29 | 30.30 | 0.00% | 15.51 | 0.23 | 0 |
| B2 3D nearest + rejection | 13.61% | 11.73% | 53.67% | 61.21% | 21.83% | 31.29 | 30.30 | 0.00% | 15.51 | 0.09 | 0 |
| M1 original | 31.50% | 30.02% | 64.83% | 72.96% | 35.83% | 24.86 | 23.51 | 27.32% | 8.67 | 270.82 | 0 |
| M1 forced | 42.44% | 40.20% | 100.00% | 100.00% | 42.17% | 17.22 | 16.18 | 48.46% | 8.99 | 270.86 | 0 |
| Free motion | 0.00% | 0.00% | 0.00% | 0.00% | 25.06% | 30.83 | 29.89 | 3.27% | 9.72 | 270.80 | 0 |
| M1 budget | 33.67% | 31.75% | 69.33% | 77.79% | 36.89% | 22.73 | 21.63 | 28.89% | 8.69 | 271.42 | 0 |
| M1 matched | 33.67% | 31.75% | 69.33% | 77.79% | 36.89% | 22.73 | 21.63 | 28.89% | 8.69 | 271.43 | 0 |
| Rerank only | 30.50% | 30.60% | 64.83% | 72.96% | 35.06% | 25.02 | 23.72 | 28.15% | 8.81 | 271.43 | 0 |
| Rejection only | 32.50% | 31.42% | 69.83% | 76.38% | 37.61% | 22.65 | 21.26 | 31.21% | 8.67 | 271.43 | 0 |
| Selective | 31.11% | 31.58% | 68.33% | 74.79% | 36.28% | 22.80 | 21.66 | 32.70% | 8.74 | 271.40 | 0 |

### Guitar-only development → keys and buttons, regression

1,600 observations, 1,200 contacts, 400 hovers and 815 high-noise contacts.

| Method | Exact | High | Hover FP | Coverage | Readout | Tip mm | Mesh mm | Strain p95 | Reproj px | ms | Fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 2D nearest | 43.17% | 42.70% | 100.00% | 100.00% | 22.75% | 30.69 | 29.74 | 0.00% | 14.91 | 0.22 | 0 |
| B2 3D nearest + rejection | 16.00% | 15.34% | 45.25% | 56.31% | 22.75% | 30.69 | 29.74 | 0.00% | 14.91 | 0.08 | 0 |
| M1 original | 27.67% | 27.98% | 47.50% | 61.12% | 32.42% | 28.35 | 27.52 | 24.80% | 8.38 | 258.36 | 0 |
| M1 forced | 45.58% | 44.29% | 100.00% | 100.00% | 45.67% | 17.68 | 16.16 | 49.20% | 8.69 | 258.38 | 0 |
| Free motion | 0.00% | 0.00% | 0.00% | 0.00% | 24.33% | 30.09 | 29.05 | 3.13% | 9.31 | 258.35 | 0 |
| M1 budget | 33.08% | 33.01% | 62.50% | 73.69% | 36.17% | 25.16 | 23.38 | 27.22% | 8.24 | 258.79 | 0 |
| M1 matched | 32.50% | 32.52% | 61.75% | 72.88% | 35.83% | 25.45 | 24.11 | 27.09% | 8.24 | 258.76 | 0 |
| Rerank only | 26.58% | 27.24% | 47.50% | 61.12% | 31.25% | 28.49 | 27.54 | 23.52% | 8.49 | 258.75 | 0 |
| Rejection only | 24.67% | 26.63% | 61.25% | 64.12% | 36.25% | 23.51 | 22.33 | 36.29% | 8.80 | 258.79 | 0 |
| Selective | 21.17% | 23.56% | 57.50% | 59.44% | 34.00% | 24.49 | 23.13 | 37.25% | 9.00 | 258.75 | 0 |

### Guitar-only development → keys and buttons, fresh

1,600 observations, 1,200 contacts, 400 hovers and 817 high-noise contacts.

| Method | Exact | High | Hover FP | Coverage | Readout | Tip mm | Mesh mm | Strain p95 | Reproj px | ms | Fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 2D nearest | 48.42% | 47.98% | 100.00% | 100.00% | 25.00% | 31.58 | 30.47 | 0.00% | 14.88 | 0.22 | 0 |
| B2 3D nearest + rejection | 14.17% | 12.48% | 48.75% | 55.19% | 25.00% | 31.58 | 30.47 | 0.00% | 14.88 | 0.08 | 0 |
| M1 original | 26.75% | 24.97% | 52.50% | 59.44% | 35.75% | 28.90 | 28.16 | 22.52% | 8.66 | 275.83 | 0 |
| M1 forced | 46.50% | 44.06% | 100.00% | 100.00% | 46.50% | 17.13 | 16.08 | 47.21% | 8.89 | 275.83 | 0 |
| Free motion | 0.00% | 0.00% | 0.00% | 0.00% | 28.42% | 30.80 | 29.99 | 3.27% | 9.67 | 275.78 | 0 |
| M1 budget | 35.00% | 33.29% | 67.50% | 74.69% | 39.92% | 24.39 | 23.04 | 26.86% | 8.60 | 276.26 | 0 |
| M1 matched | 34.33% | 32.93% | 66.00% | 73.12% | 39.67% | 24.87 | 23.81 | 26.34% | 8.57 | 276.25 | 0 |
| Rerank only | 25.75% | 24.85% | 52.50% | 59.44% | 34.75% | 29.15 | 28.20 | 23.66% | 8.77 | 276.27 | 0 |
| Rejection only | 25.08% | 25.09% | 65.50% | 63.75% | 39.17% | 23.68 | 22.54 | 36.42% | 9.14 | 276.27 | 0 |
| Selective | 21.17% | 23.01% | 59.00% | 58.19% | 37.00% | 24.76 | 23.67 | 37.48% | 9.34 | 276.27 | 0 |

## Family comparisons and paired uncertainty

Entries are selective minus matched M1. Negative hover and pose deltas favor selective. Intervals are percentile 95% paired bootstrap intervals over clean scenes, using 1,000 draws. Tip and mesh denominators contain only mutual successes.

| Evaluation | Family | Δ exact pp (95% CI) | Δ hover FP pp (95% CI) | Δ tip mm (95% CI) | Δ mesh mm (95% CI) | Paired poses |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original regression | all | -2.39 [-4.17, -0.56] | -2.50 [-5.17, +0.00] | +0.59 [-0.34, +1.41] | +0.76 [-0.17, +1.42] | 2,400 |
| Original regression | guitar | +0.00 [-2.83, +3.33] | +1.50 [-2.50, +6.00] | -0.57 [-2.21, +0.69] | -0.14 [-1.63, +1.04] | 800 |
| Original regression | keyboard | -2.67 [-5.67, +0.33] | -4.00 [-9.01, +0.00] | +0.53 [-0.94, +1.82] | +0.12 [-1.00, +1.53] | 800 |
| Original regression | buttons | -4.50 [-7.33, -1.67] | -5.00 [-10.00, -0.50] | +1.47 [+0.01, +3.45] | +1.93 [+0.36, +3.52] | 800 |
| Fresh seed 84271 | all | -2.56 [-4.17, -0.83] | -1.00 [-3.67, +1.33] | +0.08 [-0.65, +1.12] | +0.03 [-0.63, +0.80] | 2,400 |
| Fresh seed 84271 | guitar | +0.17 [-2.17, +2.50] | +2.00 [-1.50, +5.50] | -0.67 [-2.33, +0.26] | -0.85 [-2.06, +0.13] | 800 |
| Fresh seed 84271 | keyboard | -3.67 [-6.67, -0.33] | +0.00 [-4.00, +4.00] | -0.25 [-1.50, +1.45] | +0.09 [-1.48, +1.24] | 800 |
| Fresh seed 84271 | buttons | -4.17 [-7.00, -1.50] | -5.00 [-9.50, -0.99] | +1.77 [+0.30, +3.38] | +1.89 [+0.26, +3.62] | 800 |
| Guitar-only development → keys and buttons, regression | all | -11.33 [-14.08, -8.58] | -4.25 [-10.75, +1.50] | -0.96 [-2.26, +0.24] | -0.98 [-2.26, +0.70] | 1,600 |
| Guitar-only development → keys and buttons, regression | keyboard | -6.50 [-10.50, -2.50] | +2.50 [-5.50, +11.00] | -2.22 [-3.98, -0.00] | -1.43 [-3.70, +0.10] | 800 |
| Guitar-only development → keys and buttons, regression | buttons | -16.17 [-19.67, -12.33] | -11.00 [-21.00, -2.00] | -0.11 [-1.58, +1.28] | -0.02 [-1.84, +2.16] | 800 |
| Guitar-only development → keys and buttons, fresh | all | -13.17 [-16.42, -10.25] | -7.00 [-13.51, -0.24] | -0.11 [-1.47, +1.13] | -0.13 [-1.72, +1.44] | 1,600 |
| Guitar-only development → keys and buttons, fresh | keyboard | -10.00 [-14.50, -5.66] | -5.50 [-14.50, +3.00] | -1.20 [-3.07, +1.25] | -1.21 [-3.48, +1.05] | 800 |
| Guitar-only development → keys and buttons, fresh | buttons | -16.33 [-20.50, -12.50] | -8.50 [-17.50, +0.51] | +0.40 [-1.25, +2.31] | +0.55 [-1.56, +2.79] | 800 |

## Recovered contact and damaging false snap

These are selected synthetic regression examples. Digits use the benchmark's zero-based indices. Event and mesh readout can disagree because the event comes from the policy and the readout uses the nearest region to the final mesh.

| Scene | Reference | Method | Selected event | Mesh readout | Tip error mm |
| --- | --- | --- | --- | --- | ---: |
| `guitar-0489-0` | digit 2, string 2, fret 11 | Matched M1 | No contact | digit 0, string 1, fret 9 | 60.59 |
| `guitar-0489-0` | digit 2, string 2, fret 11 | Selective | digit 2, string 2, fret 11 | digit 2, string 2, fret 11 | 15.87 |
| `guitar-0419-0` | No contact | Free fit | No contact | digit 2, string 1, fret 10 | 21.67 |
| `guitar-0419-0` | No contact | Selective | digit 3, string 1, fret 9 | digit 3, string 1, fret 10 | 48.40 |

## Interpretation and team integration

- **Original regression.** High-noise exact accuracy was -7.66 percentage points against B1, the strongest simple baseline on that slice. The five-tip error fell 24.05% and whole-mesh error fell 25.14% relative to the starting hand. Extreme strain was 32.77% against 49.98% for forced M1. The 20% tip-error goal was met. The +5-point exact-contact goal and the matched-M1 family criterion were missed.
- **Fresh seed 84271.** High-noise exact accuracy was -12.47 percentage points against B1, the strongest simple baseline on that slice. The five-tip error fell 27.13% and whole-mesh error fell 28.50% relative to the starting hand. Extreme strain was 32.70% against 48.46% for forced M1. The 20% tip-error goal was met. The +5-point exact-contact goal and the matched-M1 family criterion were missed.
- **Transfer.** Training only on synthetic guitar scenes tests transfer to simulated keyboard and button geometry with shared hand templates and noise. It cannot establish transfer to real typing or piano.
- **Branch integration.** Agent 1’s typing runner, participant splits, report and prediction schema are present from `research/typing-motion`. The benchmark, piano and guitar-transfer work came from `research/contact-generalization`. Main’s multi-finger refinement and evaluator are also present. The shared legacy guitar benchmark adapter was updated to pass the new finger-to-segment mapping. The calibrated gate is experimental and does not change the real-photo optimizer’s decisions.
- **Agent 1 connection.** The refinement API accepts an optional aligned activation probability in [0, 1]. Agent 1’s key/time peak score describes an onset; this benchmark predicts a spatial contact state in a single frame. The external score was unused. Combining them requires an agreed alignment and calibration for contact state.
