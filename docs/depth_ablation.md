# When should a contact change the estimated hand pose?

A hand can move along the viewing ray while its image stays fixed. We use nearby contact events to estimate that missing depth. On measured typing trajectories, pooling evidence separately for each hand improved active fingertip accuracy for all six validation participants at both 6 and 12 mm of simulated depth noise. The improvement also showed up in a downstream task, identifying the finger and key from the corrected pose at the logged press time.

![Active fingertip error when both hands drift together or separately](depth_ablation.png)

## What changed

The detector uses motion and layout to propose a press. A candidate supplies a key surface, estimated digit and time. Intersecting the viewing ray with the expected marker height above the key gives a depth correction. Nearby presses can agree on a shared depth error. The new estimator pools these shifts over time, allows zero correction, and attributes the remaining discrepancy locally to each finger. The **per-hand** version allows the two hands to drift separately.

We used the [original typing protocol](typing_pose.md), including training on three typists, six validation typists, 5,248 letter onsets and the same jitter and depth draws. In the added stress test, the right hand receives an independent draw of the shared drift process. Left-hand drift, digit perturbations and image jitter stay paired. The inputs are corrupted motion-capture tracks. All automatic corrections use predicted events. The logged key and proxy digit enter scoring. Agreement is measured by the same nearest-3D finger and key readout at the logged time in every row. The dataset assigns fingers using marker proximity, so the digit labels are proxies. Each participant contributes equally.

| Independent drift | Method | Active tip median | 95th percentile | Worse by >2 mm | Finger + key |
|---|---|---:|---:|---:|---:|
| Near clean | Smoothing | 1.33 mm | 2.65 mm | — | 71.66% |
| Near clean | Per hand | 1.36 mm | 2.97 mm | 2.34% | 71.20% |
| 6 mm | Smoothing | 3.91 mm | 11.35 mm | — | 61.01% |
| 6 mm | Earlier conservative correction | 3.29 mm | 10.77 mm | 2.19% | 62.54% |
| 6 mm | Per hand | **3.01 mm** | **9.18 mm** | 1.58% | **64.70%** |
| 12 mm | Smoothing | 7.46 mm | 22.28 mm | — | 45.01% |
| 12 mm | Earlier conservative correction | 5.85 mm | 22.09 mm | 3.00% | 47.91% |
| 12 mm | Per hand | **5.10 mm** | **20.69 mm** | 2.24% | **50.82%** |

Per-hand pooling reduced the mean of individual active-tip medians by 0.90 mm at 6 mm and 2.37 mm at 12 mm. Paired participant-bootstrap 95% intervals for those reductions are 0.72–1.06 and 1.83–3.01 mm. These descriptive intervals condition on six validation people, the fitted detector and the sampled errors. The 12 mm tail still exceeds 20 mm. Near-clean estimates get slightly worse.

## Which parts help?

| Ablation at 6 mm | Shared drift median | Harm | Independent drift median | Harm |
|---|---:|---:|---:|---:|
| Earlier conservative correction | 3.19 mm | 1.47% | 3.29 mm | 2.19% |
| Widen the pooling kernel | 3.01 mm | 2.03% | 3.26 mm | 4.23% |
| Also include weaker events at full weight | 2.80 mm | 3.83% | 3.07 mm | 5.45% |
| Reduce weak-event weight to one quarter | 2.91 mm | 1.75% | 3.17 mm | 3.54% |
| Also pool each hand separately | 3.03 mm | 1.57% | 3.01 mm | 1.58% |

The wider Gaussian changes its standard deviation from 5 to 12 frames at 60 Hz. Its finite support is ±29 frames, plus the detector's ±6 frames of context. This is offline. Two thresholds chosen on out-of-fold training predictions target 40% and 70% recall. The extra events between these thresholds are the weaker events. The 0.25 weight is a pilot choice. More evidence can lower median error while increasing the frequency of harmful corrections. Pooling both hands works best for median error when the simulator gives them the same drift. Separate pooling is a useful default when each hand could have its own depth error.

A separate diagnostic supplied the logged key and time to every selector. At 6 mm shared drift, picking the lowest visible fingertip agreed with the proxy digit 65.6% of the time. Nearest projected position reached 98.9%, adding a relative-height penalty reached 99.1%, and nearest 3D position reached 99.4%. The label construction favors the latter. Accurate event timing and key identity leave little room for gains in this particular finger-selection check.

## Transfer to synthetic strings, keys and buttons

We used the corrected [keyboard-only calibration](guitar_transfer.md) on two fresh simulation draws. Each object family has 1,600 test examples with two replicas each of 600 active scenes and 200 hovers. Each method receives the same budget of 800 corrections per family across active and hover examples, selected by its own priority score. Errors are evaluated across **all** active examples, including skipped poses. This offline ranking measures performance at a matched budget. A fixed threshold is tested separately.

The new rule assigns less probability to a proposed contact if another fingertip would sit below the target plane. The log penalty is one unit per 10 mm of height above the lowest fingertip. Across all possible contacts, the weighted median of proposed ray shifts estimates shared depth. The priority score estimates the reduction in absolute depth error under these hypotheses, including a zero shift for free motion. Plausible strings can disagree on the note while agreeing on a depth correction.

| Mixed simulated errors, 50% budget | Guitar | Keyboard | Buttons |
|---|---:|---:|---:|
| Initial active fingertip median | 32.56 mm | 33.60 mm | 31.89 mm |
| Nearest in image, prioritize large shifts | 21.52 mm | 22.33 mm | 20.51 mm |
| Lowest fingertip, prioritize large shifts | 17.79 mm | 19.22 mm | 18.04 mm |
| Expected gain without relative height | 18.94 mm | 18.99 mm | 17.28 mm |
| Relative height, prioritize most confident pair | 17.05 mm | 17.72 mm | 14.72 mm |
| Relative height, prioritize large median shifts | 17.67 mm | 19.49 mm | 18.16 mm |
| Relative height and expected gain | **16.34 mm** | **13.87 mm** | **13.12 mm** |

On guitar, the estimated median advantage over the lowest-finger control was 1.45 mm, with a scene-bootstrap interval of 0.28–3.20 mm conditional on the selected budgets. The advantage over prioritizing the most confident pair was inconclusive. The simple lowest-finger control gave **better** common 3D action readout (28.6% versus 26.8%), less harm (0.3% versus 1.9%) and lower median mean mesh error (15.43 versus 16.20 mm). The generator places the active fingertip at the lowest support point by construction. A real guitarist can wrap fingers around the neck or have a finger outside the playing surface. This limits what we can infer about guitar from the simulation.

- **Abstention matters.** Forcing the 50% budget on near-clean guitar inputs worsened 19.5% of active tips by more than 2 mm. Requiring over 5 mm of estimated gain reduced that to 2.5%. It still worsened mean tip error by more than 2 mm on 32.3% of near-clean hovers. On mixed inputs the fixed rule corrected only 437 of 1,600 poses and reached 21.15 mm. On all four real photos it abstained. The original all-finger readout therefore stayed at 0/3 eligible photos. These photos provide no independent depth reference.
- **Pitch uncertainty matters.** In 1,200 synthetic single-note cases we gave the geometric ranker a pitch cue and applied a full, shared median correction. A soft penalty of two log units per semitone capped at five retained 84.0% correct finger, string and fret proposals on exact pitches versus 84.7% for hard filtering. Shifting the cue one semitone gave 39.4% versus 0% and reduced harmful corrections from 17.75% to 10.17%. This intervention uses supplied pitch and known activation. An audio detector would add timing and transcription errors.

## Decision for the next study

The frozen evaluation on the six originally sealed typists is now available with the camera, guitar audio and piano follow-up. [Held-out and sensor results](heldout_and_sensor_evidence.md)

Use the per-hand weighted rule as the primary automatic method and the earlier conservative rule, full-weight option and shared estimate as controls. Keep near-clean inputs and report tail error, action agreement and harm together. These are exploratory validation results after method development. The six sealed typing participants remain available for one frozen evaluation. For a camera-estimator claim, first resolve the [dynamic registration discrepancy](typing_video_qualification.md) and measure reference uncertainty on independent frames. For guitar, model the finite neck footprint and test whether real audio can support correct actions at matched coverage.

## Reproduce

Use the [typing setup](typing_pose.md#reproduce) to prepare the nine local tracks. The simulation reads the tracked corrected keyboard weights. The final command uses Matplotlib to write the figure and [aggregate results](depth_ablation_metrics.json).

```bash
python scripts/run_guitar_transfer.py
python scripts/run_depth_ablation.py --output runs/depth_final
python scripts/run_typing_support.py --output runs/depth_final/typing.json
python scripts/run_typing_pose.py --output runs/depth_final/shared.json
python scripts/run_typing_pose.py --independent-hands --output runs/depth_final/independent.json
MPLBACKEND=Agg python3 scripts/plot_depth_ablation.py
```
