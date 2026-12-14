# Does contact evidence improve measured 3D fingertip trajectories?

**A conservative correction helped all six validation typists when the input had moderate or large depth errors.** In the 6 mm perturbation condition it reduced mean per-typist median error at the pressing fingertip from **3.90 to 3.19 mm**. It kept the near-clean condition at **1.35 mm** versus **1.33 mm** with smoothing. These are measured human trajectories with simulated input corruption. A camera-based hand-estimator gain remains to be measured.

![Fingertip error and harmful corrections at three injected depth-error amplitudes](typing_pose.png)

## Setup

We used the published motion capture from *How We Type* as the held reference, with 5,248 letter onsets across six validation typists. The three lowest-numbered training IDs supplied marker statistics and detector supervision. We used the existing split from the [typing motion workstream](typing_motion.md) and left its six test typists sealed. The key log is independent of the motion trajectories. The executing digit is the dataset's positional attribution, so readout scores and the choice of active reference fingertip use a proxy label. Metric position errors compare against actual measured distal markers, in millimeters, without re-alignment. [Feit et al. paper](https://userinterfaces.aalto.fi/how-we-type/resources/HowWeType_CHI16.pdf) · [Zenodo release](https://zenodo.org/records/4047775)

- **Input errors.** Rotate the virtual viewing direction 35° from the keyboard normal. Add 1.25 mm per-axis orthographic image-plane jitter and correlated depth perturbations with nominal amplitude 0, 6 or 12 mm. The depth perturbation mixes shared drift and per-digit drift with Gaussian correlation scales of 22 and 7 samples at 60 Hz, respectively. Each participant has one fixed random draw reused across amplitudes. The injected amplitude describes the generator and differs from the resulting median position error. Real cameras introduce perspective, calibration error, intermittent detections and outages that this experiment does not represent.
- **Baseline and event detector.** Smooth the input without contact at a 60 Hz grid with a five-sample Gaussian. Train the existing temporal detector without absolute height using three participants and the 6 mm input error. Pick a fixed cutoff for 40% mean recall on their leave-one-person-out predictions. It uses fingertip trajectories and layout only during inference. Apply the same cutoff to every validation condition. The correction can use a ±200 ms window around a predicted event and inherits the detector's ±100 ms context. This is offline.
- **Geometric correction.** Estimate a robust marker height per digit relative to the key surface using development data. Intersect the observed viewing ray with that expected height at the predicted event. Downweight intersections far from the named key and clip proposed depth shifts to ±20 mm. Share consistent depth offsets over a temporal window, then allow a shorter correction for the detected digit. Every correction preserves the projection of the smoothed estimate in the virtual camera.
- **Decision to leave the depth unchanged.** Estimate clean marker-to-surface residual scatter from the three training people. Compare a point mass at zero depth bias with a Gaussian bias of 8 mm standard deviation using weighted event residuals. Use prior odds of 4:1 favoring zero bias, temper correlated event observations by 0.65, and multiply the shared and local updates by the resulting probability of nonzero bias. The Gaussian-only comparison uses the same correction and event evidence with the zero-bias alternative removed. The prior odds and width are fixed pilot choices. This model was added after examining the earlier validation comparison. Results on these six people remain exploratory.

## Results

Each typist contributes equally. Harm is an increase of more than 2 mm at the active marker compared with contact-free smoothing and uses all supported letter onsets as the denominator.

| Input depth-error amplitude | Method | Active tip median | Active tip 95th percentile | All fingertip markers median | Harmful onsets |
|---:|---|---:|---:|---:|---:|
| 0 mm | Smoothing | 1.33 mm | 2.65 mm | 0.88 mm | — |
| 0 mm | Gaussian-only correction | 1.77 mm | 5.04 mm | 1.13 mm | 12.8% |
| 0 mm | With zero-bias alternative | 1.35 mm | 2.94 mm | 0.92 mm | 2.1% |
| 6 mm | Smoothing | 3.90 mm | 10.95 mm | 3.83 mm | — |
| 6 mm | Gaussian-only correction | 2.87 mm | 9.79 mm | 3.40 mm | 6.7% |
| 6 mm | With zero-bias alternative | 3.19 mm | 10.12 mm | 3.57 mm | 1.5% |
| 12 mm | Smoothing | 7.44 mm | 21.57 mm | 7.41 mm | — |
| 12 mm | Gaussian-only correction | 5.08 mm | 20.70 mm | 6.66 mm | 6.0% |
| 12 mm | With zero-bias alternative | 5.70 mm | 21.14 mm | 6.90 mm | 1.5% |

At 6 mm, the conservative method reduced active-tip median error by 18.3%. Its mean paired change was −0.72 mm with a descriptive participant bootstrap interval of −0.86 to −0.57 mm. At 12 mm the reduction was 23.5%, with a paired change of −1.75 mm and interval −2.26 to −1.26 mm. In the near-clean condition the mean change was +0.02 mm with interval −0.01 to +0.05 mm. Intervals resample six people and are conditional on the trained models and corruption draws. The conservative prior limits damage and gives up some median gain and tail improvement on noisy inputs.

With oracle key events and the dataset's proxy digits, the geometry-based correction reached 2.59 mm at 6 mm and 2.69 mm at 12 mm. Rotating the proxy digit to the next finger on the same hand at the correct event and key produced 4.09 and 7.41 mm, respectively. This isolates the importance of contact assignment. At 6 mm, the frozen predicted events attained 78.4% precision and 38.1% recall at ±50 ms. Reading the closest finger and key from the refined 3D pose at the logged onset reached 64.4% joint agreement versus 63.2% after smoothing. This conditional readout uses the proxy digit for scoring and does not measure free-running event detection. Large-error tails and event coverage remain important gaps.

## What the next test must establish

Use one real video with synchronized motion capture to estimate camera-to-keyboard geometry on development frames only. Run two hand estimators and the same correction on independent frames. Check projected marker alignment and calibration noise before drawing any conclusions in millimeters. Measure per-digit error, recovery at the pressing finger, and error on accurate estimates that should be left alone. A [one-recording qualification pilot](typing_video_qualification.md) recovered the source video and fitted the static camera, but dynamic reprojection error remains too large for a fine-grained camera claim. Then freeze the method for the sealed typing split and an independent task. The [research direction](research_direction.md) puts this test ahead of claiming broad improvements to hand estimators.

## Reproduce

Use the SSD checkout's existing Python environment with pandas and requests. The subset downloader retrieves nine compressed motion files by their byte ranges and checks their ZIP CRCs. It also verifies the layout and key logs against Zenodo's checksums. It inventories sealed subjects via the central directory and does not read their recording data. The download transfers roughly 270 MB and caches the compact tracks outside Git.

```bash
env -u PYTHONPATH .venv/bin/python -B -m pip install pandas==2.3.0 requests
env -u PYTHONPATH .venv/bin/python -B scripts/run_typing_pose.py --prepare
env -u PYTHONPATH MPLBACKEND=Agg python3 -B scripts/plot_typing_pose.py
```

Omit `--prepare` when the compact tracks are already available. The plotting script uses Matplotlib. [Full metrics](typing_pose_metrics.json)
