# Held-out typing and contact cues from video and audio

## Frozen typing result

![Active fingertip error and finger/key agreement on six held-out typists](typing_holdout.png)

We froze the method and comparison in the [holdout protocol](typing_holdout_protocol.md) before preparing the six test participants. All six improved at 6 and 12 mm of simulated depth drift. The evaluation includes 5,202 letter onsets. The distal marker positions are real measurements and the estimator input errors are simulated. Finger labels are proximity-derived proxies. The same 3D readout at the logged press time evaluates each method.

| Independent drift | Method | Active tip median | 95th percentile | Harm over 2 mm | Finger and key |
|---|---|---:|---:|---:|---:|
| Near clean | Smoothing | 1.15 mm | 2.47 mm | — | 65.08% |
| Near clean | Per hand | 1.21 mm | 3.50 mm | 4.07% | 64.35% |
| 6 mm | Smoothing | 3.81 mm | 10.93 mm | — | 56.47% |
| 6 mm | Earlier conservative correction | 3.37 mm | 11.24 mm | 3.21% | 56.78% |
| 6 mm | Per hand | **3.14 mm** | **10.20 mm** | 3.29% | **57.92%** |
| 12 mm | Smoothing | 7.34 mm | 21.50 mm | — | 42.05% |
| 12 mm | Earlier conservative correction | 6.21 mm | 21.31 mm | 3.38% | 43.90% |
| 12 mm | Per hand | **5.47 mm** | **19.88 mm** | 2.89% | **45.88%** |

The 6 mm reduction was 0.67 mm with a paired participant bootstrap interval of 0.42–0.92 mm. The 12 mm reduction was 1.87 mm with an interval of 1.25–2.42 mm. Each of the six people contributes equally and the intervals condition on the frozen model and sampled corruptions. Per-hand pooling also improved both noisy conditions when the two hands shared the same drift, reaching 3.13 and 5.48 mm. Pooling across both hands reached 3.03 and 5.31 mm there, with more harmful corrections in both conditions. The near-clean harm rate is an important check to retain in future studies. [How We Type release](https://zenodo.org/records/4047775)

## Adaptive pooling on the earlier validation split

We tested an interpolation that favors the individual-hand estimate as its inferred correction diverges from the other hand's. The 3 mm transition width is a pilot choice. At 6 mm input drift the adaptive method got 2.96 mm when the hands shared a drift and 3.05 mm when they drifted independently. Those estimates landed between the two fixed methods in each condition. At 12 mm it reached 5.17 and 5.10 mm. It did not clearly outperform per-hand pooling under independent drift. The adaptive study uses only the earlier validation split and was kept out of the frozen evaluation.

## Real video and metric 3D

On participant 005307 we marked visible distal marker centers on six early fit frames and four later check frames. The later set includes two earlier audit frames and two newly marked ones. We fitted the camera and clock on early clicks with a robust loss and used 22 static key clicks as anchors. The initial camera uses the previous static fit. All compared clock fits see only the fit frames.

| Calibration | Later dynamic clicks, median | Later dynamic clicks, 95th percentile | Held static key centers, median |
|---|---:|---:|---:|
| Static camera and fitted offset | 7.90 px | 33.55 px | 1.32 px |
| Joint camera and fixed offset | **2.82 px** | 31.17 px | 3.40 px |
| Joint camera and affine clock | 3.48 px | 32.38 px | 3.27 px |

The fixed clock translates video capture time by +304 ms. It gives 2.82 px median error across 31 later marker clicks, while the tail includes possible marker association errors. This improves typical image registration on the clip. Independent metric accuracy at the millimeter scale still needs a reference with a better characterized error floor.

We ran MediaPipe Hand Landmarker on the registered video and accepted 1,023 of 1,080 sampled frames with two admissible perspective fits. The event detector and marker model were trained on the other two development participants. In the 20–35 s window the detector matched **2 of 56** eligible logged activations at ±50 ms, with 120 false positives. For a camera-specific variant, we estimate horizontal location for the event detector by intersecting the fingertip viewing ray with the expected marker height above the keyboard. We retain the original estimated vertical motion as a detection feature and start the pose correction from the same smoothed 3D track. This variant matched **16 of 56** eligible activations with 134 false positives. Pose scoring has a separate eligibility rule requiring a visible reference digit and a valid camera observation at onset.

| Camera pilot, 60 eligible pose onsets | Active tip median | Finger and key |
|---|---:|---:|
| Smoothed camera estimate | 53.33 mm | 9/60 |
| Automatic event correction | 52.49 mm | 10/60 |
| Automatic with keyboard-projected event features | **42.99 mm** | 10/60 |
| Corrected using the logged key, time and proxy digit | 35.68 mm | 15/60 |
| Smoothed estimate with scale fitted on an earlier clip window | 57.77 mm | 2/60 |
| Automatic correction on the scale-fitted estimate | 58.94 mm | 2/60 |

The early-window scale fit reduced median error across all scored hand markers from 79.74 to 52.36 mm, while worsening error at the active fingertip. Automatic correction preserved the smoothed projection. Projecting event features onto the keyboard lowered median active-tip error by 10.35 mm on this single recording. The 95th percentile still exceeds 125 mm, the finger/key readout gained one correct event, and the reference contains large projection outliers. A second synchronized capture and stronger camera estimator are needed to test whether this carries over to fine-grained 3D estimates.

## Real audio as uncertain guitar evidence

We analyzed the solo takes from GuitarSet using the mono microphone waveform and independent per-string labels derived from the hexaphonic pickup. We used 80 ms windows beginning 15 ms after a labeled onset and required a single annotated sounding note within the window. The benchmark covers frets 1–12. It measures pitch conditional on a known isolated note window. Chords and automatic onset detection require separate evaluation. [GuitarSet 1.1.0 recordings and annotations](https://zenodo.org/records/3371780)

On 5,918 eligible notes from three test players, the autocorrelation estimator rounded to the right MIDI pitch 88.8% of the time. A periodicity threshold selected on three different players reached 94.9% accuracy at 81.5% coverage. Even exact pitch leaves multiple playable locations for 90.8% of test notes within the modeled fretboard.

We drew real estimated pitches from those test players and paired them with **separately simulated poses at the same annotated pitch**, using one fresh simulation draw. The resulting 576 pairs test the effect of real acoustic errors on a controlled geometric comparison. Another 24 simulated cases had no matching audio at their pitch. This pairing supplies note identity only to the offline evaluation. The geometric ranker receives the estimated pitch and its confidence.

| Evidence given to the same ranker | Finger, string and fret | Active tip median | Harm over 2 mm |
|---|---:|---:|---:|
| Geometry | 38.4% | 17.65 mm | 22.0% |
| Hard filter on detected pitch | 78.6% | 12.73 mm | 10.6% |
| Soft pitch penalty | **79.9%** | **12.63 mm** | **9.7%** |
| Soft penalty only above the periodicity threshold | 74.1% | 13.28 mm | 10.1% |

The hard filter gives zero weight to incompatible pitches. The soft penalty is two log units per semitone capped at five, matching the previous pitch ablation. Lower-confidence pitch estimates can still contribute when geometry is available. The table does not measure generalization to synchronized real guitar pose and audio.

## Piano timing uncertainty

We kept the published V2N events and geometry baseline from the two [PianoVAM excerpts](pianovam_attribution.md). For each fixed event, we voted over neighboring frame predictions with a Gaussian weight of two frames and support of ±4 frames. We displaced the hand evidence relative to the fixed onset and scored the same 300 manually labeled finger events.

| Hand evidence offset | Single frame | Temporal vote |
|---|---:|---:|
| −4 frames | 87.0% | 88.0% |
| −2 frames | 89.0% | 89.0% |
| 0 frames | 90.3% | 90.3% |
| +2 frames | 89.7% | 90.3% |
| +4 frames | 89.3% | 89.7% |

This is a small robustness check for event-to-finger attribution. It uses video-derived landmarks and action labels. PianoVAM does not supply independent metric 3D fingertip positions.

## Reproduce

The commands assume prepared source media and pose tracks outside Git. The camera click coordinates are tracked in `configs/typing_camera_clicks.json`. The MediaPipe runner uses Hand Landmarker 0.10.32 and the local `hand_landmarker.task` model. The GuitarSet runner checks the upstream annotation and microphone archive MD5s. See the [machine-readable summary](heldout_and_sensor_metrics.json) for the split and methods.

```bash
python scripts/run_typing_pose.py --prepare --split test --independent-hands --records runs/heldout/source --output runs/heldout/independent.json
python scripts/run_typing_pose.py --split test --records runs/heldout/source --output runs/heldout/shared.json
python scripts/calibrate_typing_video.py
python scripts/infer_typing_video.py
python scripts/evaluate_typing_video.py
python scripts/run_guitar_audio.py
python scripts/run_v2n_reference.py --timing-study
MPLBACKEND=Agg python scripts/plot_typing_holdout.py
```
