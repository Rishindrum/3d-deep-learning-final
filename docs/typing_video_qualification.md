# Typing video and motion-capture qualification

The public [How We Type release](https://zenodo.org/records/4047775) includes a reference camera recording for the same typing trials as its 3D marker tracks. I checked participant 005307, who was already in the development split. This is a one-recording engineering pilot. The dynamic alignment needs more work before these files can support a fine-grained camera accuracy claim.

| Check | Result |
|---|---|
| Archive and playback | Extracted only `005307_sentences.MP4` and verified the ZIP CRC. The decoded stream is 1280 × 720 at 30000/1001 playback fps with 28,425 frames. Video playback lasts 948.45 seconds and the motion capture lasts 237.05 seconds. A fourfold speed correction is consistent with the release's nominal 120 fps recording. |
| Static camera fit | Fit one focal length, one radial distortion coefficient and extrinsics using visible letter centers and distal markers on the early static pose. The principal point was fixed at the image center. Flipping the published Z axis for camera registration gave positive camera depths and an above-keyboard optical center. Held out four key centers and two static markers from the fit. Their median error was 1.28 px and the max was 1.48 px. |
| Dynamic synchronization | Chose a +292 ms offset on a separate early motion window (3.5–12 s in the corrected video clock) by comparing projected motion capture with MediaPipe fingertips. Fitting-window median fell from 16.4 to 9.0 px. The residual mixes detector localization error, time mismatch and camera error. |
| Independent dynamic check | Manually marked eight visible distal markers per frame at corrected video times of roughly 22 and 28 s. Applying the calibration and synchronization fixed on earlier frames yielded 10.6 and 13.5 px median errors. Some projections landed on an adjacent finger. These samples are too few to diagnose the relative contributions of synchronization, static calibration and marker labeling. |
| Camera estimate | MediaPipe Hand Landmarker 0.10.32 detected both hands and yielded admissible perspective fits on 1,031 of 1,080 sampled frames in the first 36 corrected seconds. The fit used model-predicted metric hand geometry and reprojection to its 2D landmarks. The estimator sees physical markers on the hands. |

## Oracle correction smoke check

Across 60 eligible onsets in a separate 20–35 s evaluation window, a conservative ray correction given the logged key and proxy digit reduced median active marker error from **49.28 to 31.96 mm** against the aligned motion track. Whole-track fingertip marker median changed from 74.19 to 64.69 mm. The correction preserved the projected points of the smoothed estimate. Baseline alignment error was large, the events were supplied by the scorer, and the independent dynamic alignment check was much weaker than the static check. These numbers show that the pipeline can connect a video model, physical layout and reference track. The result supports pipeline feasibility. Millimeter-scale camera accuracy and automatic contact inference still require separate validation. Calibrating each hand's metric scale from the early static pose made the dynamic baseline worse in this probe. A single static scale does not fix the model's changing fit over time.

## Next decision

The follow-up fits camera and clock jointly and tests automatic event correction on the camera estimates. [Camera follow-up](heldout_and_sensor_evidence.md#real-video-and-metric-3d)

Qualify multiple independently annotated motion frames before using camera results. Hold out dynamic marker clicks and compare a fixed offset with an affine clock fit on early development frames. Check identity swaps and verify that the median dynamic registration error is small relative to the pose improvement we want to measure. Then evaluate a stronger metric hand estimator against the same camera calibration and contact-aware refinement. The [typing pose study](typing_pose.md) is the measured-trajectory result available now.

The SSD checkout contains the probe scripts and intermediate results under ignored `runs/typing_pose/`. The source video and model weights remain local.
