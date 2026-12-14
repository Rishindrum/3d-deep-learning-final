# Future work on fine-grained hand reconstruction

**Research question.** Can the geometry and state of a familiar object improve the 3D hand pose from one camera enough to recover which finger acted on which target? Typing supplies a first test with independent motion capture. Guitar tests whether the same approach handles thin targets and multiple positions for one pitch. Piano adds rapid and overlapping presses.

Start from `research/contact-generalization`. Read [the project instructions](../../AGENTS.md), [team handoff](../../TEAM_HANDOFF.md), [README](../../README.md) and [presentation plan](../../PRESENTATION_PLAN.md). The two assignments below can start in parallel.

| Owner | Branch | First deliverable |
|---|---|---|
| Friend 1 | `research/typing-video-validation` | Qualify one additional synchronized typing recording and reproduce the same pose comparison there. |
| Friend 2 | `research/contact-confidence-transfer` | Compare confidence-based refinement against object geometry alone, then run that comparison on the guitar data. |

```bash
git clone --branch research/contact-generalization https://github.com/Rishindrum/3d-deep-learning-final.git
cd 3d-deep-learning-final
# Each friend runs the command for their own assignment.
git switch -c research/typing-video-validation
# git switch -c research/contact-confidence-transfer
```

## Starting evidence

On typing participant `005307`, the median magnitude of baseline fingertip error along the camera ray was 49.87 mm, versus 4.90 mm perpendicular to it. The 60 eligible letter presses come from one development clip, scored against synchronized distal markers and logged keys. The dataset attributes the finger by proximity, so finger labels are proxies. The camera's held-out dynamic check has 2.82 px median and 31.17 px at the 95th percentile. Report that calibration uncertainty with the 3D results. [Camera and earlier results](../heldout_and_sensor_evidence.md#real-video-and-metric-3d)

| Method | Active tip median | Active tip 95th percentile | Finger and key at logged onset | Worsened by over 2 mm vs. same scale without contacts |
|---|---:|---:|---:|---:|
| Smoothed MediaPipe | 53.33 mm | 145.69 mm | 9/60 | — |
| Earlier contact correction on MediaPipe | 42.99 mm | 125.90 mm | 10/60 | — |
| Per-hand scale with a fixed 20 mm height | 10.92 mm | 24.15 mm | **24/60** | — |
| Fixed height plus contact correction | 8.33 mm | 23.57 mm | 22/60 | 19/60 |
| Per-hand scale with learned digit heights | 10.09 mm | 24.71 mm | 18/60 | — |
| Learned heights plus contact correction | **8.07 mm** | 25.18 mm | 23/60 | 18/60 |

For each hand and frame, the baseline solves for the scale about the camera center that would put each visible tip at the assumed height above the keyboard plane. It applies the median positive scale to all tips on that hand. This preserves image projections and within-frame shape proportions. The learned heights are medians over visible training markers from two other typists. With contacts enabled, the same automatic detections drive the existing per-hand correction. This contact step lowered median error while increasing whole-track marker median error from 12.98 to 14.81 mm for the learned-height baseline. Continuous event detection still had 134 false positives for 16 matched presses within ±50 ms. Finger-and-key accuracy in the table assumes the known event time.

The earlier six-person typing result uses measured motion with simulated input drift. The real guitar result is three labeled single-note images from one recording with no metric 3D reference. Both are useful regression tests while the team builds an independent real-video evaluation. [Frozen typing result](../heldout_and_sensor_evidence.md#frozen-typing-result) · [Guitar comparisons](../guitar_demo.md#what-changes)

### Reproduce the typing pilot

The evaluator accepts cached inputs and writes an aggregate JSON. For a fresh run, use Python 3.12 with NumPy, SciPy, PyTorch, Requests and OpenCV. Install MediaPipe 0.10.32 and obtain its [Hand Landmarker model](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) if generating the pose cache. Put the model at `runs/typing_pose/hand_landmarker.task`. Get `005307_sentences.MP4` from the public [How We Type release](https://zenodo.org/records/4047775) and save it under `data/how_we_type/`. Extract the selected member from `Reference video.zip` if you already have the archive. The archive is about 29 GB, so prefer ranged extraction or a teammate's permitted local copy of the member when disk or bandwidth is limited. [Video input checks](../typing_video_qualification.md)

```bash
# Prepare the development motion tracks and key layout if they are missing.
python scripts/run_typing_pose.py --prepare --split validation
# Run these two commands if the camera and pose caches are missing.
python scripts/calibrate_typing_video.py
python scripts/infer_typing_video.py
python scripts/evaluate_typing_video.py --height-audit
```

The audit writes `runs/remaining/camera/height_audit.json`. With caches elsewhere, pass `--data`, `--records`, `--calibration` and `--estimates`. Keep source recordings, model weights, per-event outputs and caches outside Git.

## Friend 1 · Validate object-aware depth on real video

**First task.** Reproduce the table above, then qualify one different recording from How We Type with a matching video, motion stream and key log. Reuse the public data before planning any capture. Record clip coverage, exact frame rate and playback speed, camera viewpoint, lag and missing tracks. Keep the participant out of any training used to score that recording.

1. Fit camera and clock on designated early frames using static key geometry and visible motion markers. Independently mark later frames that cover both hands, quick movements and occlusion. Record median and tail reprojection error and flag possible digit swaps. Freeze eligibility and synchronization before evaluating the pose methods. If registration uncertainty is comparable to the candidate gain, report the qualification result and diagnose the error before increasing the sample.
2. Score smoothed MediaPipe, fixed-height scale, learned-height scale and each height model with automatic contacts. Use identical frames and the same geometric readout for every pose. Include a nearest-target reader using only the 2D observations and a contact-free temporal baseline. Use logged key, digit proxy and time only for scoring and a clearly labeled oracle diagnostic.
3. On development data, compare framewise scale against a temporally smoothed scale and a fixed hand-shape fit with variable depth. Measure variation in distances within each hand as well as active fingertip, all-tip and tail errors. Test whether the same object geometry helps HaMeR when its dependencies are available.
4. Freeze inputs, fit and scoring before adding a fresh participant group. Return per-person and paired aggregate results, calibration diagnostics, exclusions and a rerun command. Include participant-level uncertainty once there are enough independent recordings to estimate it. Compare changes to both median error and finger/key accuracy.

## Friend 2 · Make contact correction selective and test guitar transfer

**First task.** Change how we use uncertain contacts and test whether it adds anything to the fixed-height baseline. Start from the automatic predictions in [the typing video evaluator](../../scripts/evaluate_typing_video.py) and the [controlled geometry audit](../contact_constraint_audit.md). Reuse the [candidate and depth solver](../../handcontact/ray_refinement.py) where it applies. Use the existing development split for tuning. Start with synthetic tests plus the cached typing pilot so this work can proceed while the new recording is being qualified.

1. Keep several plausible finger and target candidates and include a no-correction option. Start with a simple confidence threshold, then try candidate score margins, image alignment, compatibility with the object and agreement with nearby frames. Choose thresholds on development data. Compare against always applying the correction, a single best candidate and a correct-contact oracle. Match correction coverage when comparing selective methods.
2. Measure active-tip error, all-tip error, 95th percentile, and the fraction of presses worsened by more than 2 mm relative to the same no-contact initialization. Report precision, recall and false positives per minute for event detection, and the common finger/target readout at known times for pose evaluation. Include near-clean poses, confident wrong targets, hovers, occlusion, time shifts and perturbed object registration. Use the established synthetic benchmark for known 3D and contact state.
3. Transfer the same candidate scoring and correction interface to guitar using the registered string segments in `outputs/hamer/`. Compare registered HaMeR, the original optimizer, the projection-preserving scale baseline and the new method. Use the same contact readout for all poses and keep independent labels out of optimization. The single-note labels support finger/string/fret comparison. Distances to the estimated string plane remain diagnostics. For multi-contact work, independently label visible finger/string/fret assignments on the eight existing chord frames and flag ambiguous contacts. [Guitar inputs and baseline](../guitar_demo.md)
4. Return a runnable comparison and one case where the method correctly declined to change a pose. Advance the contact model if it improves the simple geometry baseline on independent data at a comparable harm rate and maintains or improves finger/target accuracy. Pitch evidence can help rule out guitar candidates. Begin with the existing audio ablation and use synchronized pose and audio for any real audiovisual claim. [Guitar audio evidence](../heldout_and_sensor_evidence.md#real-audio-as-uncertain-guitar-evidence)

## Follow-on experiments for the paper

- **Temporal contact states.** Model approach, press, hold and release over a short window. Compare against the same estimator and window with smoothing alone. Check whether temporal evidence reduces flicker, missed contacts and false snaps at occlusions.
- **Anatomical constraints.** Fit a consistent hand shape and bounded articulation, with contact at the fingertip pad and collision against validated surfaces. Track reprojection, hand dimensions and inactive-finger error alongside active fingertip accuracy. Start with an isolated comparison before combining it with temporal inference.
- **Piano transfer.** Use video and MIDI for event and finger attribution. Start with the published transcription baseline used in our PianoVAM work. Require calibrated independent 3D for a pose claim. Investigate public releases with aligned motion capture before arranging a small dedicated capture. [Piano timing and attribution](../pianovam_attribution.md) · [Dataset options](../research_direction.md#dataset-decisions-and-ownership)
- **Cross-estimator and object comparison.** Freeze the shared correction and apply it using MediaPipe and HaMeR, with geometry and event adapters for each task. Report effects by estimator and by object. A strong paper result would beat object geometry alone on real 3D while improving finger/target readout and avoiding harmful updates on already accurate poses.

Return a branch, a short result table, exact reproduction commands, split and calibration details, and a representative failure. Use supported and excluded counts for every comparison. Keep each workstream's code and results in its own files so both branches can merge independently.
