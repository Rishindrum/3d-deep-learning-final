# What does local piano video add?

A mask made from moving hand landmarks recovered most of the AP gain seen with key-local RGB. A published video transcription model reached 96.6% onset F1 on our original test excerpts. Together, these results favor using a strong external event detector while testing the contribution to 3D pose separately.

## RGB and moving silhouette controls

We reused the five development performer folds from the [local RGB experiment](pianovam_video.md). We sampled exactly the same frames and strips across key fronts and sides. On each frame we projected the released 21-point tracks into the sampled image. A filled convex hull per hand, dilated by five pixels at half input width, approximated the silhouette. We inspected one frame from each of three recordings. These approximations cover most of the visible hands in the sampled frames, including some background between fingers. At 1,023 of 1,387 activations, the mask covered over half the sampled key front.

We trained the same visual network separately for RGB outside the mask, RGB inside it, and a binary image of the moving mask alone. The masked RGB methods use only samples in the designated region for color and edge contrast and also record how much of each strip was sampled. The binary image records silhouette motion without RGB or direct observation of the key. All systems use landmark-filtered candidates, the same seven-frame window, the same onset supervision and the same fusion weight. The previous six methods reproduced their metrics exactly. Thresholds were selected with nested performer folds.

| Evidence added to ordered landmarks | Mean activation AP | False positives/min at 40% recall | Joint finger, key and time recall |
|---|---:|---:|---:|
| None | 7.91% | 1,556 | 35.07% |
| Original unmasked RGB | 9.80% | 1,311 | 35.33% |
| RGB outside the estimated hand mask | 9.84% | 1,337 | 37.09% |
| RGB inside the estimated hand mask | 9.74% | 1,384 | 36.80% |
| Binary moving hand mask | 9.18% | 1,342 | 36.40% |

Joint recall uses the nested operating threshold, so activation recall varies across methods. Mask-only recovered about two-thirds of the unmasked RGB AP gain and 87% of its matched-recall false alarm reduction. RGB outside the hand mask still sees shadows and imperfectly masked fingers. Its missing-pixel patterns also convey information about hand motion. RGB inside the hull includes some background. This gives evidence against attributing the original gain specifically to measured key travel. To test for an independent object cue, we need measured part trajectories or an intervention that preserves hand appearance while varying the object event.

## Strong published activation reference

We downloaded only the published MIDI predictions for the two [original PianoVAM test excerpts](pianovam_results.md) from [V2N](https://github.com/yonghyunk1m/V2N). We used the fixed predictions as released and scored them in the same windows at ±50 ms. The original archived model used PianoVAM v1.1 and both evaluated files are in its published test predictions. The attribution folds remained development-only. This is a two-excerpt regression check against v1.2, with no timing shift fitted to the test labels and no claim of performer disjointness for the external model beyond its published split.

| Method | Onset precision | Onset recall | Onset F1 | Correct finger, key and time recall |
|---|---:|---:|---:|---:|
| Previous landmark-only detector | 13.1% | 43.2% | 20.1% | 42.0% |
| V2N events + ordered landmark finger scorer | 98.6% | 94.7% | 96.6% | 89.3% |
| V2N events + geometric finger scorer | 98.6% | 94.7% | 96.6% | 90.3% |

V2N found 287 of 303 reference activations. The geometric reader recovered 271 of the 300 manually finger-labeled activations. It picks the most proximate landmark to each predicted key at the predicted frame, using the existing projected region score. The temporal classifier recovered 268. The external event score and hand scorer share no pose supervision. The archived MIDI gives no event probabilities, so the V2N comparison is at one operating point. V2N uses more visual context than the short landmark pilot. We make no equal-latency claim. This result makes V2N plus geometry a stronger piano baseline than trying to establish a benefit against our earlier activation model.

## Reproduction

Use the existing prepared PianoVAM track cache and the FFmpeg setup in the [local RGB experiment](pianovam_video.md). The masked runner reads full hand landmark streams for the eight development clips and caches just the tuples and sampled features under its output directory. The V2N runner needs `mido==1.3.3` to read MIDI.

```bash
env -u PYTHONPATH .venv/bin/python -B scripts/run_pianovam_video.py --attribute
env -u PYTHONPATH .venv/bin/python -B -m pip install mido==1.3.3
env -u PYTHONPATH .venv/bin/python -B scripts/run_v2n_reference.py
```

[Per-fold attribution metrics](pianovam_attribution_metrics.json) · [V2N reference metrics](pianovam_v2n_metrics.json) · [Research direction](research_direction.md)
