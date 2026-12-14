# Does video of the target help detect a key press?

**Keep local video as an experimental cue. Delay using it to move the 3D hand.** Adding key-local color and motion features to ordered landmarks raised mean activation average precision (AP) from 7.91% to 9.80%. Three of five performers improved. At 40% recall the mean false alarm rate fell 15.7%. The [sprint plan](handoffs/README.md) called for four wins and a 20% reduction. Joint finger, key and time recall changed by only +0.27 percentage points.

These are development results from 4.45 minutes of [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) video. The eight clips contain 1,387 MIDI activations and 1,350 manual finger assignments. We reserved both previously examined test recordings. See the [landmark experiment](pianovam_results.md) for dataset conventions and the [complete fold metrics](pianovam_video_metrics.json) for the measured values.

## How much does the added evidence help?

Each performer receives equal weight. Matched false positives per minute (FP/min) come from the held performer's precision-recall curve at 40% recall. The remaining operating metrics use a threshold picked without that performer. Actual recall can therefore differ from 40%.

| Activation score | AP | Matched FP/min | Precision | Recall | FP/min at learned threshold | Joint recall |
|---|---:|---:|---:|---:|---:|---:|
| Ordered landmarks | 7.91% | 1,556 | 10.59% | 43.90% | 1,821 | 35.07% |
| Local RGB | 4.91% | 2,878 | 5.57% | 42.98% | 3,445 | 33.68% |
| Landmarks + aligned RGB | **9.80%** | **1,311** | 10.97% | 44.92% | 1,756 | 35.33% |
| Landmarks + adjacent key RGB | 7.46% | 1,589 | 10.01% | 44.97% | 1,986 | 37.09% |
| Landmarks + RGB delayed 500 ms | 7.67% | 1,469 | 10.99% | 45.50% | 1,987 | 36.77% |
| Landmarks + RGB only with strong front edge | 8.89% | 1,366 | 11.73% | 44.88% | 1,774 | 35.68% |

RGB scores rank activations over the same landmark-filtered candidate keys. All methods use the landmark model's best finger at each candidate key and frame. Local RGB alone does not identify the digit. A false positive is an unmatched key peak. Several keys can fire at once. At the learned thresholds, fusion still produced about 29 false key predictions per second on average.

The aligned signal beat both shifted controls on AP and matched FP/min. Both controls recovered more joint labels at the learned thresholds. Threshold transfer was unstable. On performer 5, fusion recovered only 12.6% of key events against a 40% target. The same metric reached 66.9% on performer 1.

| Performer | MIDI events | Weak front | AP, hand → fused | Matched FP/min, hand → fused | Joint recall, hand → fused |
|---|---:|---:|---:|---:|---:|
| 1 | 157 | 91 | 10.17 → 15.10% | 1,858 → 1,231 | 54.0 → 52.7% |
| 2 (four clips) | 768 | 430 | 6.62 → 7.91% | 1,341 → 1,196 | 38.7 → 40.7% |
| 3 | 159 | 119 | 12.58 → 12.00% | 963 → 1,111 | 29.3 → 26.0% |
| 4 | 152 | 89 | 7.46 → 12.05% | 2,071 → 1,166 | 33.3 → 45.3% |
| 5 | 151 | 110 | 2.74 → 1.95% | 1,546 → 1,851 | 20.0 → 12.0% |

Across 10,000 paired bootstrap resamples of these five performers, the central 95% interval for fused minus landmark AP was −0.28 to +4.07 percentage points. Matched FP/min changed by −245 with interval −642 to +152. Joint recall changed by +0.27 points with interval −5.07 to +6.67. These describe variation among five observed folds with overlapping training data. They omit retraining variability and support no population-level conclusion.

## What did the video pick up?

Pooled counts below use the learned thresholds. The two breakdowns overlap.

| Reference group | Activations | Landmark matches | Fused matches |
|---|---:|---:|---:|
| Black keys | 627 | 268 | 295 |
| White keys | 760 | 346 | 346 |
| Weak front edge | 839 | 359 | 406 |
| Strong front edge | 548 | 255 | 235 |

The net gain of 27 matches came from black keys. Matches rose by 47 on weak edges and fell by 20 on strong edges. Contrast is only a proxy for visibility. Camera geometry, light, shadows and fingers can change it. Performers also play different mixes of keys. These counts cannot establish that the model measured physical key travel.

**Next check.** On training clips, separately mask hand pixels and measure motion at the rear and side of the key. Compare with a hand-only crop at the same latency and with the same candidates. If the hand-only control retains the benefit, prioritize a transferable motion model. Keep MIDI onset, sustained contact and physical hover distinct. Independent 3D references remain necessary to assess real pose correction.

## Protocol and reproduction

1. Use the existing five development folds. Fit models on four performers. Select each threshold from pooled predictions for those four people, each predicted by models trained on the other three. Use the highest score cutoff reaching 40% recall. All folds reached it internally. Evaluate the fifth performer once per method. Interpolate only the descriptive matched-recall rate, reporting missing values if unreachable.
2. Stream the selected source frames through FFmpeg. Check every presentation timestamp against its nominal 60 Hz index. The largest observed discrepancy in the printed timestamps was 0.0021 frames or less. This checks decoding alignment. Independent MIDI synchronization error can remain. Sample seven frames over ±100 ms using the supplied keyboard corners. Training overlays showed black fronts near 64.5% of keyboard depth. Keep the earlier 58% landmark geometry for exact baseline comparability.
3. At each key sample RGB near the front and both side edges. Use brightness, directional front contrast, peak and centroid positions, red minus blue, side statistics, temporal differences, relative brightness versus same-color neighbors and key color. Define a weak front as directional contrast below 50 on a 0–255 scale. No manual visibility labels are available.
4. Train the landmark network as before. Train a separate network of the same hidden sizes and schedule on unique candidate key/frame pairs. MIDI supervision allows ±1 frame. Sample 24 negatives per positive, weight positives by 8 and use seed 5372. During inference the models receive no event times, MIDI pitches or finger references. Use only the seven closest keys per visible digit. Within ±50 ms the candidate list missed 4 key events and 27 labeled finger/key pairs. All misses remain in the denominators.
5. Add half the RGB logit after adding log(3) for the effective training class ratio and clipping to ±4. This is a fixed scoring heuristic. Shift only this contribution to a neighboring same-color key or delay it by 30 frames for controls. Use zero contribution before the lag is available. The strong-edge variant uses only the landmark score on weak frames. Suppress peaks within three frames per key and match by confidence to one unclaimed same-key MIDI onset within three frames. Count a joint hit only when the assigned anatomical hand and digit also agree.

Use the Python environment from the [first piano study](pianovam_results.md) and FFmpeg with HTTPS support (tested with FFmpeg 4.3). Run the first command only if the compact PianoVAM tracks are missing.

```bash
env -u PYTHONPATH .venv/bin/python -B scripts/run_pianovam.py --development-check
env -u PYTHONPATH .venv/bin/python -B scripts/run_pianovam_video.py
env -u PYTHONPATH .venv/bin/python -B -m unittest discover -s tests -v
```

The video runner uses the pinned source revision. A local mirror can provide `metadata.json` and `Video/<recording_id>.mp4` via `--mirror`. Local `runs/pianovam_video/` contains compact arrays, audit overlays, metrics and compressed JSONL predictions for each fold and method. Each exported peak has a recording-relative millisecond timestamp, anatomical hand, digit (thumb 1 through little 5), MIDI target and ranking score. Apply the matching fold and method threshold from `metrics.json` to recover the operating predictions. Original videos, overlays and per-event data stay outside Git.
