# Can a short video window improve piano key-press detection?

On two held-out PianoVAM performers, the ordered window improved MIDI onset detection and recovery of the finger, key, and time. Precision remained low. The validation performance also favored the single-frame model, so the observed gains need replication across more performers before deciding how to use the model in 3D refinement.

## Protocol

The experiment uses PianoVAM v1.2 at revision `bf69587774aa67d034664eed8f27fde33d7943ac`. The inputs are released MediaPipe tracks and the four recorded keyboard corners. MIDI TSVs give key activation times and pitches. `Fingering_GT` supplies the performer’s anatomical hand and digit. Keystrokes are modeled as activation events. A non-activation interval can contain a resting or held finger, and the tracks have no independent metric 3D reference. [PianoVAM release and license](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1)

Seven recordings were used to train, one to select thresholds, and two to test. We excluded official training recording `2024-02-15_21-40-43` because its performer also appears in validation. Participants have disjoint assignments. The test recordings are `2024-02-17_21-44-37` and `2024-09-02_14-10-41`. Their scored clips contain 303 MIDI events, of which 300 have manual finger labels. Each scored clip covers the manual annotation span plus approximately half a second of context on each side.

The keyboard corners rectify the image to the width of 52 white keys. We use fixed white and black key widths and estimate the black key depth as 58% of the top-to-bottom keyboard span. In one frame from validation and one from each test recording, the projected landmarks aligned with visible fingertips, with the source stream `Left` overlaying the performer’s right hand. The loader swaps the two stream labels before building predictions.

The candidate set is the seven keys nearest each visible fingertip’s horizontal position in the center frame. The geometry baseline scores each pair by fingertip proximity. The learned methods train the same two-hidden-layer network using fingertip position, relative depth, distal joint offsets, visibility and key color. They differ only in how they present observations to the network. Single-frame repeats the center observation, the mean repeats an unordered average, and the ordered input preserves seven observations from frame −6 to +6 at 60 fps. All learned methods use the same examples, seed and 16-epoch schedule. The ordered window spans 200 ms and uses up to 100 ms of future context.

Training positives are the manual finger and MIDI key around onset, within one frame. If MIDI activates a key with no manual finger label in that neighborhood, candidate fingers for that activation are masked during training. The evaluation runs on dense windows without providing MIDI times, pitches or fingers to the predictors. At each frame it takes the best finger per key, finds local peaks within three frames, and ranks peaks by confidence. A prediction can match one unclaimed MIDI onset of the same pitch within three frames (50 ms). Thresholds maximize activation F1 on validation. The onset-conditioned metrics below evaluate the model scores at the reference frame and provide separate diagnostics for target and finger choice.

## Held-out results

![Precision-recall curves for the four methods](pianovam_precision_recall.png)

| Input | Activation AP | Precision | Recall | Activation F1 | Key, finger and time recall | Finger accuracy given key and onset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometry | 4.3% | 7.0% | 28.1% | 11.2% | 26.0% | 93.7% |
| Single frame | 5.8% | 7.2% | 27.7% | 11.4% | 27.0% | 95.7% |
| Window mean | 2.7% | 6.6% | 27.4% | 10.6% | 25.3% | 95.0% |
| Ordered window | **10.8%** | **13.1%** | **43.2%** | **20.1%** | **42.0%** | 93.7% |

Ordered vs single-frame activation AP was 13.1% vs 7.0% on the February recording and 9.4% vs 5.2% on the September recording. The ordered model matched 131 MIDI events and correctly attributed 126 of the 300 manually labeled events. Of 868 false positives, 598 occurred more than 50 ms from any key onset. At the exact reference frame, the ordered model’s top-ranked pair matched 28.3% of labeled events, compared with 19.7% for single-frame. Simultaneous notes compete in that top-one metric and are scored separately in the event-based metrics.

On the validation recording, AP was 12.6% for single-frame and 10.2% for the ordered window. A leave-one-performer-out check using only development data found ordered-window gains in three of five folds. Macro AP was 7.9% for the ordered window and 8.0% for single-frame. The held-out gains are exploratory. The high finger accuracy when given onset and key suggests that key activation is a sharper bottleneck than identifying the digit once the target is known. The next comparison should test whether direct visual evidence of key motion reduces false activations at matched recall, with a frozen evaluation split or more labeled performers.

## Reproduce

```bash
env -u PYTHONPATH .venv/bin/python -B scripts/run_pianovam.py
env -u PYTHONPATH .venv/bin/python -B scripts/run_pianovam.py --development-check
env -u PYTHONPATH .venv/bin/python -B -m unittest discover -s tests -v
```

The script fetches labels, keyboard metadata and landmarks from the pinned public release when compact tracks are absent. It caches those tracks and writes the split manifest, prediction files, learned weights and metrics in `runs/pianovam/`. The comparison runs on the released landmark tracks. I decoded three audit frames from the public videos to check the hand mapping. An optional local mirror can supply the same release paths plus a `files.json` inventory of filenames.
