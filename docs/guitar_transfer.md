# Transferring fingertip depth refinement to guitar

The same depth update can use a keyboard key or a guitar string as its contact target. Each candidate is a finger and a bounded part of the object. The update moves each affected hand vertex along its original camera ray toward the candidate, with a penalty for large moves. This preserves the projected pixels under the fitted camera. The model also scores a free-motion alternative and leaves the pose alone when confidence falls below the threshold.

| Component | Typing and piano | Guitar |
| --- | --- | --- |
| Contact geometry | A bounded key surface at the estimated pressing depth | A string segment between fret wires, ideally with the local deflection under load |
| Evidence of the action | Key travel or an event log provides a key ID and time | Audio provides a sounding pitch and time. One pitch often fits several string and fret pairs, and fretting can precede the sound. |
| Shared refinement | Score finger and target candidates, estimate depth along camera rays, and abstain on uncertain corrections | The same computation accepts string segments. The guitar candidate count and event ambiguity change the confidence distribution. |

## Controlled transfer

**Correction to the initial run.** The original alternating split in commit f206bc0 placed all 50 keyboard hover observations into calibration. The updated split keeps replicas together and balances the 20-scene digit and contact cycle across partitions. Training now has 24 hovers and calibration has 26. The selected threshold is 0.15 and the update is entirely local to the proposed finger. All results below use this corrected split. The original run reported 28.41 mm on guitar and 2/3 correct real-frame readouts.

We fit the ranker on 100 synthetic keyboard examples and chose its threshold and shared-versus-local motion fraction on 100 separate synthetic keyboard examples. We froze both before testing 800 cases each for keys, strings and buttons. Each family contains 300 contact scenes and 100 hover scenes, with two observations per scene. Both error conditions use the same held-out scenes. The mixed condition includes the original benchmark's depth, pose and object-placement errors. The depth-only condition uses exact image alignment by construction, so it tests the ambiguity the method can address most directly. Neither condition uses recorded guitar motion as 3D ground truth.

| Mixed corruptions | Median active-tip error before → after | Pose changes, all cases |
| --- | ---: | ---: |
| Keyboard | 32.77 → 26.30 mm | 86.5% |
| Guitar | 31.92 → 28.78 mm | 46.8% |
| Buttons | 30.28 → 22.88 mm | 80.9% |

On guitar, the 3.14 mm reduction in the mixed condition had a scene-bootstrap 95% interval of 1.55–4.27 mm. For depth-only guitar errors, the median fell from 14.25 to 12.31 mm, a 1.93 mm reduction with an interval of 1.16–3.80 mm. The estimated pose can improve even when the selected action is wrong, so we scored both outcomes.

| Guitar, mixed corruptions | Median active-tip error | Correct finger + string + fret proposal | Correct common 3D readout | False contact on hovers | Contact tips worsened by >2 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged pose + nearest projected finger and segment | 31.92 mm | 33.3% | 18.7% | 100% | 0.0% |
| Always refine toward the nearest projected pair | 20.46 mm | 33.3% | 22.0% | 100% | 2.0% |
| Always refine toward the learned pair | 18.86 mm | 36.2% | 24.8% | 100% | 2.3% |
| Refine selectively with the frozen keyboard gate | 28.78 mm | 20.2% | 21.3% | 42.0% | 0.3% |
| Refine using the known finger and segment | 10.97 mm | 100% | 37.0% | 0.0% | 2.5% |

The common 3D readout always selects the fingertip and segment with the smallest 3D gap, even in abstained cases. False contacts use the proposal, where the forced-contact controls return a pair for every hover. This explains how the selective method can improve the readout while losing proposal recall. A threshold learned on keys applies fewer corrections on strings. The categorical probabilities share mass across more candidates on guitar, where many nearby string segments can explain the same image. The results leave open how much of the coverage gap comes from the candidate count versus the geometries and errors themselves.

### Pitch as partial evidence

Among 600 activated guitar examples, 508 have more than one position compatible with the same pitch. For example, the first fret of the high E string and the sixth fret of the B string both sound F4 in standard tuning. The offline intervention supplies only the true activation and exact pitch, then lets the system choose the finger and position. The ±1 semitone control tests what happens when a hard pitch filter excludes the truth. [Standard tuning and fretboard pitch map](https://www.dafx.de/paper-archive/2014/dafx14_christian_kehling_automatic_tablature_trans.pdf#page=2)

| Guitar contacts with mixed corruptions | Correct finger + string + fret proposal | Median active-tip error | Contact tips worsened by >2 mm |
| --- | ---: | ---: | ---: |
| Known activation, ranked candidates | 36.2% | 27.06 mm | 0.5% |
| Known activation and exact pitch, nearest projected pair and full update | 81.3% | 13.73 mm | 1.8% |
| Known activation and exact pitch, ranked pair and probability-scaled update | 84.7% | 14.92 mm | 1.2% |
| Known activation, wrong pitch and hard filtering | 0.0% | 21.25 mm | 4.3% |

The closest projected pair already captures most of the benefit of supplying the pitch and has lower median depth error in the mixed condition. Ranking plus scaling has lower harm here. Since both the ranking and update strength differ, this comparison cannot attribute the trade-off to either one alone. The pitch conditions use a synthetic isolated note and known activation. They establish what partial evidence can do and motivate soft pitch likelihoods and calibrated timing for recordings.

## Existing guitar frames

We ran the frozen keyboard model on four tracked HaMeR frames and opened the visual reference labels after it produced all four predictions. Three frames have usable contact labels. They come from one recording and show the index finger on the high E string. The fourth frame has a tentative label and is kept out of the accuracy count.

The same automatic nearest-3D readout moves from 0/3 on the unchanged estimates to 1/3 after selective refinement. The original nearest-2D proposal already gets 3/3, and the nearest-3D readout given the reference finger gets 3/3 both before and after. All three examples preserve the fingertip pixels to numerical precision. The distance between the reference fingertip and the estimated segment decreases, but the photos supply no independent 3D fingertip positions. The largest per-edge relative mesh-length changes are 13–25% across the three selective refinements, a reason to add a bone-length or pose-model constraint before making a full-hand quality claim.

## Real-data qualification

- **MMIP** has a public catalogue with 12 guitar takes from one performer. The take listings include multiple video angles and separate Rokoko FBX and PhaseSpace C3D motion files. The 88-second take `Guitar_12_07_24_15_21_47` serves byte ranges for both motion files. Its C3D header declares 48 point channels with generic marker IDs and millimeter units. Its FBX header includes hand nodes. These files are enough to start inspecting the camera-to-instrument transform, clock alignment and which markers were placed on the guitar body. The glove pose, video calibration and per-finger uncertainty still need qualification for a fine-grained 3D benchmark. The catalogue's single guitar performer also limits evaluation of transfer to new people. [MMIP catalogue](https://mmip.cs.ucy.ac.cy/) · [Data paper](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.70025)
- **GuiFiR** provides a baseline for recognizing the contacting finger, string and fret from images. Check which real examples have independently annotated tablature before using them as held-out labels. [GuiFiR dataset](https://github.com/kmu-ee-ailab/guifir_dataset)
- **GuitarSet** contains audio with time-aligned string and fret annotations from a hexaphonic pickup. It can measure the pitch errors a soft likelihood should tolerate. [GuitarSet](https://zenodo.org/records/1422265)

The next release criterion for a guitar depth result is a clip with a known camera transform, aligned hand and instrument trajectories, and measurable fingertip uncertainty. On that clip, compare nearest projected contact, the frozen shared ranker and a soft audio likelihood at the same correction coverage. Compare the same fitted poses with and without a bone-length constraint. Hold out the final contact labels throughout. If the public recordings cannot measure fingertip depth at the expected scale, a short second-view capture can establish that measurement without building a large new dataset.

## Reproduce

```bash
python scripts/run_guitar_transfer.py
```

The runner writes per-case diagnostics under `runs/guitar_transfer/`. The [tracked summary](guitar_transfer_metrics.json) includes the frozen calibration, grouped bootstrap intervals, pitch controls and four photo checks. The real photos are never passed pitch or finger labels during inference.
