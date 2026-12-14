# Research sprint · Which evidence makes a 3D correction worthwhile?

For the current workstreams on real-video validation and contact refinement, see the [future work handoff](future_work.md).

**This sprint tested whether seeing a target move helps recognize a real activation.** The [piano pilot](../pianovam_results.md) produced 868 false alarms, 598 more than 50 ms from any onset. The [synthetic study](../milestone_1_results.md) found better 3D poses when the solver always assumed contact, even though it misclassified every hover. We need an event detector and a way to handle its mistakes.

| Owner | First result to bring back | What we learn |
|---|---|---|
| Local team · PianoVAM | Per-performer comparison of landmarks, local video changes and their combination | Does observing a target reduce false alarms? |
| [Friend 1 · Typing](01_typing.md) | Press detection from real motion capture on six validation typists | How far can motion alone take us in another domain? |
| [Friend 2 · 3D refinement](02_refinement.md) | Pose error versus incorrect touches across three synthetic object families | When is a contact prediction strong enough to change the pose? |

The branches can start independently. No new personal footage is needed. The first round tests which parts are worth combining. None of the three experiments alone establishes improved 3D accuracy on real data.

## Completed local protocol

The local team completed the video comparison and tested RGB outside and inside the hand silhouette. A moving binary mask reproduced much of the gain. Use the published V2N events as the piano reference and coordinate the next milestone around independent 3D accuracy and robustness to wrong contact estimates. See the [results](../pianovam_attribution.md) and [research direction](../research_direction.md).

1. Work on the existing five performer-disjoint development folds in `scripts/run_pianovam.py`. Keep the two previously examined test performances for regression. Decode only the annotated PianoVAM windows with context. Verify frame timestamps, keyboard rectification and an overlay on training clips before scaling. Hold the candidate set, labels, time window, peak extraction and ±50 ms matching fixed.
2. Score key-local RGB changes along visible key edges and fronts relative to adjacent keys. Include visibility flags and a fallback when fingers cover the region. Compare landmark-only, video-only and fused scores. For video-only scoring, disclose any landmark-based candidate filtering or masking. Shift the video features to a neighboring key and shift them in time as negative controls. If either control preserves the gain, investigate global hand motion, illumination and timing shortcuts.
3. Compare mean per-performer activation AP, false positives per minute at 40% recall and correct finger/key/time recall. Pick operating thresholds within the training portion of each fold using grouped inner validation. Show actual recall at those thresholds. Use interpolated matched-recall comparisons only as descriptive curve measurements and flag unattainable recall. List every performer, missed candidates, covered key fronts and black versus white keys.
4. Pursue fusion if AP improves in at least four of five folds, macro false alarms per minute fall at least 20% at matched recall, and joint recall holds up. Require the true alignment to beat both controls. Otherwise prioritize motion or uncertainty according to the other two reports. Use these proposed thresholds to prioritize work. Report statistical uncertainty separately.

## Integration decision

- Exchange local prediction rows using the typing brief's schema. Piano targets use MIDI pitch IDs. Keep dataset-specific calibration, physical geometry and evaluation references separate. Compare effects within datasets. Do not pool activation scores with simulated physical contact labels.
- If motion helps, train one target-relative model using only common observed features, then freeze its weights before applying it across domains. Compare with training in the destination domain. Reserve the six unseen typists for one fixed evaluation. Record the mapping between motion markers and estimated landmarks. The two sensors have different error profiles.
- If selective refinement helps, first stress-test it with simulated activation errors, including confident wrong targets. A MIDI onset is a transition, while physical contact can persist. Define a separate contact-state model before using onset evidence to move a 3D fingertip.
- A paper claiming better real 3D reconstruction still needs an independent pose reference. A feasible next check is to mask or perturb the public typing markers and score recovery against the originals. Describe this as controlled trajectory recovery. For a camera-based claim, verify video synchronization, calibration and a consistent marker-to-hand mapping first. Freeze the method, check related work and reserve fresh evaluation data before making a generalization claim.

## Starting a workstream

Both agents should branch from `research/contact-generalization`. Use [typing motion](01_typing.md) or [selective refinement](02_refinement.md) as the assignment. For a fresh checkout, run

```bash
git clone --branch research/contact-generalization https://github.com/Rishindrum/3d-deep-learning-final.git
cd 3d-deep-learning-final
# Choose the branch name in the assigned brief.
git switch -c research/typing-motion  # or research/selective-refinement
```

The Python benchmark and tests are included on this branch. No separate patch is needed.
