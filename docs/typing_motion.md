# Can fingertip motion identify a keypress?

**Recommendation — run a frozen transfer experiment.** Across six unseen validation typists, the ordered model achieved **78.88% mean key-and-time AP**. It beat the strongest simpler method, the single-frame classifier, by **32.83 percentage points** and won on **6/6** people. That clears the proposed 3-point and 4-person criteria. This experiment trained on typing. To test transfer, align the landmark definitions and geometry across domains, freeze the source model and cutoff, then compare it to destination-domain training. Keep the six test people sealed until that comparison is fixed.

**The cutoff needs work.** All five methods reached 40% recall during grouped training calibration. With that cutoff the ordered model reached only **23.07% recall** on validation. At a matched 40% recall on each validation curve, it produced 12.53 false positives per minute versus 46.19 for single, a 73% reduction. These interpolated rates describe rankings. They require access to labels and cannot be substituted for the observed operating point.

## Validation results

Each person contributes equally. AP, precision, recall and joint finger/key/time recall are percentages at ±50 ms. Timing is the mean of each person's median absolute error in ms on matches. The last column repeats AP at ±100 ms. FP/min at 40% is separate from FP/min at the training cutoff.

| Method | Cutoff | AP | Precision | Recall | FP/min | Timing | Joint | FP/min at 40% | AP ±100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest | -0.32247 | 37.50 | 54.83 | 31.24 | 56.22 | 25.56 | 31.22 | 70.44 | 73.23 |
| Down/up | 0.21762 | 15.69 | 23.70 | 29.11 | 285.12 | 34.19 | 28.43 | Unreachable | 46.82 |
| Single | 0.93049 | 46.05 | 67.85 | 28.67 | 28.83 | 23.22 | 28.63 | 46.19 | 73.92 |
| Ordered without height | 0.97291 | 76.78 | 87.52 | 43.10 | 12.03 | 17.03 | 42.99 | 11.23 | 84.86 |
| Ordered | 0.98072 | 78.88 | 90.36 | 23.07 | 5.49 | 19.56 | 23.05 | 12.53 | 89.28 |

Down/up could not reach 40% recall for 438454 or 535385. The table below shows all per-person APs, the paired ordered minus single difference in points and actual ordered recall at the training cutoff. Coverage counts letter onsets with at least one candidate for the correct key.

| Person | Minutes | Covered / events | Nearest | Down/up | Single | No height | Ordered | Δ AP | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 419655 | 5.22 | 879 / 880 | 31.81 | 21.15 | 31.41 | 78.94 | 83.01 | +51.61 | 3.98 |
| 431334 | 4.30 | 882 / 882 | 43.42 | 14.20 | 46.35 | 80.53 | 82.90 | +36.55 | 3.29 |
| 438454 | 4.14 | 886 / 889 | 19.75 | 5.46 | 32.14 | 52.62 | 43.89 | +11.75 | 20.36 |
| 497021 | 4.57 | 891 / 891 | 44.17 | 10.10 | 63.75 | 83.16 | 82.57 | +18.81 | 42.20 |
| 535385 | 6.79 | 883 / 883 | 43.24 | 8.70 | 46.42 | 86.18 | 92.47 | +46.05 | 49.26 |
| 549687 | 3.72 | 823 / 823 | 42.63 | 34.55 | 56.25 | 79.22 | 88.44 | +32.19 | 19.32 |

**What helped?** Motion explains most of the gain. Removing absolute height still gives 76.78% AP, 30.72 points above single. All methods share 5,244/5,248 candidate coverage (99.92%). Height adds only 2.10 points and wins on 4/6 people, while the model without height produces fewer false positives at matched recall. We treat it as a temporal ablation of equal capacity. If counted as the competing baseline, the gain would fall short of 3 points. Carry both versions into the transfer experiment.

**Uncertainty.** The paired 95% percentile bootstrap interval for ordered minus single is +21.64 to +43.81 AP points. For ordered minus no-height it spans −2.75 to +6.25. These are descriptive intervals from the 2.5th and 97.5th percentiles of the mean over all 46,656 ordered resamples of six participants with replacement. Six typists give limited evidence about new users.

**Two failure cases**

- For 431334, ordered AP was 82.90%, yet only 29 of 882 activations cleared the cutoff and matched. The model ranked events well but its scores rarely crossed the training threshold.
- For 438454, ordered produced 94 false positives, including 25 more than 100 ms from any letter onset. Widening tolerance raised AP from 43.89% to 66.56%. Timing explains some errors, while other detections lack a nearby in-scope event.

## Reproduce on CPU

Run from the repository root with curl. Tested on Python 3.12.1 with NumPy 2.2.6, pandas 2.3.0, SciPy 1.16.1 and PyTorch 2.7.1 (single CPU thread for Torch). The first command downloads about 982 MB if needed. Omit `--download` for offline runs once cached.

```sh
python3 scripts/run_typing_motion.py --smoke --download
python3 scripts/run_typing_motion.py --development --download
python3 -m unittest discover -s tests -p test_typing_motion.py
```

The smoke run trains and scores one epoch on 005307 in sample to check the pipeline. Only the development run estimates performance. The runner checks the release sizes and MD5s, streams one member at a time from local ZIPs and has no test evaluation mode. Under ignored `runs/typing/{smoke,development}/`, see `manifest.json` for filenames, splits, hashes and missing pairs, `audit.json` for support and clock checks, and `report.json` for folds, cutoffs, counts, paired AP and both tolerances. The final model parameters are in `weights.pt`.

Observations contain only relative grid times, ten distal XYZ tracks in mm and visibility. Inference also receives the fixed layout. Separate reference arrays store onset ms, A–Z index and proxy digit index (−1 if unknown). Only training and offline checks read references. Each local `predictions/<person>/<method>.jsonl` has one row per peak, ranked by decreasing score. Fields are `recording_id` (six digits plus `_01`), `time_ms` from the first motion sample, `hand` (L/R), `digit` (thumb 1 to little 5), `target_id` (physical A–Z) and `score`. No transcription is assembled. Keep recordings, references, predictions and weights out of Git.

## Split and measurement

IDs were zero-padded, sorted numerically from archive filenames and locked before scoring. Each person has one motion file and one v2 log. No missing pairs.

- **Train** 005307, 068349, 096115, 106194, 120778, 173269, 216367, 221357, 250694, 267678, 270221, 287951, 301816, 364976, 372392, 376930, 379044, 398591
- **Validation** 419655, 431334, 438454, 497021, 535385, 549687
- **Sealed** 554712, 760858, 823773, 851866, 915322, 934313. Only filenames were inventoried.

Use the sentence condition and case-fold ASCII letters to 26 unique centers. The full layout repeats the symbol 0 and has five groups of shared nonletter centers, including 1/exclam and minus/underscore. Exclude all nonletters. Read the tab header starting at uid, select `Hands_[LR]_[TIMRL]4_[xyz]`, convert meters to mm, and flag incomplete or all-zero triplets. Fit a plane by SVD, choose the sign toward 005307's hands and use A to L for the horizontal axis. The unit normal was (0.0015, 0.9942, −0.1073) and median nearest-center pitch was 19.0 mm.

On 005307, six spaced trajectories showed a dip near the log time. Across supported letter events, median proxy fingertip heights at −100, 0 and +100 ms were 16.5, 4.0 and 6.8 mm. Median in-plane distances to the key were 7.4, 5.2 and 5.0 mm. The log determines these diagnostic windows only.

**Clock check.** Both clocks are decimal Unix seconds. Compare each v2 onset to a same-symbol annotation within 8 ms, without reusing it. In training file 120778, embedded motion annotations end at 187.646 s of 277.725 s. All 882 annotations match within 4 ms, with 419 unpaired log entries (418 beyond the final annotation window). Distal tracks continued to move and the median nearest-marker distance at letter onsets was 6.17 mm both before and after that cutoff. Use the complete v2 log and no fitted delay. The runner checks pairing against available embedded annotations and records missing entries in both directions.

Across 24 recordings all 29,050 embedded events paired within 4 ms (median signed difference −2 ms per person). The 29,469 log entries include 8,566 nonletters. No entries fell outside the motion time spans. All ten marker triplets were present throughout the 1,795,600 native frames. Frame spacing was typically 4–5 ms. Four gaps exceeded 8 ms, one each in 379044 and 398591 and two in 535385 (largest 83.99 s). Including window boundaries, we excluded 678 training ticks (11.30 s) and 5,339 validation ticks (88.98 s). No letter onset fell outside supported intervals. All 15,655 training and 5,248 validation letters have finger labels.

## Models and scoring

- Resample at 60 Hz using the closest native sample within 4 ms. Require some visible digit at each of 13 consecutive ticks around the center. Exclude unsupported center ticks and references whose nearest tick lacks support. Every method uses every supported tick, including pauses. Each visible digit proposes its seven nearest letters in the plane. Coverage checks the union at the nearest onset tick. Uncovered supported events stay in the denominator.
- Nearest scores negative 3D distance to the center. Down/up uses the lower of the two endpoint heights minus center height, less half the center's in-plane distance. Missing endpoints give zero vertical displacement. Both use pitch units.
- The ordered MLP sees seven samples spaced 33⅓ ms apart spanning ±100 ms. Each sample has target-relative x, y, planar distance, signed height above the plane, normal velocity in pitches per 100 ms and visibility. Differences are centered with one-sided endpoints. Missing observations are zeroed. Single repeats the center with zero velocity. No-height zeros absolute height while retaining velocity. No clock, key identity, text, person, finger identity or event index enters the MLP.
- Training positives are the logged key and proxy digit at the nearest tick and its two neighbors. Skip ambiguous digit labels for that key. Keep all positives and sample negatives at 7% for the nearest key and 1.2% otherwise. Reuse identical rows (534,527 total, 46,963 positives) and initialization for all MLPs. Each has 42 inputs, ReLU layers of 32 and 16, and one logit. Train with AdamW (0.005 learning rate, 0.01 decay), positive weight 2, batches of 2,048, 10 epochs. Seed 5372 for Torch and 5372 plus zero-based training position for NumPy.
- Take the best digit per key (lower index wins ties), then local maxima within ±50 ms, earliest tied peak first. Rank by score, then time, key and digit. Within a recording greedily match the closest unmatched same-key log event within tolerance, earlier first on ties. Extra detections count as false positives. AP sums precision times recall increments at distinct scores. Each person gets equal weight.
- Hold out every third training person starting at positions 0, 1 and 2 in turn. Choose the highest per-method cutoff reaching 40% mean out-of-fold recall at ±50 ms. Refit on all 18 and reuse cutoffs at both tolerances. If unreachable, use the lowest observed score and flag it. Separately interpolate each validation person's cumulative false positives at 40% recall, divide by supported minutes and average. This curve comparison cannot set deployment thresholds.

## Source and limits

Anna Maria Feit, Daryl Weir and Antti Oulasvirta, [How We Type: Movement Strategies and Performance in Everyday Typing](https://userinterfaces.aalto.fi/how-we-type/resources/HowWeType_CHI16.pdf), CHI 2016, [DOI](https://doi.org/10.1145/2858036.2858233). [Zenodo release 4047775](https://zenodo.org/records/4047775) permits noncommercial research with attribution under the [release notes](https://zenodo.org/api/records/4047775/files/Readme.txt/content).

The authors processed the motion tracks, filled short gaps and filtered typing events. They assigned fingers using the nearest marker at the logged key and time, with video spot checks. Finger agreement is therefore a proxy. The independent activation reference is the key log, with nominal 40 ms sampling precision. Missing onsets can include held keys, filtered events or presses outside A–Z. A quiet interval cannot establish physical hover. These are offline activation results with 100 ms look-ahead. Physical contact duration, camera pose accuracy and cross-domain performance remain untested.
