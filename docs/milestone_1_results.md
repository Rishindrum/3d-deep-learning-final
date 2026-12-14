# Can a better 3D fit recover the correct touch?

**Keep joint registration for pose recovery and investigate temporal evidence for contact selection.** In this controlled experiment, joint refinement reduced median fingertip error by 17.8%. It also missed 173 more finger-target pairs than the simple image-space baseline. This misses both continuation targets of 20% lower tip error and a five-point gain on hard contacts.

[Protocol and reproduction commands](research_plan.md) · [Configuration](../configs/milestone_1.yaml)

## Synthetic results

Each test set contains 600 contacts and 200 hovers per object family. The main comparison pools 2,400 observations of 1,200 clean scenes across guitar, keys and buttons. Each pair of corruptions stays in one split. The measurements below use the same development-calibrated settings for every family.

![Comparison of synthetic contact accuracy, false positives and 3D tip errors](milestone_1_performance.png)

| Method | Finger + target on contacts | All states | Contact F1 | False touch on hovers | Tips (mm) | Hand (mm) | CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 nearest 3D | 21.2% | 15.9% | .857 | 100% | 30.63 | 29.66 | .05 |
| B1 nearest 2D | **39.3%** | 29.5% | .857 | 100% | 30.63 | 29.66 | .12 |
| B2 3D with rejection | 15.3% | 24.1% | .716 | **49.7%** | 30.63 | 29.66 | .04 |
| B3 direct projection | 21.2% | 15.9% | .857 | 100% | 29.72 | 29.66 | .05 |
| M1 joint refinement | 29.7% | **32.1%** | .768 | 60.7% | **25.17** | **23.40** | 67.51 |

A correct contact requires the right finger and region. Rejections count as misses on true contacts. All-state accuracy also rewards correct hovers. Binary F1 ignores location, so always declaring contact scores .857 in this 75%-positive sample. Pose columns are medians across trials of mean absolute 3D errors over the five tips or 778 vertices, with no post-alignment. Timing is median per-sample prediction time during parallel CPU execution, excluding data loading, scoring and oracle runs.

**Paired effects.** M1 improved 232 of B1's mistakes and lost 405 B1 successes. Across 1,800 contacts, the accuracy difference was −9.61 percentage points (95% interval −12.33 to −6.78). On 1,241 difficult contacts it was −9.99 points (−13.41 to −6.57). Median tip error changed by −5.46 mm (−6.93 to −4.55) and hand error by −6.26 mm (−7.53 to −4.61). Intervals use 1,000 paired bootstrap draws clustered by clean configuration. They describe the simulated distribution, with shapes reused across groups.

| Synthetic family | B1 correct | M1 correct | M1 forced contact | Initial → M1 tip error |
| --- | ---: | ---: | ---: | ---: |
| Guitar | 189/600 | 145/600 | 211/600 | 30.39 → 23.90 mm |
| Keyboard | 203/600 | 183/600 | 260/600 | 30.50 → 24.50 mm |
| Buttons | 315/600 | 206/600 | 287/600 | 30.83 → 26.07 mm |

**Guitar-only baseline.** The existing B4 solver got 163/600 synthetic contacts correct, with 46 iteration-limit failures across 800 attempts. Its median tip error on successful fits was 27.41 mm. Failures count as incorrect predictions, and pose metrics omit failed fits. B4 excludes the thumb even though synthetic cases include it. The median maximum absolute edge strain was 16.4% for B4 and 9.2% for M1 on guitar. M1 fits a global scale that also contributes to edge-length changes.

**Transfer.** Calibrating on 200 guitar development samples alone selected a free-motion penalty of 1.10 versus 2.35 on 600 mixed development samples. On keys and buttons, contact accuracy fell from 389/1,200 to 332/1,200. Guitar-only calibration trailed B1 by 15.5 points (95% interval −19.1 to −12.0), with a 47.5% hover false-positive rate and 28.35 mm median tip error. The target geometries were held out of calibration. The hand templates and noise process were shared.

## Where the errors come from

![Clean object-plane views with a successful string and button assignment and a missed key](milestone_1_examples.png)

These examples show object-plane projections of the actual active finger. Teal marks the correct region and red marks the wrong selection. The middle example recovers the finger and misses the key. The string example shows that a correct segment can still permit a large error along its length.

| Variant | Finger + target | False touch on hovers | Tips (mm) | Hand (mm) |
| --- | ---: | ---: | ---: | ---: |
| Full model | 29.7% | 60.7% | 25.17 | 23.40 |
| Local only | 18.8% | 42.0% | 30.36 | 29.44 |
| Global only | 26.9% | 51.2% | 27.02 | 25.95 |
| Fixed scale | 29.4% | 60.8% | 25.23 | 23.52 |
| No image evidence | 18.4% | 69.7% | 27.20 | 25.72 |
| Single contact candidate | 17.7% | 54.0% | 27.43 | 26.33 |
| No collision | 29.4% | 61.2% | 24.47 | 23.14 |
| Force one contact | 42.1% | 100% | 17.27 | 15.80 |

- **Contact rejection loses useful candidates.** Of 1,800 true presses, M1 rejected 452, selected a wrong pair on 814 and correctly identified 534. Forcing the best active candidate recovered another 224 correct pairs. It beat B1 by 2.83 percentage points (95% interval +0.22 to +5.50) on contacts while misclassifying all 600 hovers. The fixed penalty couples a binary touch decision to the cost of correcting pose.
- **Finger identity matters.** Supplying the correct digit and requiring an active choice raised M1 target accuracy to 68.9%, close to B1's 68.2%. With the active digit masked, M1 achieved 20.4% joint accuracy. B1 cannot choose an invisible tip. These diagnostics motivate testing motion around contact onset.
- **Scale alone explains little of the gain.** Global correction helped and fixing scale changed tip error by just 0.06 mm. Removing collision slightly improved tip accuracy but increased median maximum penetration from 0.13 to 0.31 mm. The optimizer checks a sparse set of points, so the full mesh can still intersect a solid.
- **Confidence needs work.** With temperature 5, the true state appeared in M1's top three on 59.9% of all trials. Ten-bin expected calibration error was .168. Only 29/2,400 predictions reached .80 confidence, with 21 correct. The shortlist omitted the truth on 16/600 development cases. M1 reached none of its three global parameter bounds on the test set.

Ablations share the frozen decision thresholds. They measure removal of each component at this operating point. The no-image variant removes projected candidates and the pixel loss together.

## Real guitar reproduction

The four stills come from one video. Each row uses the index fingertip for the gap measurement, independent of which finger a method selected. String and fret are shown as S and F.

| Frame | Initial gap | B4 gap | M1 gap | B4 predicted | M1 predicted | B4 max strain |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Pilot | 11.05 mm | 0.14 mm | 7.90 mm | Index S2 F2 | Thumb S1 F2 | 12.4% |
| 11 | 31.74 mm | 0.34 mm | 0.25 mm | Index S1 F1 | Index S1 F1 | 19.4% |
| 12 | 23.64 mm | 0.07 mm | 0.13 mm | Index S1 F3 | Index S1 F3 | 16.0% |
| 13 | 46.18 mm | 0.13 mm | 45.55 mm | Index S1 F2 | No contact | 47.0% |

On the three eligible visual labels, B1 and B4 each got 3/3 and M1 got 2/3. The original reference-finger protocol gives the registered hand 3/3. Automatic nearest-3D selection including the thumb chose the thumb on all three. The pilot contact is tentative, all image marks are approximate and absolute depth has no independent validation. Geometric gaps therefore measure fit to the modeled guitar. The real-frame scores are debugging observations.

![Index-finger gap under hand scale, hand depth and object translation perturbations](milestone_1_sensitivity.png)

The sweep includes camera focal length, hand scale and depth, object translation, local tip displacement, and contact, pixel and displacement residual scales. Of 348 trials, five B4 fits hit the iteration limit. Frame 11 failed at −5 mm depth and both ±5% focal changes, frame 12 at −20 mm tip shift, and frame 13 at 95% scale. Each plotted point uses successful fits only. In 32 depth trials M1 chose the index 17 times, the thumb three times and free motion 12 times. The results depend on registration quality.

## Next experiment

Test whether a short video window helps distinguish activation from a near miss while preserving the correct digit. Start with PianoVAM's manually annotated notes, evaluate finger and key identity at held-out MIDI events, and compare a single image against surrounding frames on the same recording split. Score activation timing separately and include windows without note onsets. A held or resting finger may still touch a key during such a window. Physical hover evaluation requires its own verified labels. Reserve a fresh test set for any method designed from these findings.
