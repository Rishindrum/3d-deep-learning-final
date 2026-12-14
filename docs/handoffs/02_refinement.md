# Agent 2 · When should a predicted touch change the 3D hand?

**Implement and test a method that separates choosing the finger and target from deciding whether to move the hand.** Work on branch `research/selective-refinement`. Return a runnable comparison, including negative results. This is a controlled synthetic experiment across strings, keys and buttons. It needs no new data or GPU.

## Starting point

Use [the shared repository](https://github.com/Rishindrum/3d-deep-learning-final) on `research/contact-generalization` as the starting point. Read `AGENTS.md`, `TEAM_HANDOFF.md`, `README.md` and `PRESENTATION_PLAN.md` first. Preserve the guitar pipeline, original outputs and existing benchmark. Use a separate clean working tree.

Use Python 3.12 in an isolated environment with NumPy, SciPy, CPU PyTorch, opencv-python-headless and Plotly. The reference versions were 2.2.6, 1.18.1, 2.7.1, 4.12.0.88 and 7.2.0 respectively. Run from the repository root with that environment activated.

```bash
python -B -m unittest discover -s tests -p test_generalization.py -v
python -B scripts/generate_benchmark.py --config configs/milestone_1.yaml
python -B scripts/run_benchmark.py --config configs/milestone_1.yaml --methods B1,B2,M1
```

Expect 600 development and 2,400 regression observations. Two corruptions of one clean scene always stay together. For a smoke run, copy the JSON-compatible config, set `per_family` to 40 and `output` to `runs/refinement_smoke`, then use that copy for both commands.

## The problem to solve

| Prior synthetic result | Correct finger and target on contacts | False contact on hovers | Median tip error |
|---|---:|---:|---:|
| B1 nearest in the image | 39.3% | 100% | 30.63 mm |
| M1 joint fit | 29.7% | 60.7% | 25.17 mm |
| M1 forced to pick a contact | 42.1% | 100% | 17.27 mm |

M1 rejected 452 of 1,800 true presses. Removing rejection recovers many good fits and falsely calls every hover a press. **Can we keep the pose benefit while rejecting implausible touches?** The existing test has already informed this question. Use it for regression only.

## First experiment

1. Read `handcontact/optimization.py`, `synthetic.py`, `evaluation.py` and `experiment.py`. Get an observation with `observe(row)`. Call `fit(obs)` once to obtain the finger/region pairs, energies, motion parameters and iteration count. The free-motion pair is `(-1, -1)`. Reuse the exact fits across methods. Reproduce M1, forced contact via `select(..., variant="forced")`, and free motion alone. Compare B1 and B2 on identical scenes.
2. Build a two-stage decision. Rank active candidates first. Start with lowest active energy, then try reranking with visible 2D fit, 3D distance and motion magnitude. Separately estimate the probability of any contact from the active versus free energy gap, gap between the two best active fits, required displacement, visibility and reprojection residual. Start with a regularized logistic model. A low score returns the free fit. A high score returns the chosen active fit. Preserve the original vertex order and return a `Prediction` with the chosen event and diagnostics. Expose a way to supply an optional external activation score for a later experiment. Leave it unused in this comparison.
3. Fit only on development scenes. Use five grouped folds by clean scene for out-of-fold threshold selection. Keep both corruptions in one fold. Compare with a sweep of M1's original free-motion penalty at the same development hover false-positive rate. Pick the highest joint accuracy at or below 60% hover false positives for each method and freeze settings. This budget approximates M1’s current behavior for comparison. Plot the full tradeoff including stricter hover limits. Ablate reranking alone, rejection alone and both together.
4. Inference receives only numerical observations. Sample IDs, order, meshes' source filenames, generation parameters, hidden transforms, labels, split and object-family IDs are prohibited features. The generator encodes the digit and hover schedule in scene indices. Check prediction invariance to renaming and reordering samples. Keep reference data exclusively in fitting supervision and scoring. Never use the guitar evaluation labels.
5. Run all frozen methods on the original regression set and then on a fresh draw with seed `84271`, same configuration otherwise, separate output directory and only its test rows. Do not recalibrate on the new draw. Report it separately. Repeat the development fit using only guitar scenes and evaluate the frozen model on keys and buttons. Shared hand templates and noise make this a simulation transfer check.

## What to report

Use the existing scorer. Count rejections and failures as misses on true contacts. Report exact finger plus region accuracy on all contacts and the existing high-noise slice, hover false positives, coverage, median absolute five-tip and whole-mesh errors without alignment, 95th percentile of maximum edge strain, reprojection, runtime and failure counts. Pair successful pose fits and show their denominator. Include per-family rows and 95% paired bootstrap intervals clustered by clean scene. Show one recovered contact and one damaging false snap. Separate the event chosen by the method from a consistent nearest-region readout of final vertices.

**Pilot decision.** Advance if joint accuracy beats the matched M1 threshold baseline with no higher realized hover false-positive rate and no worse median tip error in at least two families. Also report progress against the broader goal of +5 percentage points over the best simple baseline on hard contacts and 20% lower tip error than the starting hand, with preserved whole-hand accuracy and lower extreme strain. If the simple threshold sweep matches the method, state that clearly.

Put new work in `selective_refinement/`, `scripts/run_selective_refinement.py`, `tests/test_selective_refinement.py` and `docs/selective_refinement.md`. Include a single reproduction command, fixed config, environment, tests of the free and active paths and an aggregate results table. Keep caches, weights and per-scene predictions in ignored `runs/selective_refinement/`. Return only your added method, tests, runner, config and report. Exclude the supplied benchmark files from your change set.
