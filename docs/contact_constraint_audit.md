# How much does a correct contact help the 3D pose?

In simulation, supplying the correct digit and target reduced median active fingertip error from **30.34 to 4.44 mm** on the 409 contact examples where both were in the candidate list. Giving the right target to the wrong finger made active-tip error more than 2 mm worse on **22.3%** of eligible examples. A false press on a hover worsened mean five-tip error by more than 2 mm on **22.9%**. Large gains and significant errors can coexist because the contact surface provides a strong depth constraint.

## Controlled comparison

We drew 576 synthetic test observations from the original generator with a fresh seed, 42661. They include 432 contacts and 144 hovers across strings, keyboard keys and buttons. Every condition uses the same perturbed observations, contact-free alternative and batched candidate fits. The reference hand remains out of the optimizer. The scorer selects the fitted solution for the oracle or deliberately corrupted instruction afterward. Ground-truth instructions in this audit are diagnostic interventions.

- The **correct** condition uses the true digit and region when they occur in the shortlist. This excludes 23 of 432 contacts.
- The **wrong target** retains the true digit and selects the nearest other region center among its fitted candidates. The **wrong digit** retains the true region and selects the other digit with the lowest fit energy. Both are conditional on a correct candidate and an eligible decoy.
- The **false press** on a hover selects the lowest-energy active fit. There is no active reference finger on a hover, so the metric averages all five fingertips.
- Harm is a paired absolute error increase of more than 2 mm relative to the contact-free fit. This is a descriptive threshold in simulation. A real threshold should use the measured alignment and reference accuracy.

| Supplied instruction | Eligible | Median error, free → constrained | 95th percentile of paired error change | Harm > 2 mm |
|---|---:|---:|---:|---:|
| Correct finger and target | 409 | 30.34 → 4.44 mm | −1.16 mm | 1.2% |
| Correct finger, close wrong target | 409 | 30.34 → 11.70 mm | +5.17 mm | 9.5% |
| Wrong finger, correct target | 355 | 29.55 → 19.38 mm | +17.40 mm | 22.3% |
| False press on a hover, all five tips | 144 | 29.12 → 19.70 mm | +15.30 mm | 22.9% |

With the correct instruction, median active-tip error was 5.51 mm for guitar, 4.52 mm for keyboard and 3.69 mm for buttons. Across all 576 observations, the contact-free fit alone changed median five-tip error from 31.76 to 30.92 mm. The simulator uses substantial camera-depth corruption and the same shape templates as our earlier study. Even a wrong nearby constraint often improves median error under this model. The damaging tail and the wrong interaction still matter. These values measure headroom under the specified simulator and candidate list. They do not predict the effect size on real video.

The next experiment should qualify a real camera-to-reference alignment and measure the same oracle ceiling. If the correct event produces a measurable benefit on real data, evaluate a gate at matched coverage using actual and corrupted event predictions. Compare tail error as well as median error.

```bash
env -u PYTHONPATH .venv/bin/python -B scripts/audit_contact_constraints.py
```

The runner writes per-sample diagnostics under `runs/contact_constraint_audit/`. [Aggregate metrics](contact_constraint_audit_metrics.json) · [Research direction](research_direction.md)
