# Entity-resolution evaluation audit (3 December 2026)

## Original problem and root cause

The previous fold verifier skipped ground-truth source IDs absent from `cv_splits_5fold.json`, allowing an incomplete split to report zero shared targets. The component builder used `list.pop(0)`, which rescans a growing list, and placed source and target IDs in one namespace; identical literal IDs across domains could incorrectly join unrelated components. The public README also presented a projected V7 GPU runtime as though it had been measured.

## Implementation

- The component builder uses a `deque`, separate source/target ID namespaces, and a local seeded random generator.
- The verifier now rejects missing and extra source assignments, duplicate ground-truth rows, invalid fold values, and targets shared across folds. It returns counts only after validating all rows.
- V7 runtime claims are labeled unmeasured in the public documentation. Earlier leaderboard and CPU values remain historical reported results, not newly reproduced measurements.

```mermaid
flowchart LR
  G[Ground-truth links] --> C[Namespaced connected components]
  C --> F[Seeded fold assignment]
  F --> V[Coverage and target-disjointness verification]
  V -->|Pass| E[Held-out evaluation]
  V -->|Fail| X[Stop and inspect split]
```

## Reproduce and measured results

Run `python3 -m unittest -v diagnostics.test_split_integrity` and `python3 src/metrics.py`. On this branch, two new split tests and five built-in metric cases passed. The synthetic tests cover same-literal source/target IDs, repeatable folds, missing and extra IDs, duplicate rows, invalid folds, and target leakage. For the original competition dataset, run `python3 diagnostics/verify_splits_leakage.py --splits dataset/train/cv_splits_5fold.json --ground-truth dataset/train/train_ground_truth.tsv`. That dataset is absent from this checkout, so no full-scale leakage count, blocking recall, F0.5, runtime, or GPU speedup was reproduced here.

## Limits and recruiter wording

Connected components prevent shared target IDs across folds. They do not prove that name, address, or business-family near-duplicates are absent across folds. A broader leakage audit is needed for model generalization claims. **Verified resume bullet:** “Hardened entity-resolution validation by making connected-component folds deterministic and fail-closed; added tests for missing assignments, duplicate records, cross-fold targets and ID-domain collisions.”
