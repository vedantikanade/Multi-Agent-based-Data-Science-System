---
name: model-and-evaluate
description: Build and critique leakage-safe binary classification experiments with a baseline, stratified split, pipelines, multiple metrics, and one final hold-out evaluation.
metadata:
  contract:
    test_fraction: 0.20
    cv_folds: 3
    selection_metric: average_precision
    seed: 42
---

# Model and evaluation

Reserve the stratified test set before exploratory model comparisons. Apply the split, folds, seed, and selection metric in frontmatter. Fit imputers, encoders, and scalers inside cross-validation pipelines on development data only. Compare a majority-class baseline and at least two candidate models using the same folds. Fit the selected pipeline on development data, evaluate the hold-out once, and do not tune after seeing hold-out results. Report precision, recall, F1, balanced accuracy, ROC AUC, average precision, and confusion matrix; say when any metric is undefined. A critic must verify split isolation and evidence before accepting the result.
