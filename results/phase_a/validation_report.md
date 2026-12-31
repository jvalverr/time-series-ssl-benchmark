# Phase A — Validation Findings

**Dataset:** UCI HAR | **Metric:** macro-F1 | **Split:** participant-disjoint

> Validation-only results. The original held-out test was not evaluated.

| Labeled fraction | Method | Mean macro-F1 | SD | Seeds |
|---:|---|---:|---:|---:|
| 1% | feature_logreg | 0.8214 | 0.0255 | 3 |
| 1% | random_linear_probe | 0.1787 | 0.0506 | 3 |
| 1% | ssl_finetune | 0.8359 | 0.0405 | 3 |
| 1% | ssl_linear_probe | 0.3751 | 0.2204 | 3 |
| 1% | supervised_cnn | 0.8887 | 0.0694 | 3 |
| 10% | feature_logreg | 0.9045 | 0.0168 | 3 |
| 10% | random_linear_probe | 0.2698 | 0.0892 | 3 |
| 10% | ssl_finetune | 0.9858 | 0.0021 | 3 |
| 10% | ssl_linear_probe | 0.9146 | 0.0076 | 3 |
| 10% | supervised_cnn | 0.9867 | 0.0024 | 3 |
| 100% | feature_logreg | 0.8926 | 0.0000 | 3 |
| 100% | random_linear_probe | 0.8692 | 0.0203 | 3 |
| 100% | ssl_finetune | 0.9878 | 0.0010 | 3 |
| 100% | ssl_linear_probe | 0.9642 | 0.0116 | 3 |
| 100% | supervised_cnn | 0.9858 | 0.0024 | 3 |

## Paired validation differences

| Fraction | Comparison | Mean delta macro-F1 | Paired seeds |
|---:|---|---:|---:|
| 1% | ssl_finetune minus supervised_cnn | -0.0527 | 3 |
| 1% | ssl_linear_probe minus random_linear_probe | +0.1964 | 3 |
| 10% | ssl_finetune minus supervised_cnn | -0.0009 | 3 |
| 10% | ssl_linear_probe minus random_linear_probe | +0.6448 | 3 |
| 100% | ssl_finetune minus supervised_cnn | +0.0020 | 3 |
| 100% | ssl_linear_probe minus random_linear_probe | +0.0950 | 3 |

## Interpretation

Compare matched seeds and identical labeled subsets. Mean scores alone do not establish statistical significance.
Inspect augmentations, participant composition and the difference between frozen probes and full fine-tuning.

## Limitations

- The test split is sealed until a pre-registered final evaluation.
- Training-time and compute overhead are not incorporated into model selection in Stage 1.
- Overlapping windows may create related instances and false negatives during contrastive training.
- Validation participant count and training budgets limit generalizability.

Results were generated programmatically; avoid editing numerical values by hand.
