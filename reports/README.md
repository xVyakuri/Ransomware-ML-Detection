    # Start here: understanding detection results

Experiment coverage: 31/31 expected runs.
Missing: none

## What was measured

Each sample is classified as ransomware or benign. Recall is the fraction of ransomware caught; false-positive rate (FPR) is the fraction of benign samples incorrectly flagged.

Thresholds were chosen on validation data. Test results measure performance on families absent from training. They do not measure detection speed or production alert volumes.

## Main comparison

Averages across available baseline split seeds; these are not pooled sample counts.

| Model | Ransomware caught (recall) | Benign falsely flagged (FPR) |
|---|---:|---:|
| Logistic Regression | 95.23% | 0.68% |
| Random Forest | 82.77% | 0.85% |
| K-means anomaly detector | 10.41% | 0.85% |
| File-write count rule | 2.05% | 0.62% |

Logistic Regression has the highest mean recall among the evaluated baseline models. This ranking applies to these runs only.

## Concrete counts for the reference split

| Model | Caught | Missed | False alarms | Correctly accepted benign |
|---|---:|---:|---:|---:|
| File-write count rule | 3 | 237 | 3 | 351 |
| K-means anomaly detector | 29 | 211 | 3 | 351 |
| Logistic Regression | 232 | 8 | 2 | 352 |
| Random Forest | 220 | 20 | 3 | 351 |

## How to read the experiments

- **Baseline:** compare different models on the same split.
- **Variability:** change the split seed to check dependence on which families are tested.
- **Holdout:** evaluate the fixed 8-family ransomware cohort; benign samples are reused from test.
- **without_*:** remove a feature table and retrain to see how performance changes.
- **without_sample_tokens:** remove sample-token presence features; aggregates retain their definitions.
- **unweighted:** remove Random Forest class balancing.

Ablation differences are initial evidence, not causal proof. Each model has its own validation threshold.

## Glossary and limitations

- **Precision:** fraction of flagged samples that are ransomware; depends on dataset prevalence.
- **ROC AUC:** score ranking across thresholds; it is not the recall at the selected threshold.
- **Threshold:** score cutoff for an alert. A validation FPR target does not guarantee the same test FPR.
- **Standard deviation:** variation across split seeds, not a confidence interval.
- **Timeliness:** unsupported because the dataset has no timestamps or event ordering.
- **Scope:** Windows sandbox samples, era skew, excluded failed runs, and collection artifacts limit generalization.

## Where to go next

- [Full report and experiment coverage](tables/report.md)
- [All cohort metrics (CSV)](metrics/summary.csv)
- [Seed variability (CSV)](tables/variability.csv)
- [ROC plot](figures/roc.png) and [precision–recall plot](figures/pr.png)
- `models/`: fitted models, preprocessing, configuration, and provenance; use for reproducibility.
- `predictions/`: individual sample scores and decisions; use to investigate errors.
- `metrics/<experiment>/seed<N>/<model>/`: curves and per-family/type holdout tables.

## Provenance

Each completed model records its resolved YAML configuration and input fingerprints. Use that snapshot to interpret a run rather than inferring its settings from today’s YAML.

Change settings in `config/config.yaml`. To regenerate explanations from saved metrics: `make report`. To retrain: `make experiments`, then `make evaluate` and `make report`.
