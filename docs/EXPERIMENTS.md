# MLRan Stress Tests

## Experimental Stress Tests (`src/exp/`)
Here, we run 5 different stress tests to verify whether or not the ransomware anomaly detector's results are still precise. Each one has its own module, its own `make` method, and its own table generated inside of `results/tables/`.
| Test | Question | Module | Make | Output |
| ---- | -------- | ------ | ---- | ------ |
| Generalization | Does it catch ransomware familities it has never seen? | `exp_generalization.py` | `make exp-generalization` | `generalization*.csv` |
| Data/Features | Which feature table does the model depend on? | `exp_ablation.py` | `make exp-ablation` | `ablation.csv` |
| Model/Decision | Does our Random Forest Model's Class Weighting matter? | `exp_class_weight.py` | `make exp-class-weight` | `class_weight.csv` |
| Timeliness | How early is ransomware caught in a run? | `exp_timeliness.py` | `make exp-timeliness` | `timeliness.csv` and figures |
| Variability | How much do results depend on the training/validation/testing split? | `exp_veriability.py` | `make exp-variability` | `variability_*.csv` |

Do note that `make experiments` and `make reproduce` runs through all 5 experimental stress tests via `src/exp/run_all.py`. All targets accept `CONFIG=...` and `OUTPUT_DIR=...` like the rest of the MakeFile. `make data` has to have already been ran in order for these stress tests to occur.

## Structure of these Stress Tests
All of these tests share a basic outline and only the arguments of `train.run` differ.
1) When training the model with these tests, `src/train.run(seed, names, tables, sample_tokens, balanced, experiment)` trains 1 model per name and stores it under `results/models/(the experiment)/seed(number)/(specific model)/`. A run that is already complete with the same code, data, and configuration is reused, so rerunning a test only trains what is missing. The validation threshold is selected by `src/thresholds.select_threshold` in every run: the lowest score cutoff whose empirical FPR on benign validation samples is at most `threshold.target_fpr` (1%). Any malicious violation score will never influence it.
2) When evaluating the model, `src/evaluate.run()` scores every completed run and writes to `results/metrics/summary.csv` (one row per run and cohort). The holdout cohort holds ransomware only and its FPR reuses the benign `test` samples.
3) When summarizing, `src/exp/summaries.py` reads `summary.csv` and writes the comparison table for the test. Each builder returns an empty array if the runs it compares do not exist, so `make report` accounts for any subset of tests. (`make_report.py` calls `summaries.run()`).

## Types of Stress Tests

### Generalization (`exp_generalization.py`)
Eight whole families are held out of training and validation. `src/make_holdout.py` draws them once with `holdout.seed` from pure-ransomware groups (a group that shares a binary or is a near-duplicate of another family moves as one unit) until there are exactly `holdout.families` families spanning at least `holdout.minimum_types` of the four types, and `src/make_splits.py` removes them before every split seed. The test trains every configured model at the reference seed and evaluates each on the ordinary test cohort and the holdout. Both cohorts contain only families absent from training.

Outputs: `generalization.csv` (every metric, per model and cohort), `generalization_by_family.csv` and `generalization_by_type.csv` (holdout recall per family and per type, from `results/metrics/baseline/seed<N>/<model>/holdout_*.csv`).

### Data/Features (`exp_ablation.py`)
Retrains `experiments.ablation_model` once per feature table with that table removed (`tables=[all but one]`), plus once without the <SAMPLE> sample-token presence features. Split seed, model, hyperparameters and threshold rule are identical to the baseline; the baseline for the same model is trained first if missing. Aggregates are dropped together with their table (`features.aggregate_table`).

Output: ablation.csv with recall, FPR, precision and ROC AUC per cohort and the change versus the baseline (`delta_*`). A large drop means the model leaned on that table. Treat it as initial evidence, not causal proof: features overlap.

### Model/Decision (`exp_class_weight.py`)
Trains Random Forest with `class_weight` as configured (baseline) and with `class_weight=None` (`unweighted`, `balanced=False`). Everything else, including the validation threshold rule, is the same, so threshold-level differences come from the weights alone. 

Output: `class_weight.csv` with metrics per cohort and the selected threshold and its validation FPR. If you set `models.rf.class_weight` to null in the config, both runs are identical.

### Timeliness (`exp_timeliness.py`, `src/build_prefixes.py`)
Measures the recall-versus-delay trade-off: score each execution after seeing only the first 10/25/50/100% of its events (`timeliness.prefixes`).

MLRan cannot run this test. Its features are presence flags with no event order or timestamps. With no events file configured, the test writes `results/tables/timeliness.md` saying "unsupported" and exits successfully (the same limitation the report states). The machinery is complete and runs as soon as an ordered events file is supplied.

Events file (Parquet; path in timeliness.events, relative to the project root):

| Column | Type	| Meaning |
| ------ | ---- | ------- |
| sample_id | int | execution, as in samples.parquet|
| order	| int | position within the execution; unique per sample |
| col | int | column of X.npz/feature_catalog.parquet that the event switches on |
| time | float, optional | seconds since start; adds a seconds-based delay |

How it works:
- `build_prefixes.prefix_events` keeps the first `ceil(p * n)` events (at least one) of each execution, so prefixes are nested and 100% equals the full presence matrix. `prefix_matrix` turns that into a presence matrix for exactly the samples of one split, so every prefix of one execution stays in that execution's split.
- `exp_timeliness.make_score_fn` rebuilds the trained model's feature vector from a prefix matrix: presence columns via the col stored in the model's feature table, aggregates by re-running `features.build` on the prefix matrix. The trained baseline model is reused; no retraining.
- `exp_timeliness.sweep` scores the test and holdout executions per prefix with two thresholds: `full_run` (the threshold validated on complete runs, as a deployed model would have) and `prefix_validation` (re-selected on validation prefixes with the same FPR rule).
- Delay is reported for the ransomware samples as median fraction of events, median event count and (with time) median seconds observed.

Outputs: `timeliness.csv`, `figures/timeliness.{png,pdf}` (recall and FPR versus percent of the execution observed). `make prefixes` validates the events file and prints what each prefix sees.

### Variability (`exp_variability.py`)
Repeats every configured model on each seed in `splits.seeds` (five by default). Each seed re-draws the grouped 70/15/15 split with whole groups (families, shared binaries, near-duplicates) moving together; the holdout is fixed. 

Outputs: `variability_by_seed.csv` and `variability_summary.csv` (mean/std/min/max per model and cohort). The standard deviation describes split variability, not a confidence interval.

## If we need to add a new stress test
1) Add the new `train.run(...)` variants (a new `experiment=` name) to `src/exp/run_all.py` under a new only key.
2) Add a builder to `src/exp/summaries.py` (`return []` when runs are missing).
3) Add `src/exp/exp_<name>.py` (`run()`: train, `evaluate()`, summarise) and a `make exp-<name>` target.

## Testing
`tests/test_experiments.py` and `tests/test_prefix_integrity.py` run on the synthetic mini dataset in `tests/conftest.py` and on small synthetic frames, never on MLRan. They cover: prefix size/nesting/validation, split integrity of prefixes, the timeliness sweep, the end-to-end claim that a 100% prefix reproduces a trained model's saved test/holdout recall for all four models, summary tables, run_all dispatch and configuration validation. Run make test.