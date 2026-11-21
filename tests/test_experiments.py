"""Stress-test plumbing: prefixes, timeliness sweep, summaries, dispatch and configuration.

Everything here runs on the synthetic mini-MLRan fixture or on small synthetic frames, never on
the real dataset.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import yaml

from src import configuration
from src.build_prefixes import PrefixError, prefix_events, prefix_matrix, prepare_events
from src.configuration import CONFIG


def make_events(ids, n_cols=40, seed=0, with_time=True) -> pd.DataFrame:
    """Random executions: each sample sees 5-30 distinct columns in a random order."""
    rng = np.random.default_rng(seed)
    rows = []
    for sid in ids:
        cols = rng.permutation(n_cols)[: int(rng.integers(5, 31))]
        rows += [(int(sid), o, int(c), float(o) * 1.5) for o, c in enumerate(cols)]
    frame = pd.DataFrame(rows, columns=["sample_id", "order", "col", "time"])
    if not with_time:
        frame = frame.drop(columns="time")
    return prepare_events(frame.sample(frac=1, random_state=seed))  # shuffled input is sorted


def events_from_matrix(X: sp.csr_matrix, sample_ids, seed=0) -> pd.DataFrame:
    """Turn presence rows into an ordered event stream (random order per execution)."""
    rng = np.random.default_rng(seed)
    rows = []
    for r, sid in enumerate(sample_ids):
        cols = rng.permutation(X.indices[X.indptr[r] : X.indptr[r + 1]])
        rows += [(int(sid), o, int(c)) for o, c in enumerate(cols)]
    return prepare_events(pd.DataFrame(rows, columns=["sample_id", "order", "col"]))


def test_prefix_keeps_ceil_fraction_of_each_execution():
    events = make_events(range(50))
    total = events.groupby("sample_id").size()
    for fraction in (0.1, 0.25, 0.5, 1.0):
        kept = prefix_events(events, fraction).groupby("sample_id").size()
        assert (kept == np.maximum(1, np.ceil(total * fraction - 1e-9))).all()


def test_prefix_keeps_earliest_events():
    events = make_events(range(10))
    kept = prefix_events(events, 0.25)
    for _, part in kept.groupby("sample_id"):
        assert part.order.tolist() == list(range(len(part)))


def test_prefixes_are_nested_and_full_prefix_is_everything():
    ids = np.arange(100, 140)
    events = make_events(ids)
    previous = None
    for fraction in (0.1, 0.25, 0.5, 1.0):
        X, stats = prefix_matrix(events, ids, 40, fraction)
        if previous is not None:
            assert (X - previous).min() >= 0  # nothing observed earlier disappears later
        previous = X
        assert (stats.sample_id.to_numpy() == ids).all()
    assert previous.nnz == len(events)
    assert stats.fraction_observed.eq(1).all()


def test_prefix_matrix_only_reads_requested_samples():
    ids = np.arange(100, 140)
    events = make_events(ids)
    subset = ids[::4]
    X, stats = prefix_matrix(events, subset, 40, 0.5)
    assert X.shape == (len(subset), 40)
    assert stats.events_observed.sum() == X.nnz


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_prefix_rejects_bad_fraction(bad):
    with pytest.raises(PrefixError):
        prefix_events(make_events(range(3)), bad)


def test_events_validation():
    with pytest.raises(PrefixError):
        prepare_events(pd.DataFrame({"sample_id": [1], "order": [0]}))
    with pytest.raises(PrefixError):
        prepare_events(pd.DataFrame({"sample_id": [1, 1], "order": [0, 0], "col": [1, 2]}))
    ids = np.arange(3)
    with pytest.raises(PrefixError):
        prefix_matrix(make_events(ids, n_cols=40), ids, 10, 1.0)


def test_sweep_recall_grows_with_prefix_and_reports_delay():
    from src.exp.exp_timeliness import sweep

    ids = np.arange(200, 320)
    y = (ids % 2 == 0).astype(int)
    events = make_events(ids, n_cols=40)
    # Ransomware executions are the ones that eventually touch columns 0-9: the more of the
    # execution is observed, the more such columns a sample shows.
    marker = events.col < 10
    events = events[~((events.sample_id % 2 == 1) & marker)]

    def score(X, _ids):
        noise = np.random.default_rng(0).random(X.shape[0]) * 1e-3
        return np.asarray(X[:, :10].sum(axis=1)).ravel() + noise

    pick = lambda a: (ids[a], y[a])  # noqa: E731
    splits = {"val": pick(slice(0, 40)), "test": pick(slice(40, 80)),
              "holdout": pick(slice(80, 120))}
    frame = sweep(events, splits, 40, [0.1, 0.25, 0.5, 1.0], score, 3.0, 0.05)
    fixed = frame[(frame.threshold_mode == "full_run") & (frame.cohort == "test")]
    fixed = fixed.sort_values("prefix")
    assert fixed.recall.is_monotonic_increasing
    assert fixed.median_fraction_observed.is_monotonic_increasing
    assert fixed.median_seconds_observed.notna().all()
    assert set(frame.threshold_mode) == {"full_run", "prefix_validation"}
    assert set(frame.cohort) == {"test", "holdout"}
    assert (frame[frame.threshold_mode == "prefix_validation"].fpr <= 0.1).all()


def test_timeliness_is_unsupported_without_events(tmp_path, monkeypatch):
    from src.exp import exp_timeliness

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(CONFIG["paths"], "results", str(tmp_path / "results"))
    monkeypatch.setitem(CONFIG["timeliness"], "events", None)
    assert exp_timeliness.run() is None
    assert "Unsupported" in (tmp_path / "results/tables/timeliness.md").read_text()


def _fake_summary(root):
    rows = []

    def add(run, cohort, recall, fpr):
        rows.append(dict(run=run, cohort=cohort, n=100, tn=99, fp=1, fn=int((1 - recall) * 10),
                         tp=int(recall * 10), recall=recall, fpr=fpr, precision=0.9, f1=0.9,
                         average_precision=0.9, roc_auc=0.95, undefined_reason=None))

    for seed in range(3):
        for model in ("rf", "logreg"):
            for cohort in ("test", "holdout"):
                add(f"baseline/seed{seed}/{model}", cohort, 0.8 + 0.02 * seed, 0.01)
    for cohort in ("test", "holdout"):
        add("without_3_file/seed0/rf", cohort, 0.5, 0.01)
        add("without_sample_tokens/seed0/rf", cohort, 0.7, 0.01)
        add("unweighted/seed0/rf", cohort, 0.6, 0.005)
    (root / "metrics").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / "metrics/summary.csv", index=False)


def test_summaries_build_every_comparison(tmp_path, monkeypatch):
    from src.exp import summaries

    root = tmp_path / "results"
    monkeypatch.setitem(CONFIG["paths"], "results", str(root))
    monkeypatch.setitem(CONFIG["experiments"], "ablation_model", "rf")
    monkeypatch.setitem(CONFIG["training"], "seed", 0)
    _fake_summary(root)
    for experiment in ("baseline", "unweighted"):
        saved = root / "models" / experiment / "seed0" / "rf"
        saved.mkdir(parents=True)
        (saved / "config.json").write_text(json.dumps(
            dict(threshold=0.4, validation_fpr=0.009, validation_fp=3)))
    written = {p.name for p in summaries.run()}
    assert {"generalization.csv", "ablation.csv", "class_weight.csv",
            "variability_by_seed.csv", "variability_summary.csv"} <= written
    ablation = pd.read_csv(root / "tables/ablation.csv")
    drop = ablation[(ablation.experiment == "without_3_file") & (ablation.cohort == "test")]
    assert drop.delta_recall.iloc[0] == pytest.approx(-0.3)
    summary = pd.read_csv(root / "tables/variability_summary.csv")
    assert (summary.seeds == 3).all()
    weighting = pd.read_csv(root / "tables/class_weight.csv")
    assert set(weighting.weighted) == {True, False}


def test_summaries_skip_missing_runs(tmp_path, monkeypatch):
    from src.exp import summaries

    monkeypatch.setitem(CONFIG["paths"], "results", str(tmp_path / "empty"))
    assert summaries.run() == []


def test_run_all_dispatches_each_experiment(monkeypatch):
    from src.exp import run_all

    calls = []
    monkeypatch.setattr(run_all, "run", lambda **kw: calls.append(kw))
    monkeypatch.setattr(run_all, "timeliness", lambda: calls.append("timeliness"))
    seeds, tables = len(CONFIG["splits"]["seeds"]), len(run_all.TABLES)

    run_all.main("variability")
    assert len(calls) == seeds and all("experiment" not in c for c in calls)
    calls.clear()
    run_all.main("ablation")
    assert calls[-1]["experiment"] == "without_sample_tokens"
    assert len(calls) == tables + 1
    calls.clear()
    run_all.main("class_weight")
    assert calls == [dict(names=("rf",), balanced=False, experiment="unweighted")]
    calls.clear()
    run_all.main("timeliness")
    assert calls == ["timeliness"]
    calls.clear()
    run_all.main()
    assert len(calls) == seeds + tables + 3


@pytest.mark.parametrize("key,value", [
    ("prefixes", []), ("prefixes", [0]), ("prefixes", [0.5, 1.5]), ("prefixes", [0.5, 0.5]),
    ("prefixes", "all"), ("events", 3), ("events", ""),
])
def test_invalid_timeliness_configuration_fails(tmp_path, monkeypatch, key, value):
    cfg = copy.deepcopy(CONFIG)
    cfg["timeliness"][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(configuration, "CONFIG_PATH", path)
    with pytest.raises(ValueError):
        configuration.load_config()


def test_timeliness_settings_do_not_invalidate_trained_models():
    cfg = copy.deepcopy(CONFIG)
    cfg["timeliness"]["prefixes"] = [0.5, 1.0]
    assert configuration.computational_config(cfg) == configuration.computational_config(CONFIG)


@pytest.mark.parametrize("name", ["count", "logreg", "rf", "kmeans"])
def test_full_prefix_reproduces_saved_test_and_holdout_recall(built, tmp_path, monkeypatch, name):
    """End to end on the fixture: 100% of the events must give the trained model's own results."""
    from src import evaluate, train
    from src.common import Paths
    from src.exp import exp_timeliness
    from src.features import load

    bundle = load(seed=0, min_df=1, aggregates=True,
                  sparse_features=name not in ("count", "kmeans"), paths=built)
    monkeypatch.setattr(train, "load", lambda **kwargs: bundle)
    monkeypatch.setattr(Paths, "default", classmethod(lambda cls: built))
    monkeypatch.setattr(train.subprocess, "check_output", lambda *a, **k: "fixture")
    monkeypatch.chdir(tmp_path)
    train.run(names=(name,))
    evaluate.run()

    samples = pd.read_parquet(built.samples)
    events = events_from_matrix(sp.load_npz(built.matrix).tocsr(), samples.sample_id.to_numpy())
    events_path = tmp_path / "events.parquet"
    events.to_parquet(events_path, index=False)
    monkeypatch.setitem(CONFIG["timeliness"], "events", str(events_path))
    monkeypatch.setitem(CONFIG["timeliness"], "prefixes", [0.5, 1.0])
    frame = exp_timeliness.run(seed=0, names=(name,))
    assert (tmp_path / "results/tables/timeliness.csv").exists()

    for cohort in ("test", "holdout"):
        saved = pd.read_csv(f"results/predictions/baseline/seed0/{name}/{cohort}.csv")
        ransomware = saved[saved.label == 1]
        row = frame[(frame.prefix == 1.0) & (frame.cohort == cohort)
                    & (frame.threshold_mode == "full_run")]
        assert row.recall.iloc[0] == pytest.approx(ransomware.prediction.mean())
    half = frame[(frame.prefix == 0.5) & (frame.cohort == "test")]
    assert (half.median_fraction_observed <= 0.6).all()
