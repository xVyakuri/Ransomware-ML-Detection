# Script for prefix 10/25/50/100% test for recall vs. delay.

from __future__ import annotations

import numpy as np
import pandas as pd

from src.build_prefixes import UNSUPPORTED, load_events, prefix_matrix
from src.thresholds import select_threshold

COHORTS = ["test", "holdout"]

def _rates(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    
    def ratio(a, b):
        return a / b if b > 0 else 0.0

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": ratio(tp, tp + fn),
        "fpr": ratio(fp, fp + tn),
        "precision": ratio(tp, tp + fp),
    }

def sweep(events, splits, n_cols, fractions, score_fn, full_threshold, target_fpr) -> pd.DataFrame:
    rows = []
    for f in fractions:
        scored = {}
        for name, (ids, y) in splits.items():
            X, stats = prefix_matrix(events, ids, n_cols, f)
            scored[name] = (np.asarray(score_fn(X, ids), dtype=float), np.asarray(y), stats)
        thresholds = {
            "full_run": full_threshold,
            "prefix_validation": select_threshold(scored["val"][0], scored["val"][1], target_fpr),
        }
        test_s, test_y, test_stats = scored["test"]
        for c in COHORTS:
            if c == "test":
                s, y, stats = test_s, test_y, test_stats
            else:
                hold_s, hold_y, hold_stats = scored["holdout"]
                benign = test_y == 0
                s = np.r_[hold_s, test_s[benign]]
                y = np.r_[hold_y, test_y[benign]]
                stats = pd.concat([hold_stats, test_stats[benign]], ignore_index=True)
            
            seen = stats[y == 1]
            for mode, threshold in thresholds.items():
                rows.append(dict(
                    prefix=f,
                    cohort=c,
                    threshold_mode=mode,
                    threshold=float(threshold),
                    **_rates(y, s >= threshold),
                    median_fraction_observed=seen.fraction_observed.median(),
                    median_events_observed=seen.events_observed.median(),
                    median_seconds_observed=seen.seconds_observed.median(),
                ))
    return pd.DataFrame(rows)

def make_score_fn(name, artifact, catalog, baseline_feature):
    import scipy.sparse as sp

    from src import features as feature_module

    feats = artifact["features"]
    presence = np.flatnonzero((feats.kind == "presence").to_numpy())
    columns = feats["col"].to_numpy()[presence]
    aggregate_names = feats.name[feats.kind == "aggregate"].tolist()

    def score(X, ids):
        blocks = []
        if len(presence):
            blocks.append(X[:, columns])
        if aggregate_names:
            agg = feature_module.build(X, catalog, ids)
            blocks.append(sp.csr_matrix(agg[aggregate_names].to_numpy(dtype=np.float32)))
        matrix = sp.hstack(blocks, format="csr") if len(blocks) > 1 else blocks[0].tocsr()
        if aggregate_names:
            matrix = matrix.astype(np.float32)
        if name == "count":
            return matrix[:, int(feats.index[feats.name == baseline_feature][0])].toarray().ravel()
        x = artifact["preprocessing"].transform(matrix)
        if name == "kmeans":
            return artifact["model"].transform(x).min(axis=1)
        return artifact["model"].predict_proba(x)[:, 1]

    return score
        
def write_outputs(frame: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.configuration import CONFIG, results_root

    root = results_root()
    (root / "tables").mkdir(parents=True, exist_ok=True)
    (root / "figures").mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / "tables/timeliness.csv", index=False)
    shown = frame[frame.threshold_mode == "prefix_validation"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (model, cohort), part in shown.groupby(["model", "cohort"]):
        part = part.groupby("prefix")[["recall", "fpr"]].mean()
        for ax, metric in zip(axes, ("recall", "fpr"), strict=True):
            ax.plot(part.index * 100, part[metric], marker="o",
                    linestyle="-" if cohort == "test" else "--", label=f"{model} ({cohort})")
    axes[0].set(xlabel="Execution observed (%)", ylabel="Recall (ransomware caught)", ylim=(0, 1))
    axes[1].set(xlabel="Execution observed (%)", ylabel="FPR (benign flagged)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    for extension in CONFIG["report"]["formats"]:
        fig.savefig(root / f"figures/timeliness.{extension}")
    plt.close(fig)

def run(seed=None, names=None):
    import joblib
    import pyarrow.parquet as pq

    from src import train
    from src.common import Paths
    from src.configuration import CONFIG, results_root

    cfg = CONFIG["timeliness"]
    paths = Paths.default()
    root = results_root()
    (root / "tables").mkdir(parents=True, exist_ok=True)
    events_path = paths.root / cfg["events"] if cfg["events"] else None
    if events_path is None or not events_path.exists():
        (root / "tables/timeliness.md").write_text(f"# Timeliness\n\n{UNSUPPORTED}\n")
        print(UNSUPPORTED, "Skipping timeliness test.", flush=True)
        return None

    seed = CONFIG["training"]["seed"] if seed is None else seed
    names = CONFIG["training"]["models"] if names is None else names
    events = load_events(events_path)
    catalog = pq.read_table(paths.catalog).to_pandas()
    manifest = pd.read_csv(paths.split_manifest, dtype={"family": "string", "type": "string"})
    split = manifest[f"split_seed{seed}"]
    splits = {s: (manifest.sample_id.to_numpy()[split == s], manifest.label.to_numpy()[split == s])
              for s in ("val", "test", "holdout")}
    frames = []
    for name in names:
        model_path = root / "models" / f"baseline/seed{seed}/{name}/model.joblib"
        if not model_path.exists():
            train.run(seed=seed, names=(name,))
        artifact = joblib.load(model_path)
        score_fn = make_score_fn(name, artifact, catalog, CONFIG["baseline"]["feature"])
        result = sweep(events, splits, len(catalog), cfg["prefixes"], score_fn,
                       artifact["threshold"], CONFIG["threshold"]["target_fpr"])
        result.insert(0, "model", name)
        result.insert(1, "seed", seed)
        frames.append(result)
        print(f"Completed timeliness {name}/seed{seed}", flush=True)
    frame = pd.concat(frames, ignore_index=True)
    write_outputs(frame)
    return frame


if __name__ == "__main__":
    run()