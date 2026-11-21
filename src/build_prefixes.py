# Set prefix windows at 10/25/50/100%.
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

REQUIRED = ("sample_id", "order", "col")

UNSUPPORTED = "Unsupported: MLRan presence features have no event order or timestamps."


class PrefixError(ValueError):
    pass


def prepare_events(events: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in events.columns]
    if missing:
        raise PrefixError(f"events file is missing columns: {missing}")
    keep = [*REQUIRED, *(["time"] if "time" in events.columns else [])]
    events = events[keep].sort_values(["sample_id", "order"], kind="stable", ignore_index=True)
    if events.duplicated(["sample_id", "order"]).any():
        raise PrefixError("events contain duplicate (sample_id, order) pairs")
    if (events["col"] < 0).any():
        raise PrefixError("events contain negative feature columns")
    return events


def load_events(path) -> pd.DataFrame:
    return prepare_events(pd.read_parquet(path))


def prefix_events(events: pd.DataFrame, fraction: float) -> pd.DataFrame:
    if not 0 < fraction <= 1:
        raise PrefixError("prefix fraction must be in (0, 1]")
    grouped = events.groupby("sample_id", sort=False)
    rank = grouped.cumcount().to_numpy()
    total = grouped["order"].transform("size").to_numpy()
    allowed = np.maximum(1, np.ceil(fraction * total - 1e-9))
    return events[rank < allowed]


def prefix_matrix(
    events: pd.DataFrame, sample_ids: np.ndarray, n_cols: int, fraction: float
) -> tuple[sp.csr_matrix, pd.DataFrame]:
    sample_ids = np.asarray(sample_ids)
    if len(events) and int(events["col"].max()) >= n_cols:
        raise PrefixError("events reference a column outside the feature catalog")
    sub = prefix_events(events, fraction)
    row_of = pd.Series(np.arange(len(sample_ids)), index=sample_ids)
    sub = sub[sub["sample_id"].isin(row_of.index)]
    rows = row_of.reindex(sub["sample_id"]).to_numpy()
    X = sp.coo_matrix(
        (np.ones(len(sub), dtype=np.uint8), (rows, sub["col"].to_numpy())),
        shape=(len(sample_ids), n_cols),
    ).tocsr()
    X.data[:] = 1  # repeated (sample, column) events still mean "present"

    total = events.groupby("sample_id").size().reindex(sample_ids, fill_value=0).to_numpy()
    seen = sub.groupby("sample_id").size().reindex(sample_ids, fill_value=0).to_numpy()
    stats = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "events_total": total,
            "events_observed": seen,
            "fraction_observed": np.divide(seen, total, out=np.full(len(total), np.nan), where=total > 0),
            "seconds_observed": np.nan,
        }
    )
    if "time" in sub.columns:
        stats["seconds_observed"] = sub.groupby("sample_id")["time"].max().reindex(sample_ids).to_numpy()
    return X, stats


def report(paths) -> bool:
    from src.configuration import CONFIG

    cfg = CONFIG["timeliness"]
    path = paths.root / cfg["events"] if cfg["events"] else None
    if path is None or not path.exists():
        print(UNSUPPORTED)
        print("Set timeliness.events in config/config.yaml to an events Parquet file to enable it.")
        return True
    events = load_events(path)
    ids = events["sample_id"].unique()
    n_cols = int(events["col"].max()) + 1
    for fraction in cfg["prefixes"]:
        _, stats = prefix_matrix(events, ids, n_cols, fraction)
        print(
            f"prefix {fraction:>5.0%}: median events observed "
            f"{stats.events_observed.median():.0f} of {stats.events_total.median():.0f}"
        )
    return True


if __name__ == "__main__":
    from src.common import run_stage

    sys.exit(run_stage(report))