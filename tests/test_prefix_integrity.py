# All prefixes of one execution share a split.
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.build_prefixes import prefix_matrix
from src.common import Paths

from .test_experiments import events_from_matrix


def test_prefixes_stay_inside_their_split(built: Paths):
    m = pd.read_csv(built.split_manifest)
    X = sp.load_npz(built.matrix).tocsr()
    events = events_from_matrix(X, m.sample_id.to_numpy())
    ids_all = m.sample_id.to_numpy()
    members = {s: ids_all[m["split_seed0"] == s] for s in ("train", "val", "test", "holdout")}
    seen = [set(v.tolist()) for v in members.values()]
    assert sum(len(s) for s in seen) == len(set().union(*seen))  # no execution in two splits
    for split, ids in members.items():
        for fraction in (0.1, 0.25, 0.5, 1.0):
            matrix, stats = prefix_matrix(events, ids, X.shape[1], fraction)
            assert (stats.sample_id.to_numpy() == ids).all()
            # Distinct events per execution: the matrix holds exactly this split's observed events.
            assert matrix.nnz == stats.events_observed.sum(), split
            if fraction == 1.0:
                rows = np.flatnonzero(np.isin(m.sample_id.to_numpy(), ids))
                assert (matrix != X[rows]).nnz == 0
