"""Per-experiment tables built from results/metrics/summary.csv (written by src/evaluate.py).

Every builder returns the list of files it wrote, or [] when the runs it compares are not
(yet) available, so `make report` works after any subset of experiments.
"""
import json

import pandas as pd

from src.configuration import CONFIG, results_root

KEYS = ['n', 'tp', 'fn', 'fp', 'tn', 'recall', 'fpr', 'precision', 'f1', 'roc_auc',
        'average_precision']
SCORES = ['recall', 'fpr', 'precision', 'roc_auc']


def _metrics():
    path = results_root() / 'metrics/summary.csv'
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    if frame.empty:
        return None
    parts = frame.run.str.split('/', expand=True)
    frame['experiment'] = parts[0]
    frame['seed'] = parts[1].str.removeprefix('seed').astype(int)
    frame['model'] = parts[2]
    return frame


def _write(frame, name):
    out = results_root() / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / name, index=False)
    return out / name


def generalization(seed=None):
    """Every model on the unseen-family cohorts, plus holdout recall per family and type."""
    seed = CONFIG['training']['seed'] if seed is None else seed
    metrics = _metrics()
    if metrics is None:
        return []
    chosen = metrics[(metrics.experiment == 'baseline') & (metrics.seed == seed)
                     & metrics.cohort.isin(('test', 'holdout'))]
    if chosen.empty:
        return []
    order = {m: i for i, m in enumerate(CONFIG['training']['models'])}
    table = chosen.assign(rank=chosen.model.map(order)).sort_values(['cohort', 'rank'])
    written = [_write(table[['model', 'cohort', *KEYS]], 'generalization.csv')]
    for field in ('family', 'type'):
        frames = []
        for model in table.model.unique():
            path = results_root() / 'metrics' / 'baseline' / f'seed{seed}' / model / f'holdout_{field}.csv'
            if path.exists():
                part = pd.read_csv(path).rename(columns={'count': 'samples', 'mean': 'recall'})
                part.insert(0, 'model', model)
                frames.append(part)
        if frames:
            written.append(_write(pd.concat(frames, ignore_index=True), f'generalization_by_{field}.csv'))
    return written


def ablation(seed=None):
    """Ablation model with one feature table (or the sample tokens) removed vs the full model."""
    seed = CONFIG['training']['seed'] if seed is None else seed
    model = CONFIG['experiments']['ablation_model']
    metrics = _metrics()
    if metrics is None:
        return []
    chosen = metrics[(metrics.seed == seed) & (metrics.model == model)
                     & metrics.cohort.isin(('test', 'holdout'))
                     & ((metrics.experiment == 'baseline') | metrics.experiment.str.startswith('without_'))]
    base = chosen[chosen.experiment == 'baseline'].set_index('cohort')
    if base.empty or len(chosen) == len(base):
        return []
    table = chosen.copy()
    for key in ('recall', 'fpr', 'roc_auc'):
        table[f'delta_{key}'] = table[key] - table.cohort.map(base[key])
    table['is_baseline'] = table.experiment == 'baseline'
    table = table.sort_values(['cohort', 'is_baseline', 'experiment'], ascending=[True, False, True])
    columns = ['experiment', 'model', 'cohort', *SCORES, 'delta_recall', 'delta_fpr', 'delta_roc_auc']
    return [_write(table[columns], 'ablation.csv')]


def class_weight(seed=None):
    """Random Forest with and without class balancing under the same validation FPR rule."""
    seed = CONFIG['training']['seed'] if seed is None else seed
    metrics = _metrics()
    if metrics is None:
        return []
    chosen = metrics[(metrics.seed == seed) & (metrics.model == 'rf')
                     & metrics.experiment.isin(('baseline', 'unweighted'))]
    if set(chosen.experiment) != {'baseline', 'unweighted'}:
        return []
    table = chosen.assign(weighted=chosen.experiment == 'baseline')
    thresholds = {}
    for experiment in ('baseline', 'unweighted'):
        path = results_root() / 'models' / experiment / f'seed{seed}' / 'rf' / 'config.json'
        if path.exists():
            saved = json.loads(path.read_text())
            thresholds[experiment] = {k: saved.get(k) for k in ('threshold', 'validation_fpr', 'validation_fp')}
    for key in ('threshold', 'validation_fpr', 'validation_fp'):
        table[key] = table.experiment.map({e: v[key] for e, v in thresholds.items()})
    columns = ['experiment', 'weighted', 'cohort', *SCORES, 'tp', 'fn', 'fp', 'tn',
               'threshold', 'validation_fpr', 'validation_fp']
    return [_write(table.sort_values(['cohort', 'weighted'])[columns], 'class_weight.csv')]


def variability():
    """Baseline models across split seeds: one row per seed, then mean/std/min/max."""
    metrics = _metrics()
    if metrics is None:
        return []
    chosen = metrics[(metrics.experiment == 'baseline') & metrics.cohort.isin(('test', 'holdout'))]
    if chosen.seed.nunique() < 2:
        return []
    per_seed = chosen[['model', 'seed', 'cohort', *SCORES]].sort_values(['model', 'cohort', 'seed'])
    summary = per_seed.groupby(['model', 'cohort'])[SCORES].agg(['mean', 'std', 'min', 'max'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    summary.insert(0, 'seeds', per_seed.groupby(['model', 'cohort']).seed.nunique())
    return [_write(per_seed, 'variability_by_seed.csv'), _write(summary.reset_index(), 'variability_summary.csv')]


def run():
    return [*generalization(), *ablation(), *class_weight(), *variability()]
