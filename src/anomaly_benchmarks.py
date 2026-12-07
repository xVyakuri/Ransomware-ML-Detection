import os
import warnings
import yaml
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from src.features import load

warnings.filterwarnings("ignore")


def unpack_team_split(seed: int):
    split_data = load(seed=seed)
    if hasattr(split_data, "train") and hasattr(split_data, "val") and hasattr(split_data, "test"):
        return (
            split_data.train.X,
            split_data.train.y,
            split_data.val.X,
            split_data.val.y,
            split_data.test.X,
            split_data.test.y,
        )
    raise ValueError(f"Unexpected return format from load(seed={seed}): {type(split_data)}")


def evaluate_at_1pct_fpr(val_scores, val_y, test_scores, test_y):
    # Calibrate alert cutoff on the benign validation split for a 1% FPR target
    benign_val_scores = val_scores[val_y == 0]
    threshold = np.percentile(benign_val_scores, 99.0)
    test_preds = (test_scores >= threshold).astype(int)

    roc_auc = roc_auc_score(test_y, test_scores)
    pr_auc = average_precision_score(test_y, test_scores)

    tn, fp, fn, tp = confusion_matrix(test_y, test_preds, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    actual_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Recall@1%FPR": recall,
        "F1@1%FPR": f1,
        "Actual_Test_FPR": actual_fpr,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def train_and_score_autoencoder(X_train_benign, X_val, X_test, seed: int):
    # Reconstruction Autoencoder (64 -> 24 -> 64 bottleneck) trained strictly on benign samples
    ae = MLPRegressor(
        hidden_layer_sizes=(64, 24, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=150,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )
    ae.fit(X_train_benign, X_train_benign)

    val_recon = ae.predict(X_val)
    test_recon = ae.predict(X_test)

    # Mean squared reconstruction error per sample
    val_scores = np.mean((X_val - val_recon) ** 2, axis=1)
    test_scores = np.mean((X_test - test_recon) ** 2, axis=1)
    return val_scores, test_scores


def load_anomaly_cfg(config_path="config/config.yaml"):
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}

def run_anomaly_comparison(seeds=None, output_dir=None, config_path="config/config.yaml"):
    cfg = load_anomaly_cfg(config_path)
    if seeds is None:
        seeds = tuple(cfg.get("splits", {}).get("seeds", [0, 1, 2, 3, 4]))
    if output_dir is None:
        results_root = cfg.get("paths", {}).get("results", "results")
        output_dir = os.path.join(results_root, "tables")

    ab_cfg = cfg.get("models", {}).get("anomaly_benchmarks", {})
    svd_components = int(ab_cfg.get("svd_components", 64))
    iso_estimators = int(ab_cfg.get("iso_estimators", 300))
    ae_hidden = tuple(ab_cfg.get("ae_hidden_layers", [64, 24, 64]))
    ae_max_iter = int(ab_cfg.get("ae_max_iter", 150))

    os.makedirs(output_dir, exist_ok=True)
    all_rows = []

    for seed in seeds:
        print(f"=== Running Seed {seed} ===")
        X_train, y_train, X_val, y_val, X_test, y_test = unpack_team_split(seed)

        benign_mask = (np.asarray(y_train) == 0)
        X_train_benign = X_train[benign_mask]

        tfidf = TfidfTransformer(sublinear_tf=True)
        n_comp = min(svd_components, X_train_benign.shape[0] - 1, X_train_benign.shape[1] - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        norm = Normalizer(copy=False)

        X_tr_dense = norm.fit_transform(svd.fit_transform(tfidf.fit_transform(X_train_benign)))
        X_va_dense = norm.transform(svd.transform(tfidf.transform(X_val)))
        X_te_dense = norm.transform(svd.transform(tfidf.transform(X_test)))

        # 1. Isolation Forest
        iso = IsolationForest(n_estimators=iso_estimators, random_state=seed, n_jobs=-1)
        iso.fit(X_tr_dense)
        iso_metrics = evaluate_at_1pct_fpr(
            -iso.decision_function(X_va_dense), y_val,
            -iso.decision_function(X_te_dense), y_test
        )
        iso_metrics.update({"Seed": seed, "Model": f"Isolation Forest ({iso_estimators} trees)"})
        all_rows.append(iso_metrics)

        # 2. Reconstruction Autoencoder
        ae = MLPRegressor(
            hidden_layer_sizes=ae_hidden,
            activation="relu",
            solver="adam",
            alpha=1e-4,
            max_iter=ae_max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed,
        )
        ae.fit(X_tr_dense, X_tr_dense)
        val_scores = np.mean((X_va_dense - ae.predict(X_va_dense)) ** 2, axis=1)
        test_scores = np.mean((X_te_dense - ae.predict(X_te_dense)) ** 2, axis=1)

        ae_metrics = evaluate_at_1pct_fpr(val_scores, y_val, test_scores, y_test)
        ae_metrics.update({"Seed": seed, "Model": "Reconstruction Autoencoder"})
        all_rows.append(ae_metrics)

    df_per_seed = pd.DataFrame(all_rows)
    cols = ["Seed", "Model", "ROC-AUC", "PR-AUC", "Recall@1%FPR", "F1@1%FPR", "Actual_Test_FPR", "TP", "FP", "TN", "FN"]
    df_per_seed = df_per_seed[cols]

    df_summary = (
        df_per_seed.groupby("Model")[["ROC-AUC", "PR-AUC", "Recall@1%FPR", "F1@1%FPR", "Actual_Test_FPR"]]
        .agg(["mean", "std"])
        .round(4)
    )

    df_per_seed.to_csv(os.path.join(output_dir, "anomaly_benchmarks_per_seed.csv"), index=False)
    df_summary.to_csv(os.path.join(output_dir, "anomaly_benchmarks_summary.csv"))

    print("\n=== Per-Seed Anomaly Comparison Results ===")
    print(df_per_seed.to_string(index=False))
    print("\n=== 5-Seed Summary (Mean & Std) ===")
    print(df_summary.to_string())


if __name__ == "__main__":
    run_anomaly_comparison()
