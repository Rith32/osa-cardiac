"""
Subject-grouped cross-validation, modality ablation and paired subject bootstrap.

Leakage rules (same spirit as legacy/evaluate.py):
  * folds split by SUBJECT (GroupKFold) - no night of a test subject is ever seen in training
  * imputation/scaling live inside the sklearn Pipeline -> fitted on training folds only
  * label thresholds that depend on the data (e.g. "high cardiac response" =
    top tertile of dHR) are computed on the training fold only
  * decision thresholds are chosen on inner out-of-fold predictions of the training fold
  * confidence intervals and model comparisons resample SUBJECTS, not events
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, precision_recall_curve, r2_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_SETS = {
    "cov": ("cov_",),
    "eeg": ("eeg_",),
    "ecg": ("ecg_",),
    "cov+eeg": ("cov_", "eeg_"),
    "cov+ecg": ("cov_", "ecg_"),
    "cov+eeg+ecg": ("cov_", "eeg_", "ecg_"),
}
# (model A, model B): does A beat B?
COMPARISONS = [
    ("cov+eeg+ecg", "cov+ecg"),    # does EEG add to ECG?
    ("cov+eeg+ecg", "cov+eeg"),    # does ECG add to EEG?
    ("cov+ecg", "cov"),
    ("cov+eeg", "cov"),
    ("ecg", "eeg"),
]


def columns_for(df: pd.DataFrame, set_name: str) -> list[str]:
    pre = FEATURE_SETS[set_name]
    # eeg_log_total is absolute EEG amplitude, which depends on the recording device and
    # breaks transfer to other hospitals; relative band powers carry the physiology
    skip = ("eeg_valid", "ecg_valid", "eeg_log_total")
    return [c for c in df.columns if c.startswith(pre) and c not in skip]


def make_model(kind: str, task: str):
    if task == "binary":
        if kind == "logreg":
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000))
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=40, l2_regularization=1.0,
                                              class_weight="balanced", random_state=0)
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """F1-optimal threshold; only ever called on training-fold (inner OOF) predictions."""
    if len(np.unique(y)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.nanargmax(f1)])


def _predict(m, X, task):
    return m.predict_proba(X)[:, 1] if task == "binary" else m.predict(X)


def cv_predict(df: pd.DataFrame, feats: list[str], task: str, kind: str,
               target: str | None = None, label_fn: Callable | None = None,
               n_splits: int = 5) -> pd.DataFrame:
    """Out-of-fold predictions for every row.

    task="binary": label is df["y"], or label_fn(train_df) -> cut-off applied to df[target].
    task="regression": target column df[target].
    """
    groups = df["subject"].to_numpy()
    n_splits = min(n_splits, len(np.unique(groups)))
    X = df[feats].to_numpy(float)
    out = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, groups=groups)):
        if task == "binary":
            if label_fn is not None:
                cut = label_fn(df.iloc[tr])
                y = (df[target].to_numpy() >= cut).astype(int)
            else:
                cut, y = np.nan, df["y"].to_numpy().astype(int)
        else:
            cut, y = np.nan, df[target].to_numpy(float)
        m = clone(make_model(kind, task)).fit(X[tr], y[tr])
        thr = np.nan
        if task == "binary":
            # inner subject-grouped OOF predictions on the TRAINING fold -> decision threshold
            inner = np.zeros(len(tr))
            k = min(3, len(np.unique(groups[tr])))
            for itr, ite in GroupKFold(n_splits=k).split(X[tr], groups=groups[tr]):
                mi = clone(make_model(kind, task)).fit(X[tr][itr], y[tr][itr])
                inner[ite] = _predict(mi, X[tr][ite], task)
            thr = choose_threshold(y[tr], inner)
        out.append(pd.DataFrame({"row": df.index[te], "subject": groups[te], "fold": fold,
                                 "y": y[te], "p": _predict(m, X[te], task),
                                 "threshold": thr, "label_cut": cut}))
    return pd.concat(out).set_index("row").loc[df.index]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def binary_scores(y, p, thr=None) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    if len(np.unique(y)) < 2:
        return {"auroc": np.nan, "auprc": np.nan}
    s = {"n": len(y), "prevalence": float(y.mean()),
         "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p)}
    if thr is not None:
        yh = (p >= np.asarray(thr)).astype(int)
        tp, fp = int(((yh == 1) & (y == 1)).sum()), int(((yh == 1) & (y == 0)).sum())
        fn, tn = int(((yh == 0) & (y == 1)).sum()), int(((yh == 0) & (y == 0)).sum())
        s.update({"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
                  "precision": tp / max(tp + fp, 1), "f1": f1_score(y, yh, zero_division=0),
                  "balanced_accuracy": balanced_accuracy_score(y, yh),
                  "TP": tp, "FP": fp, "TN": tn, "FN": fn})
    return s


def regression_scores(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"n": len(y), "r2": r2_score(y, p), "mae": mean_absolute_error(y, p),
            "spearman": float(spearmanr(y, p).statistic)}


def _metric(task: str):
    return ((lambda d: roc_auc_score(d.y, d.p) if d.y.nunique() == 2 else np.nan) if task == "binary"
            else (lambda d: r2_score(d.y, d.p)))


def subject_bootstrap_ci(pred: pd.DataFrame, task: str, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    g = {s: d for s, d in pred.groupby("subject")}
    subs = np.array(list(g))
    f = _metric(task)
    vals = [f(pd.concat([g[s] for s in rng.choice(subs, len(subs))])) for _ in range(n_boot)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def paired_bootstrap(pa: pd.DataFrame, pb: pd.DataFrame, task: str, n_boot: int = 1000,
                     seed: int = 0) -> dict:
    """Difference metric(A) - metric(B) on the SAME rows, resampling subjects."""
    rng = np.random.default_rng(seed)
    f = _metric(task)
    both = pa[["subject", "y", "p"]].join(pb[["p"]], rsuffix="_b")
    g = {s: d for s, d in both.groupby("subject")}
    subs = np.array(list(g))
    obs = f(both) - f(both.assign(p=both.p_b))
    diffs = []
    for _ in range(n_boot):
        d = pd.concat([g[s] for s in rng.choice(subs, len(subs))])
        diffs.append(f(d) - f(d.assign(p=d.p_b)))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"delta": float(obs), "ci95": [float(np.nanpercentile(diffs, 2.5)),
                                          float(np.nanpercentile(diffs, 97.5))],
            "p_boot": float(min(p, 1.0))}


def run_ablation(df: pd.DataFrame, task: str, kinds=("logreg", "hgb"), target=None,
                 label_fn=None, n_boot: int = 1000, n_splits: int = 5) -> tuple[dict, pd.DataFrame]:
    """Fit every feature set with every model kind; return metrics + all OOF predictions."""
    results, preds = {}, []
    for kind in kinds:
        results[kind] = {"sets": {}, "comparisons": {}}
        P = {}
        for name in FEATURE_SETS:
            feats = columns_for(df, name)
            pr = cv_predict(df, feats, task, kind, target=target, label_fn=label_fn,
                            n_splits=n_splits)
            P[name] = pr
            sc = (binary_scores(pr.y, pr.p, pr.threshold) if task == "binary"
                  else regression_scores(pr.y, pr.p))
            sc["ci95"] = subject_bootstrap_ci(pr, task, n_boot)
            sc["n_features"] = len(feats)
            results[kind]["sets"][name] = sc
            preds.append(pr.assign(model=kind, feature_set=name))
            key = "auroc" if task == "binary" else "r2"
            print(f"    {kind:6s} {name:12s} {key} {sc[key]:.3f}  CI [{sc['ci95'][0]:.3f}, "
                  f"{sc['ci95'][1]:.3f}]", flush=True)
        for a, b in COMPARISONS:
            results[kind]["comparisons"][f"{a} vs {b}"] = paired_bootstrap(P[a], P[b], task, n_boot)
    return results, pd.concat(preds)
