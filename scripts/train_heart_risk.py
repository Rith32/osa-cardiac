"""
Train the nocturnal heart-disease signature model -> models/heart_risk.joblib,
results/heart_risk_metrics.json.

  python scripts/train_heart_risk.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import heart_risk as H  # noqa: E402

MODELS = {
    "logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         LogisticRegression(C=0.3, max_iter=5000)),
    "gradient boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                        max_leaf_nodes=7, min_samples_leaf=8),
    "neural network (MLP)": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          MLPClassifier((16,), alpha=1.0, max_iter=3000,
                                                        random_state=0)),
}


def cv_auc(model, X, y, reps=10):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=0)
    oof = np.zeros((reps, len(y)))
    for i, (tr, te) in enumerate(cv.split(X, y)):
        oof[i // 5, te] = clone(model).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    aucs = [roc_auc_score(y, o) for o in oof]
    return float(np.mean(aucs)), float(np.std(aucs)), oof.mean(0)


def main():
    df = pd.DataFrame(H.load_holter_subjects(ROOT / "data" / "raw"))
    df.to_csv(ROOT / "results" / "heart_risk_subjects.csv", index=False)
    print(df.groupby("group").size().to_string())
    X, y = df[H.FEATURES].to_numpy(float), df.disease.to_numpy()
    res = {"n": {k: int(v) for k, v in df.groupby("group").size().items()}, "models": {}}
    for name, m in MODELS.items():
        mu, sd, _ = cv_auc(m, X, y)
        res["models"][name] = {"auroc_mean": mu, "auroc_sd": sd}
        print(f"  disease vs healthy | {name}: AUROC {mu:.3f} ± {sd:.3f}")

    # without ectopy features (sleep-study nights get ectopy from BeatNet, not experts)
    nf = [f for f in H.FEATURES if f not in ("v_per_h", "s_per_h")]
    mu, sd, _ = cv_auc(MODELS["logistic regression"], df[nf].to_numpy(float), y)
    res["hrv_only_logistic"] = {"auroc_mean": mu, "auroc_sd": sd}
    print(f"  HRV only (no ectopy): AUROC {mu:.3f} ± {sd:.3f}")

    # per disease group
    for grp in ("heart failure", "sudden cardiac death"):
        d = df[df.group.isin(["healthy", grp])]
        mu, sd, _ = cv_auc(MODELS["logistic regression"], d[H.FEATURES].to_numpy(float),
                           d.disease.to_numpy())
        res[f"{grp} vs healthy"] = {"auroc_mean": mu, "auroc_sd": sd, "n": len(d)}
        print(f"  {grp} vs healthy: AUROC {mu:.3f} ± {sd:.3f}")

    # same-source check: nsr2db and chf2db come from the same lab in the same RR format,
    # so a high score here cannot come from recording-equipment differences between databases
    d = df[df.db.isin(["nsr2db", "chf2db"])]
    mu, sd, _ = cv_auc(MODELS["logistic regression"], d[nf].to_numpy(float), d.disease.to_numpy())
    res["same_source_nsr2db_vs_chf2db_hrv_only"] = {"auroc_mean": mu, "auroc_sd": sd, "n": len(d)}
    print(f"  same-source check (nsr2db vs chf2db, HRV only): AUROC {mu:.3f} ± {sd:.3f}")

    # age confounding check (age known for healthy + heart failure only)
    d = df[df.age.notna()]
    a_only, _, _ = cv_auc(MODELS["logistic regression"], d[["age"]].to_numpy(float), d.disease.to_numpy())
    a_plus, _, _ = cv_auc(MODELS["logistic regression"], d[["age"] + H.FEATURES].to_numpy(float),
                          d.disease.to_numpy())
    res["age_check"] = {"n": len(d), "age_only_auroc": a_only, "age_plus_rhythm_auroc": a_plus,
                        "median_age": d.groupby("group").age.median().to_dict()}
    print(f"  age check (n={len(d)}): age alone {a_only:.3f}, age + rhythm {a_plus:.3f}")

    final = clone(MODELS["logistic regression"]).fit(X, y)
    coef = final[-1].coef_[0]
    res["logistic_coefficients_standardised"] = dict(zip(H.FEATURES, map(float, coef)))
    joblib.dump({"model": final, "features": H.FEATURES}, ROOT / "models" / "heart_risk.joblib")
    (ROOT / "results" / "heart_risk_metrics.json").write_text(json.dumps(res, indent=2))
    print("  strongest signals:", sorted(res["logistic_coefficients_standardised"].items(),
                                         key=lambda kv: -abs(kv[1]))[:5])


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    main()
