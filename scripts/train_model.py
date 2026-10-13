"""
Train the final EEG+ECG models on all cached nights and save them to models/.

  cardiac_response.joblib  P(high heart-rate surge) for an apnea/hypopnea, from the 60 s before it
  apnea_forecast.joblib    P(apnea/hypopnea starts within the next 30 s), from the last 60 s

The decision threshold and the "high response" cut-off are taken from
subject-grouped out-of-fold predictions, so they are not tuned on training fit.

  python scripts/train_model.py --datasets challenge2018
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import features as F, modeling as M  # noqa: E402
from osa_cardiac.datasets import load_cached  # noqa: E402


def subgroup_report(df, oof, groups: dict) -> pd.DataFrame:
    """Held-out (out-of-fold) AUROC per subgroup -> checks whether the model is worse for some groups."""
    rows = []
    for name, mask in groups.items():
        d = oof[mask.to_numpy()]
        if d.y.nunique() == 2 and d.subject.nunique() >= 3:
            s = M.binary_scores(d.y, d.p, d.threshold)
            rows.append({"subgroup": name, "subjects": d.subject.nunique(), "rows": len(d),
                         "prevalence": round(s["prevalence"], 3), "auroc": round(s["auroc"], 3),
                         "sensitivity": round(s["sensitivity"], 3),
                         "specificity": round(s["specificity"], 3)})
    return pd.DataFrame(rows)


def groups_for(df, severity):
    sev = df.subject.map(severity)
    g = {"all": df.subject.notna(),
         "OSA none/mild (OAHI<15)": sev < 15, "OSA moderate (15-30)": (sev >= 15) & (sev < 30),
         "OSA severe (>=30)": sev >= 30,
         "NREM": df.cov_stage_REM == 0, "REM": df.cov_stage_REM == 1}
    if "type" in df:
        for t in ("obstructive", "mixed", "hypopnea"):
            g[f"event: {t}"] = df.type == t
    return g


def fit_and_save(df, task_name, feats, kind, out, severity, label_cut=None, target=None):
    y = (df[target] >= label_cut).astype(int) if label_cut is not None else df["y"].astype(int)
    df = df.assign(y=y)
    oof = M.cv_predict(df, feats, "binary", kind)
    sub = subgroup_report(df, oof, groups_for(df, severity))
    sub.to_csv(out.with_name(f"{task_name}_subgroups.csv"), index=False)
    print(sub.to_string(index=False))
    s = M.binary_scores(oof.y, oof.p, oof.threshold)
    thr = M.choose_threshold(oof.y.to_numpy(), oof.p.to_numpy())
    model = clone(M.make_model(kind, "binary")).fit(df[feats].to_numpy(float), y)
    joblib.dump({"model": model, "features": feats, "threshold": thr, "label_cut": label_cut,
                 "task": task_name, "kind": kind, "cv_scores": s,
                 "n_subjects": int(df.subject.nunique()), "n_rows": len(df)}, out)
    print(f"{task_name}: CV AUROC {s['auroc']:.3f}, AUPRC {s['auprc']:.3f} "
          f"(prevalence {s['prevalence']:.2f}), sens {s['sensitivity']:.2f}, "
          f"spec {s['specificity']:.2f} | {df.subject.nunique()} subjects, {len(df)} rows -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["challenge2018"])
    ap.add_argument("--cache_dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--model", choices=["logreg", "hgb"], default="hgb")
    ap.add_argument("--horizon", type=float, default=30.0)
    ap.add_argument("--max_windows_per_subject", type=int, default=600)
    a = ap.parse_args()

    nights = [n for d in a.datasets for n in load_cached(Path(a.cache_dir), d)]
    if not nights:
        sys.exit("No cached nights; run scripts/prepare_data.py first.")
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    severity = pd.DataFrame([F.subject_summary(n) for n in nights]).groupby("subject").oahi.mean()

    ev = pd.concat([F.event_table(n) for n in nights], ignore_index=True)
    ev = ev[(ev.eeg_valid > 0.5) & (ev.ecg_valid > 0.5)].reset_index(drop=True)
    feats = M.columns_for(ev, "cov+eeg+ecg")
    cut = float(np.nanpercentile(ev.dhr, 66.7))
    print(f"High cardiac response = dHR >= {cut:.1f} bpm (top tertile of {len(ev)} events)")
    fit_and_save(ev, "cardiac_response", feats, a.model, out / "cardiac_response.joblib",
                 severity, label_cut=cut, target="dhr")

    wins = []
    for n in nights:
        w = F.window_table(n, horizon=a.horizon)
        if len(w):
            pos, neg = w[w.y == 1], w[w.y == 0]
            if len(neg) > a.max_windows_per_subject:
                neg = neg.iloc[rng.choice(len(neg), a.max_windows_per_subject, replace=False)]
            wins.append(pd.concat([pos, neg]))
    w = pd.concat(wins, ignore_index=True)
    w = w[(w.eeg_valid > 0.5) & (w.ecg_valid > 0.5)].reset_index(drop=True)
    fit_and_save(w, "apnea_forecast", M.columns_for(w, "cov+eeg+ecg"), a.model,
                 out / "apnea_forecast.joblib", severity)


if __name__ == "__main__":
    main()
