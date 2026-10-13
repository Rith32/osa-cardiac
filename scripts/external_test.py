"""
Test the saved models on a dataset they were NOT trained on (external validation).

  python scripts/external_test.py --dataset slpdb
  python scripts/external_test.py --dataset shhs     # once NSRR data is cached

Uses the frozen threshold and high-response cut-off from training; nothing is refitted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import features as F, modeling as M  # noqa: E402
from osa_cardiac.datasets import load_cached  # noqa: E402


def evaluate(bundle, df, name):
    X = df.reindex(columns=bundle["features"]).to_numpy(float)
    pred = pd.DataFrame({"subject": df.subject.to_numpy(), "y": df.y.to_numpy(),
                         "p": bundle["model"].predict_proba(X)[:, 1], "threshold": bundle["threshold"]})
    s = M.binary_scores(pred.y, pred.p, pred.threshold)
    s["ci95_auroc"] = M.subject_bootstrap_ci(pred, "binary", 500)
    s["subjects"] = int(pred.subject.nunique())
    print(f"{name}: AUROC {s['auroc']:.3f} (95% CI {s['ci95_auroc'][0]:.3f}-{s['ci95_auroc'][1]:.3f}), "
          f"AUPRC {s['auprc']:.3f} @ prevalence {s['prevalence']:.2f}, sens {s['sensitivity']:.2f}, "
          f"spec {s['specificity']:.2f}, {s['subjects']} subjects, {s['n']} rows "
          f"[internal CV AUROC was {bundle['cv_scores']['auroc']:.3f}]")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="slpdb")
    ap.add_argument("--cache_dir", default=str(ROOT / "data" / "cache"))
    a = ap.parse_args()
    nights = load_cached(Path(a.cache_dir), a.dataset)
    md = ROOT / "models"
    res = {}
    if any(n.event_resolution_s > 0 for n in nights):
        print(f"NOTE: {a.dataset} only times events to +-{nights[0].event_resolution_s:.0f} s, so "
              "pre-event windows are misaligned; expect lower scores than on exact-onset data.")

    cr = joblib.load(md / "cardiac_response.joblib")
    ev = pd.concat([F.event_table(n) for n in nights], ignore_index=True)
    ev = ev[(ev.eeg_valid > 0.5) & (ev.ecg_valid > 0.5)].reset_index(drop=True)
    ev["y"] = (ev.dhr >= cr["label_cut"]).astype(int)
    res["cardiac_response"] = evaluate(cr, ev, "cardiac_response")

    af = joblib.load(md / "apnea_forecast.joblib")
    w = pd.concat([F.window_table(n, horizon=30.0) for n in nights], ignore_index=True)
    w = w[(w.eeg_valid > 0.5) & (w.ecg_valid > 0.5)].reset_index(drop=True)
    if w.y.nunique() == 2:
        res["apnea_forecast"] = evaluate(af, w, "apnea_forecast")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"external_{a.dataset}.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
