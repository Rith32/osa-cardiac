"""
Run the saved models on one night and write two CSVs to predictions/<record>_*.csv.

  <record>_events.csv   each scored apnea/hypopnea: measured dHR and predicted P(high response)
  <record>_risk.csv     every 10 s during sleep: P(apnea/hypopnea within the next 30 s)

Input: a Challenge 2018 record name (raw files under data/raw/challenge2018/training/<rec>/,
or already cached), an SLPDB record, or a path to any cached .npz.

  python scripts/predict.py tr03-0005
  python scripts/predict.py data/cache/slpdb/slp04.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import datasets as D, features as F  # noqa: E402


def load_night(arg: str) -> D.Night:
    p = Path(arg)
    if p.suffix == ".npz":
        return D.Night.load(p)
    for ds in ("challenge2018", "slpdb"):
        c = ROOT / "data" / "cache" / ds / f"{arg}.npz"
        if c.exists():
            return D.Night.load(c)
    if arg.startswith("slp"):
        return D.load_slpdb(ROOT / "data" / "raw" / "slpdb", arg)
    return D.load_challenge2018(ROOT / "data" / "raw" / "challenge2018", arg)


def score(bundle, df):
    X = df.reindex(columns=bundle["features"]).to_numpy(float)
    p = bundle["model"].predict_proba(X)[:, 1]
    return p, (p >= bundle["threshold"]).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("--models_dir", default=str(ROOT / "models"))
    ap.add_argument("--out_dir", default=str(ROOT / "predictions"))
    a = ap.parse_args()
    n = load_night(a.record)
    md, out = Path(a.models_dir), Path(a.out_dir)
    out.mkdir(exist_ok=True)

    cr = joblib.load(md / "cardiac_response.joblib")
    ev = F.event_table(n)
    if len(ev):
        ev["p_high_response"], ev["pred_high_response"] = score(cr, ev)
        ev["true_high_response"] = (ev.dhr >= cr["label_cut"]).astype(int)
        cols = ["onset", "end", "type", "duration", "dhr", "desat", "p_high_response",
                "pred_high_response", "true_high_response"]
        ev[cols].to_csv(out / f"{n.record}_events.csv", index=False)
        acc = (ev.pred_high_response == ev.true_high_response).mean()
        print(f"{len(ev)} events scored; agreement with measured high/low response {acc:.2f}")

    af = joblib.load(md / "apnea_forecast.joblib")
    w = F.window_table(n, horizon=30.0)
    if len(w):
        w["p_apnea_next30s"], w["alarm"] = score(af, w)
        w[["t", "y", "p_apnea_next30s", "alarm"]].rename(columns={"y": "event_followed"}).to_csv(
            out / f"{n.record}_risk.csv", index=False)
        print(f"{len(w)} windows scored; mean risk {w.p_apnea_next30s.mean():.2f}; "
              f"alarms {int(w.alarm.sum())}, of which followed by an event {int((w.alarm & w.y).sum())}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
