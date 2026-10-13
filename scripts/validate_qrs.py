"""
Validate the R-peak detector (osa_cardiac.signals.detect_rpeaks) against the
expert beat annotations shipped with SLPDB. Reports sensitivity / PPV with a
150 ms match window per record and pooled, plus the agreement of the derived
event-level dHR when computed from detected vs reference beats.

  python scripts/validate_qrs.py            (needs: python scripts/prepare_data.py slpdb, both --beats modes)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import datasets as D  # noqa: E402
from osa_cardiac.features import event_table  # noqa: E402
from osa_cardiac.signals import detect_rpeaks  # noqa: E402


def match(ref: np.ndarray, det: np.ndarray, tol: float = 0.15) -> tuple[int, int, int]:
    j = np.searchsorted(det, ref)
    d_prev = np.abs(ref - det[np.clip(j - 1, 0, len(det) - 1)])
    d_next = np.abs(det[np.clip(j, 0, len(det) - 1)] - ref)
    tp = int((np.minimum(d_prev, d_next) <= tol).sum())
    return tp, len(ref) - tp, len(det) - tp


def main(raw=ROOT / "data" / "raw" / "slpdb", cache=ROOT / "data" / "cache"):
    import wfdb
    rows = []
    for r in D.SLPDB_RECORDS:
        path = str(raw / r)
        h = wfdb.rdheader(path)
        ecg_i = [i for i, n in enumerate(h.sig_name) if n.upper().startswith("ECG")][0]
        x = wfdb.rdrecord(path, channels=[ecg_i]).p_signal[:, 0]
        a = wfdb.rdann(path, "ecg")
        ref = np.sort(a.sample[np.isin(a.symbol, list(D._SLPDB_BEATS))] / h.fs)
        det = detect_rpeaks(x, h.fs)
        tp, fn, fp = match(ref, det)
        rows.append({"record": r, "ref_beats": len(ref), "sensitivity": tp / (tp + fn),
                     "ppv": tp / max(tp + fp, 1)})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    tp = (df.sensitivity * df.ref_beats).sum()
    print(f"\nPooled sensitivity {tp / df.ref_beats.sum():.4f}; median per-record PPV {df.ppv.median():.4f}")

    # does the choice of beats change the cardiac outcome?
    ref_n = {n.record: n for n in D.load_cached(cache, "slpdb")}
    det_n = {n.record: n for n in D.load_cached(cache, "slpdb_detector")}
    if ref_n and det_n:
        e1 = pd.concat([event_table(n) for n in ref_n.values()])
        e2 = pd.concat([event_table(n) for n in det_n.values()])
        m = e1.merge(e2, on=["record", "onset"], suffixes=("_ref", "_det"))
        if len(m) > 5:
            r = np.corrcoef(m.dhr_ref, m.dhr_det)[0, 1]
            print(f"dHR from reference vs detected beats: n={len(m)} events, Pearson r={r:.3f}, "
                  f"mean abs diff {np.abs(m.dhr_ref - m.dhr_det).mean():.2f} bpm")
    df.to_csv(ROOT / "results" / "qrs_validation.csv", index=False)


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    main()
