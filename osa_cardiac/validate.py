"""
How well do the models agree with expert labels on a dataset they have never seen?

validate_record(path, model)   one WFDB record with expert beat (and optionally rhythm) labels
validate_folder(folder, model) every such record in a folder -> per-record table + pooled summary

The deployed pipeline is tested end to end: our own beat detector finds the beats, BeatNet
labels them, AFNet flags AF. Detected beats are matched to expert beats within 150 ms.
  beat detection     sensitivity / positive predictive value of finding the heartbeats
  beat classes       sensitivity / PPV per class (N, S = supraventricular, V = ventricular)
  AF                 per 30-s segment: AF if >50% of it is expert-labelled AF
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import arrhythmia as A
from .loaders import load_wfdb, reference_labels

CLASSES = ["N", "S", "V"]


def _match(ref_t: np.ndarray, det_t: np.ndarray, tol: float = 0.15):
    """Greedy nearest matching; returns (ref_idx, det_idx) pairs."""
    j = np.clip(np.searchsorted(det_t, ref_t), 1, len(det_t) - 1)
    cand = np.where(np.abs(det_t[j - 1] - ref_t) <= np.abs(det_t[j] - ref_t), j - 1, j)
    ok = np.abs(det_t[cand] - ref_t) <= tol
    ri, di = np.flatnonzero(ok), cand[ok]
    _, first = np.unique(di, return_index=True)          # each detected beat matched once
    return ri[first], di[first]


def validate_record(path: str | Path, model) -> dict | None:
    path = Path(path)
    ref = reference_labels(path)
    if ref is None or len(ref["beat_t"]) < 50:
        return None
    n, ecg = load_wfdb(path)
    ann = A.annotate_night(ecg, n.beats, model.beatnet, model.afnet)
    det_t, det_c = ann["beat_t"], ann["beat_cls"]
    ri, di = _match(ref["beat_t"], det_t)
    r = {"record": path.name, "annotator": ref["annotator"], "hours": n.duration_s / 3600,
         "expert_beats": int(len(ref["beat_t"])), "detected_beats": int(len(det_t)),
         "beat_detection_sensitivity": len(ri) / len(ref["beat_t"]),
         "beat_detection_ppv": len(di) / max(len(det_t), 1)}
    y, p = ref["beat_cls"][ri], det_c[di]
    keep = (y >= 0) & (p >= 0)
    y, p = y[keep], p[keep]
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, p), 1)
    r["confusion"] = cm
    for k, c in enumerate(CLASSES):
        r[f"expert_{c}"] = int(cm[k].sum())
    # AF per 30-s segment
    if ref["has_rhythm"] and len(ann["af_t"]):
        seg = np.arange(0, n.duration_s - 30, 30)
        truth = np.array([sum(max(0, min(b, s + 30) - max(a, s)) for a, b in ref["af_intervals"]) > 15
                          for s in seg])
        pt, pp = ann["af_t"], ann["af_p"].astype(float)
        prob = np.array([pp[(pt >= s) & (pt < s + 30)].max() if ((pt >= s) & (pt < s + 30)).any() else np.nan
                         for s in seg])
        ok = np.isfinite(prob)
        r["af_segments"] = int(ok.sum())
        r["af_truth"], r["af_prob"] = truth[ok], prob[ok]
    return r


def summarize(results: list[dict]) -> tuple[pd.DataFrame, dict]:
    rows, cm = [], np.zeros((3, 3), int)
    af_t, af_p = [], []
    for r in results:
        cm += r["confusion"]
        row = {k: v for k, v in r.items() if k not in ("confusion", "af_truth", "af_prob")}
        c = r["confusion"]
        for k, name in ((2, "V"), (1, "S")):
            row[f"{name}_sensitivity"] = c[k, k] / c[k].sum() if c[k].sum() else np.nan
            row[f"{name}_ppv"] = c[k, k] / c[:, k].sum() if c[:, k].sum() else np.nan
        if "af_truth" in r:
            af_t.append(r["af_truth"]); af_p.append(r["af_prob"])
            row["af_expert_pct"] = 100 * r["af_truth"].mean() if len(r["af_truth"]) else np.nan
            row["af_detected_pct"] = 100 * (r["af_prob"] >= 0.5).mean() if len(r["af_prob"]) else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    pooled = {"records": len(results), "hours": float(table.hours.sum()) if len(table) else 0,
              "expert_beats": int(table.expert_beats.sum()) if len(table) else 0,
              "beat_detection_sensitivity": float(np.average(table.beat_detection_sensitivity, weights=table.expert_beats)) if len(table) else None,
              "beat_detection_ppv": float(np.average(table.beat_detection_ppv, weights=table.detected_beats)) if len(table) else None,
              "confusion_rows_expert_cols_model": cm.tolist(),
              "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else None}
    for k, c in enumerate(CLASSES):
        pooled[f"{c}_expert_beats"] = int(cm[k].sum())
        pooled[f"{c}_sensitivity"] = float(cm[k, k] / cm[k].sum()) if cm[k].sum() else None
        pooled[f"{c}_ppv"] = float(cm[k, k] / cm[:, k].sum()) if cm[:, k].sum() else None
    if af_t:
        t, p = np.concatenate(af_t), np.concatenate(af_p)
        pooled["af_segments"] = int(len(t))
        pooled["af_expert_segments"] = int(t.sum())
        if t.any() and not t.all():
            pooled["af_auroc"] = float(roc_auc_score(t, p))
        pooled["af_sensitivity"] = float((p[t] >= 0.5).mean()) if t.any() else None
        pooled["af_specificity"] = float((p[~t] < 0.5).mean()) if (~t).any() else None
    return table, pooled


def find_records(folder: str | Path) -> list[Path]:
    """Every WFDB record in folder (recursively) that has a signal file and an annotation file."""
    from .loaders import BEAT_ANNOTATORS
    recs = []
    for hea in sorted(Path(folder).rglob("*.hea")):
        stem = hea.with_suffix("")
        has_sig = any(stem.with_suffix(s).exists() for s in (".dat", ".mat", ".edf"))
        has_ann = any(stem.with_suffix(f".{e}").exists() for e in BEAT_ANNOTATORS)
        if has_sig and has_ann:
            recs.append(stem)
    return recs


def validate_folder(folder: str | Path, model, progress=None) -> tuple[pd.DataFrame, dict]:
    recs = find_records(folder)
    results = []
    for k, rec in enumerate(recs):
        try:
            r = validate_record(rec, model)
            if r:
                results.append(r)
        except Exception as e:                           # keep going; report the failure
            print(f"skip {rec.name}: {e}")
        if progress:
            progress((k + 1) / len(recs), rec.name)
    return summarize(results)
