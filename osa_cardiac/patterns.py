"""
Aim 3 (exploratory): event-locked neural/cardiac dynamics and cardiac-response phenotypes.

* event_locked()     HR and EEG (alpha+beta) trajectories aligned to event TERMINATION
                     (-60 s .. +30 s, 1 Hz), each relative to its own pre-event baseline
* cluster_phenotypes()  k-means on HR trajectories -> response phenotypes; k by silhouette
* eeg_hr_lag()       per-event lag between cortical activation and HR acceleration
                     (positive = EEG change precedes HR change)
* determinants()     mixed model: dHR ~ desat + duration + cortical + type + stage + (1|subject)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .datasets import Night
from .features import BAND_NAMES, _seg, _smooth, _valid_frac
from .signals import GRID_HZ

PRE, POST = 60, 30
LAGS = np.arange(-10, 11)          # seconds


def _interp_nan(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.all() or ok.sum() < 2:
        return x
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])


def event_locked(nights: dict[str, Night], events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (hr_traj [n, 91], eeg_traj [n, 91], keep_mask [len(events)])."""
    hr_t, eeg_t, keep = [], [], []
    cache = {}
    for _, e in events.iterrows():
        n = nights[e.record]
        if e.record not in cache:
            ab = np.log10(n.eeg_bp[:, BAND_NAMES.index("alpha")]
                          + n.eeg_bp[:, BAND_NAMES.index("beta")] + 1e-12)
            cache[e.record] = (_smooth(n.hr, 3.0), _smooth(ab, 3.0))
        hr_s, ab_s = cache[e.record]
        step = int(GRID_HZ)                                   # 2 Hz -> 1 Hz
        h = _seg(hr_s, e.end - PRE, e.end + POST + 1)[::step][:PRE + POST + 1]
        a = _seg(ab_s, e.end - PRE, e.end + POST + 1)[::step][:PRE + POST + 1]
        ok = (len(h) == PRE + POST + 1 and _valid_frac(h) > 0.8 and _valid_frac(a) > 0.8)
        keep.append(ok)
        if ok:
            pre_n = int(e.duration) + 20                      # baseline = 20 s before onset
            bl = slice(max(0, PRE - pre_n), max(1, PRE - int(e.duration)))
            h, a = _interp_nan(h), _interp_nan(a)
            hr_t.append(h - np.nanmean(h[bl]))
            eeg_t.append(a - np.nanmean(a[bl]))
    return np.array(hr_t), np.array(eeg_t), np.array(keep, bool)


def cluster_phenotypes(hr_traj: np.ndarray, k_range=range(2, 6), seed: int = 0):
    best = None
    for k in k_range:
        km = KMeans(k, n_init=20, random_state=seed).fit(hr_traj)
        s = silhouette_score(hr_traj, km.labels_, sample_size=min(5000, len(hr_traj)),
                             random_state=seed)
        if best is None or s > best[1]:
            best = (km, s, k)
    km, s, k = best
    # order clusters by response size so cluster 0 = smallest HR surge
    peak = km.cluster_centers_[:, PRE - 5:].max(1)
    order = np.argsort(peak)
    remap = np.empty_like(order)
    remap[order] = np.arange(k)
    return remap[km.labels_], km.cluster_centers_[order], {"k": int(k), "silhouette": float(s)}


def cluster_profile(ev: pd.DataFrame, labels: np.ndarray) -> tuple[pd.DataFrame, dict]:
    ev = ev.assign(cluster=labels)
    cols = ["dhr", "hr_dip", "desat", "cortical", "arousal", "duration", "hr_baseline",
            "eeg_rel_alpha", "eeg_rel_beta", "eeg_rel_delta", "eeg_d_alpha", "eeg_d_beta",
            "ecg_rmssd", "ecg_sdnn"]
    cols = [c for c in cols if c in ev]
    prof = ev.groupby("cluster")[cols].median()
    prof.insert(0, "n_events", ev.groupby("cluster").size())
    prof.insert(1, "n_subjects", ev.groupby("cluster").subject.nunique())
    prof["frac_obstructive"] = ev.groupby("cluster").type.apply(lambda t: (t == "obstructive").mean())
    tests = {}
    for c in cols:
        groups = [g[c].dropna().to_numpy() for _, g in ev.groupby("cluster")]
        if all(len(g) > 5 for g in groups):
            tests[c] = float(kruskal(*groups).pvalue)
    return prof, tests


def eeg_hr_lag(hr_traj: np.ndarray, eeg_traj: np.ndarray) -> dict:
    """Lag (s) maximising the correlation of d(EEG) and d(HR) around termination.
    Positive lag = cortical activation leads the heart-rate rise."""
    win = slice(PRE - 15, PRE + 20)
    lags = []
    for h, a in zip(hr_traj, eeg_traj):
        dh, da = np.diff(h[win]), np.diff(a[win])
        if np.std(dh) < 1e-6 or np.std(da) < 1e-6:
            continue
        cc = []
        for L in LAGS:
            x, y = (da[:len(da) - L], dh[L:]) if L >= 0 else (da[-L:], dh[:len(dh) + L])
            cc.append(np.corrcoef(x, y)[0, 1])
        cc = np.array(cc)
        if np.nanmax(cc) > 0.3:
            lags.append(LAGS[np.nanargmax(cc)])
    lags = np.array(lags)
    res = {"n_events_with_coupling": int(len(lags)), "n_events": int(len(hr_traj))}
    if len(lags) > 10:
        res.update({"median_lag_s": float(np.median(lags)),
                    "iqr_s": [float(np.percentile(lags, 25)), float(np.percentile(lags, 75))],
                    "frac_eeg_leads": float((lags > 0).mean()),
                    "wilcoxon_p": float(wilcoxon(lags[lags != 0]).pvalue) if (lags != 0).sum() > 10 else np.nan})
    return res


def determinants(ev: pd.DataFrame) -> str:
    """Linear mixed model for dHR with a random intercept per subject."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return "statsmodels not installed - skipped (pip install statsmodels)"
    d = ev.dropna(subset=["dhr", "desat", "duration", "cortical"]).copy()
    d["stage"] = np.select([d.cov_stage_REM == 1, d.cov_stage_N3 == 1, d.cov_stage_N1 == 1],
                           ["REM", "N3", "N1"], "N2")
    if d.subject.nunique() < 5:
        return "too few subjects for a mixed model"
    terms = "desat + duration + cortical + C(type, Treatment('hypopnea')) + C(stage, Treatment('N2'))"
    if d.arousal.nunique() > 1:
        terms += " + arousal"
    m = smf.mixedlm(f"dhr ~ {terms}", d, groups=d["subject"]).fit(reml=True)
    return m.summary().as_text()
