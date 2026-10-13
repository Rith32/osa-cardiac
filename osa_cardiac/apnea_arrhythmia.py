"""
Do apneas trigger nocturnal arrhythmias, and which ones?

1. segment_table()   90-s segments of sleep, labelled
                       exposed = 1  "hazard" segment right after an obstructive apnea/hypopnea
                                    ([end, end + 90 s], cut at the next event's onset)
                       exposed = 0  control sleep >= 120 s away from any respiratory event
                     with ectopic beat counts (BeatNet), the number of usable beats, sleep stage and,
                     for hazard segments, what the event looked like (EEG arousal, desaturation,
                     heart-rate surge, type, duration). Segments overlapping AF are dropped
                     (irregular AF beats would be counted as ectopic).

2. trigger_models()  Poisson GEE (robust to repeated measures within a person):
                       ectopic ~ exposed + stage, offset log(beats)
                       -> rate ratio = how many times more ectopic beats right after an apnea
                     and an effect-modifier model: does an EEG arousal or a >= 4 % desaturation at
                     the end of the apnea raise the rate further?
                     Within-person comparison: every person is their own control, so fixed traits
                     (age, sex, heart disease, medication) cannot explain the rate ratio.

3. event_sequences() + EventNet: a neural network that sees the 90 s up to the end of an apnea
                     (heart rate, 5 EEG bands, SpO2) and predicts an ectopic beat in the next 90 s;
                     compared to logistic regression and to "prior ectopy only", with/without EEG.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datasets import Night
from .features import BAND_NAMES, TARGET_TYPES, _seg, event_table, stage_at
from .signals import GRID_HZ

HAZARD, GUARD, SEG = 90.0, 120.0, 90.0
SEQ_S = 90.0                              # input length for EventNet (s before event end)


def _count(ann: dict, t0: float, t1: float) -> tuple[int, int, int]:
    b, c = ann["beat_t"], ann["beat_cls"]
    m = (b >= t0) & (b < t1)
    cm = c[m]
    return int((cm == 2).sum()), int((cm == 1).sum()), int((cm >= 0).sum())


def _af_mask(ann: dict, t0: float, t1: float) -> bool:
    t, p = ann["af_t"], ann["af_p"].astype(float)
    m = (t >= t0) & (t <= t1 + 30)
    return bool((p[m] >= 0.5).any())


def segment_table(n: Night, ann: dict) -> pd.DataFrame:
    on, off, typ = n.ev_onset, n.ev_end, n.ev_type
    ev = event_table(n, require_clean_pre=False)
    rows = []
    for _, e in ev.iterrows():
        nxt = on[on > e.end]
        t1 = min(e.end + HAZARD, nxt.min() if nxt.size else np.inf, n.duration_s)
        if t1 - e.end < 20 or _af_mask(ann, e.end, t1):
            continue
        v, s, nb = _count(ann, e.end, t1)
        if nb < 10:
            continue
        rows.append({"subject": n.subject, "record": n.record, "exposed": 1, "t0": e.end,
                     "dur": t1 - e.end, "n_v": v, "n_s": s, "n_beats": nb,
                     "stage": stage_at(n, e.end), "cortical": e.cortical, "desat": e.desat,
                     "dhr": e.dhr, "type": e.type, "event_dur": e.duration,
                     "event_onset": e.onset})
    # control segments
    excl = np.zeros(int(n.duration_s) + 1, bool)
    for a, b in zip(on, off):
        excl[max(0, int(a - GUARD)):int(b + GUARD) + 1] = True
    for t0 in np.arange(0, n.duration_s - SEG, SEG):
        t1 = t0 + SEG
        if excl[int(t0):int(t1)].any():
            continue
        st0, st1 = stage_at(n, t0), stage_at(n, t1 - 1)
        if st0 not in (1, 2, 3, 4) or st1 not in (1, 2, 3, 4) or _af_mask(ann, t0, t1):
            continue
        v, s, nb = _count(ann, t0, t1)
        if nb < 30:
            continue
        rows.append({"subject": n.subject, "record": n.record, "exposed": 0, "t0": t0, "dur": SEG,
                     "n_v": v, "n_s": s, "n_beats": nb, "stage": st0})
    return pd.DataFrame(rows)


def trigger_models(seg: pd.DataFrame, outcome: str = "n_ect") -> dict:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = seg.copy()
    d["n_ect"] = d.n_v + d.n_s
    d["rem"] = (d.stage == 4).astype(int)
    d["n3"] = (d.stage == 3).astype(int)
    d["logb"] = np.log(d.n_beats)
    # only people who have at least one ectopic beat contribute information to a within-person RR
    keep = d.groupby("subject")[outcome].transform("sum") > 0
    d = d[keep]
    res = {"n_subjects": int(d.subject.nunique()), "n_hazard": int(d.exposed.sum()),
           "n_control": int((d.exposed == 0).sum()),
           "crude_rate_per_1000_beats": {
               "after_apnea": float(1000 * d[d.exposed == 1][outcome].sum() / d[d.exposed == 1].n_beats.sum()),
               "control_sleep": float(1000 * d[d.exposed == 0][outcome].sum() / d[d.exposed == 0].n_beats.sum())}}
    if d.subject.nunique() < 5:
        return res
    fam, cov = sm.families.Poisson(), sm.cov_struct.Exchangeable()

    def fit(formula, data):
        m = smf.gee(formula, "subject", data, family=fam, cov_struct=cov, offset=data.logb).fit()
        ci = m.conf_int()
        return {k: {"rate_ratio": float(np.exp(m.params[k])), "ci95": [float(np.exp(ci.loc[k, 0])),
                    float(np.exp(ci.loc[k, 1]))], "p": float(m.pvalues[k])}
                for k in m.params.index if k != "Intercept"}

    res["main"] = fit(f"{outcome} ~ exposed + rem + n3", d)
    h = d[d.exposed == 1]
    cut = float(np.nanmedian(h.cortical))
    d["after_arousal"] = ((d.exposed == 1) & (d.cortical >= cut)).astype(int)
    d["after_desat4"] = ((d.exposed == 1) & (d.desat >= 4)).astype(int)
    res["effect_modifiers"] = fit(f"{outcome} ~ exposed + after_arousal + after_desat4 + rem + n3",
                                  d.dropna(subset=["n_beats"]))
    res["effect_modifiers"]["_definition"] = {
        "after_arousal": f"EEG alpha+beta jump at event end >= median ({cut:.3f} log10 units)",
        "after_desat4": "SpO2 drop >= 4 %"}
    return res


# --------------------------------------------------------------------------- #
# EventNet: predict post-apnea ectopy from the multimodal 90 s before the event ends
# --------------------------------------------------------------------------- #
def event_sequences(n: Night, ann: dict, seg: pd.DataFrame):
    """Returns X [n_events, 7, 180] (HR, 5 EEG bands, SpO2; each relative to the previous 10 min),
    scalars [n_events, 5] (log prior ectopy rate, REM, N3, event duration, desaturation; all known
    by the end of the event - nothing from the hazard window is used),
    y [n_events] = any ectopic beat in the hazard window."""
    h = seg[(seg.exposed == 1) & (seg.record == n.record)]
    L = int(SEQ_S * GRID_HZ)
    logbp = np.log10(n.eeg_bp + 1e-12)
    chans = np.column_stack([n.hr, logbp, n.spo2])                     # [grid, 7]
    X, S, y, keep = [], [], [], []
    for _, e in h.iterrows():
        seq = _seg(chans, e.t0 - SEQ_S, e.t0)
        ref = _seg(chans, e.t0 - SEQ_S - 600, e.t0 - SEQ_S)
        if len(seq) != L or len(ref) < 100:
            continue
        with np.errstate(all="ignore"):
            base = np.nanmedian(ref, 0)
        z = seq - np.where(np.isfinite(base), base, 0)
        z[:, 0] /= 10.0                                                  # bpm -> ~unit scale
        z[:, 6] /= 5.0                                                   # % SpO2
        valid = np.isfinite(z)
        if valid[:, 0].mean() < 0.7:
            continue
        z = np.where(valid, z, 0.0)
        v, s, nb = _count(ann, e.t0 - 600, e.t0)
        X.append(z.T.astype(np.float32))
        S.append([np.log1p(1000 * (v + s) / max(nb, 1)), float(e.stage == 4), float(e.stage == 3),
                  e.event_dur / 60.0, float(e.desat) / 5.0 if np.isfinite(e.desat) else 0.0])
        y.append(int(e.n_v + e.n_s > 0))
        keep.append(e.name)
    return (np.array(X, np.float32).reshape(-1, 7, L), np.array(S, np.float32).reshape(-1, 5),
            np.array(y, int), keep)


def build_eventnet(n_ch: int = 7, n_scalar: int = 5):
    import torch
    import torch.nn as nn

    class EventNet(nn.Module):
        """Two-stage temporal CNN over the multimodal sequence + scalar context."""
        def __init__(self):
            super().__init__()
            self.seq = nn.Sequential(
                nn.Conv1d(n_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(64 + n_scalar, 32), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(32, 1))

        def forward(self, x, s):
            h = self.seq(x)
            return self.head(torch.cat([h.mean(2), h.amax(2), s], 1)).squeeze(1)

    return EventNet()
