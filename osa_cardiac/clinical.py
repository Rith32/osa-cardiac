"""
Cardiologist-facing summary of one recording: Holter-style metrics, arrhythmia episodes,
their timing relative to apneas, and transparent risk flags.

Every flag states the rule that produced it. Thresholds follow common clinical
conventions (cited in `FLAG_RULES`) but are screening cut-offs for review, not
diagnoses; the beat and AF labels come from BeatNet/AFNet and must be confirmed on
the ECG strips.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datasets import EPOCH_S, Night
from .features import TARGET_TYPES, stage_at
from .signals import clean_rr

POST_APNEA_S = 90.0
FLAG_RULES = {
    "nsvt": "≥3 consecutive ventricular beats at >100 bpm (non-sustained VT definition)",
    "pvc_burden_high": "ventricular ectopic burden ≥10% of beats (level linked to PVC-induced cardiomyopathy)",
    "pvc_frequent": "≥30 ventricular ectopic beats per hour (frequent PVCs, Lown grade ≥2)",
    "af": "atrial-fibrillation-like rhythm lasting ≥30 s (standard AF episode length)",
    "af_short": "atrial-fibrillation-like rhythm, all episodes <30 s",
    "pause3": "pause ≥3 s between beats",
    "pause2": "pause 2-3 s between beats",
    "brady": "heart rate <40 bpm for ≥10 consecutive beats",
    "svt": "≥3 consecutive supraventricular ectopic beats at >100 bpm",
    "apnea_linked": "ectopic beats significantly more frequent in the 90 s after apneas than in apnea-free sleep (95% CI above 1)",
    "osa_severe": "obstructive AHI ≥30 events/h (severe OSA)",
    "osa_moderate": "obstructive AHI 15-30 events/h (moderate OSA)",
    "hypoxemia": "≥10% of sleep with SpO2 <90% (no universal cut-off; flagged for context)",
    "rhythm_score": "heart-disease rhythm score ≥0.5 (night-time rhythm resembles heart-failure / sudden-death recordings)",
    "quality": "≥20% of beats unreadable (noise); results less reliable",
}
LEVELS = {"review": 0, "watch": 1, "info": 2}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end_exclusive) index pairs of consecutive True values."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _near_apnea(t: float, n: Night, window: float = POST_APNEA_S) -> float | None:
    """Seconds since the most recent apnea/hypopnea ended (None if none in the window)."""
    m = np.isin(n.ev_type, TARGET_TYPES) & (n.ev_end <= t) & (n.ev_end >= t - window)
    return float(t - n.ev_end[m].max()) if m.any() else None


def pause_is_real(ecg125: np.ndarray | None, bt: np.ndarray, i: int) -> bool:
    """Is the gap between beats i-1 and i a real pause rather than signal loss or missed beats?

    (a) dropout: a real pause keeps the ECG's normal low-level noise; a lost signal is
        smooth/flat (its sample-to-sample texture falls far below the surrounding ECG's).
    (b) missed beats: a deflection inside the gap at least 40% of the typical R-wave height.
    Typical R height is the median over the detected beats nearby, so a large movement
    artefact cannot inflate it."""
    if ecg125 is None:
        return True
    from .datasets import ECG_FS
    a, b = int((bt[i - 1] + 0.25) * ECG_FS), int((bt[i] - 0.15) * ECG_FS)
    if b - a < ECG_FS:
        return True
    x = ecg125.astype(float)
    near = bt[(bt > bt[i - 1] - 15) & (bt < bt[i] + 15)]
    idx = np.round(near * ECG_FS).astype(int)
    idx = idx[(idx > 3) & (idx < len(x) - 3)]
    if len(idx) < 4:
        return False
    base = np.median(x[max(0, a - 10 * ECG_FS):min(len(x), b + 10 * ECG_FS)])
    r_amp = np.median([np.abs(x[j - 3:j + 4] - base).max() for j in idx])
    gap = x[a:b]
    if np.abs(gap - np.median(gap)).max() > 0.4 * r_amp:
        return False                                    # beat-sized deflection: missed beats
    def texture(seg):                                   # typical sample-to-sample variation
        d = np.abs(np.diff(seg))
        return np.median(d) if len(d) else 0.0
    ctx = np.concatenate([x[max(0, a - 6 * ECG_FS):a - int(0.3 * ECG_FS)],
                          x[b + int(0.3 * ECG_FS):min(len(x), b + 6 * ECG_FS)]])
    mid = gap[len(gap) // 4: 3 * len(gap) // 4]
    if texture(mid) < 0.1 * texture(ctx):
        return False                                    # unnaturally smooth: signal lost
    return True


def _merge(intervals: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    out = []
    for a, b in sorted(intervals):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def episodes(n: Night, ann: dict, ecg125: np.ndarray | None = None) -> pd.DataFrame:
    """One row per arrhythmia episode: type, start, end, beats, rate, after-apnea timing.
    AF windows separated by <60 s are merged into one episode; pauses are checked against
    the ECG so lost signal or missed beats are not reported as pauses."""
    bt, c = ann["beat_t"], ann["beat_cls"]
    rows = []
    rr = np.diff(bt)
    for code, name, min_len in ((2, "ventricular run", 3), (1, "supraventricular run", 3)):
        for a, b in _runs(c == code):
            k = b - a
            if k == 2 and code == 2:
                rows.append({"type": "ventricular couplet", "start": bt[a], "end": bt[b - 1], "beats": 2})
            elif k >= min_len:
                rate = 60.0 / np.mean(rr[a:b - 1]) if b - 1 > a else np.nan
                kind = ("NSVT" if code == 2 and rate > 100 else
                        "SVT run" if code == 1 and rate > 100 else name)
                rows.append({"type": kind, "start": bt[a], "end": bt[b - 1], "beats": k, "rate_bpm": rate})
    # bigeminy: >=3 alternations N-V-N-V-N-V
    i, big = 1, []
    while i < len(c) - 1:
        j = i
        while j + 1 < len(c) and c[j] == 2 and c[j - 1] == 0:
            j += 2
        if (j - i) // 2 >= 3:
            big.append((i - 1, min(j - 1, len(c) - 1)))
            i = j
        else:
            i += 1
    for a, b in big:
        rows.append({"type": "ventricular bigeminy", "start": bt[a], "end": bt[b], "beats": b - a + 1})
    # AF episodes from AFNet windows
    t_end, p = ann["af_t"], ann["af_p"].astype(float)
    if len(t_end):
        win_s = 64 * float(np.median(rr)) if len(rr) else 0.0     # each AFNet window spans 64 RR
        spans = [(max(0.0, t_end[a] - win_s), float(t_end[b - 1])) for a, b in _runs(p >= 0.5)]
        for start, end in _merge(spans, 60.0):
            rows.append({"type": "AF-like rhythm", "start": start, "end": end,
                         "beats": int(np.sum((bt >= start) & (bt <= end)))})
    for i in np.flatnonzero(np.diff(bt) > 2.0) + 1:
        gap = float(bt[i] - bt[i - 1])
        if gap > 15 or not pause_is_real(ecg125, bt, i):
            continue                                    # >15 s or failed ECG check: signal problem
        rows.append({"type": "pause ≥3 s" if gap >= 3 else "pause 2-3 s", "start": float(bt[i - 1]),
                     "end": float(bt[i]), "beats": 0, "length_s": gap})
    for t in ann["brady_t"]:
        rows.append({"type": "bradycardia <40 bpm", "start": t, "end": t, "beats": 10})
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["type", "start", "end", "beats", "duration_s", "stage",
                                     "after_apnea", "s_after_apnea_end"])
    df["duration_s"] = df.end - df.start
    df["stage"] = [{-1: "unscored", 0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}[stage_at(n, t)]
                   for t in df.start]
    # numeric even when no episode follows an apnea (all missing), so it can be rounded/sorted
    df["s_after_apnea_end"] = pd.to_numeric(pd.Series([_near_apnea(t, n) for t in df.start], index=df.index),
                                            errors="coerce").astype(float)
    df["after_apnea"] = df.s_after_apnea_end.notna()
    return df.sort_values("start").reset_index(drop=True)


def holter_metrics(n: Night, ann: dict, ep: pd.DataFrame) -> dict:
    bt, c = ann["beat_t"], ann["beat_cls"]
    rec_h = n.duration_s / 3600
    sleep = np.isin(n.stages, [1, 2, 3, 4])
    sleep_h = sleep.sum() * EPOCH_S / 3600
    t_mid, rr = clean_rr(bt)
    minute = pd.Series(60 / rr, index=(t_mid // 60).astype(int)).groupby(level=0).median() if len(rr) else pd.Series(dtype=float)
    readable = c >= 0
    nb = max(int(readable.sum()), 1)
    d = np.diff(rr) if len(rr) > 1 else np.array([np.nan])
    afp = ann["af_p"].astype(float)
    af_ep = ep[ep.type == "AF-like rhythm"] if len(ep) else ep
    m = {
        "recording_h": rec_h, "sleep_h": sleep_h if sleep.any() else None,
        "beats_total": int(len(c)), "beats_unreadable_pct": 100 * float((~readable).mean()) if len(c) else 0.0,
        "hr_mean": float(60 / rr.mean()) if len(rr) else None,
        "hr_min_1min": float(minute.min()) if len(minute) else None,
        "hr_max_1min": float(minute.max()) if len(minute) else None,
        "sdnn_ms": float(np.std(rr) * 1000) if len(rr) else None,
        "rmssd_ms": float(np.sqrt(np.nanmean(d ** 2)) * 1000) if len(rr) > 1 else None,
        "ventricular_beats": int((c == 2).sum()), "ventricular_burden_pct": 100 * float((c == 2).sum()) / nb,
        "ventricular_per_h": float((c == 2).sum()) / rec_h,
        "supraventricular_beats": int((c == 1).sum()), "supraventricular_burden_pct": 100 * float((c == 1).sum()) / nb,
        "supraventricular_per_h": float((c == 1).sum()) / rec_h,
        "couplets": int((ep.type == "ventricular couplet").sum()) if len(ep) else 0,
        "nsvt_runs": int((ep.type == "NSVT").sum()) if len(ep) else 0,
        "longest_v_run_beats": int(ep[ep.type.isin(["NSVT", "ventricular run"])].beats.max())
        if len(ep) and ep.type.isin(["NSVT", "ventricular run"]).any() else 0,
        "bigeminy_episodes": int((ep.type == "ventricular bigeminy").sum()) if len(ep) else 0,
        "svt_runs": int((ep.type == "SVT run").sum()) if len(ep) else 0,
        "af_burden_pct": 100 * float(af_ep.duration_s.sum() / n.duration_s) if len(af_ep) else 0.0,
        "af_episodes_30s": int((af_ep.duration_s >= 30).sum()) if len(af_ep) else 0,
        "af_longest_min": float(af_ep.duration_s.max() / 60) if len(af_ep) else 0.0,
        "pauses_2s": int(ep.type.str.startswith("pause").sum()) if len(ep) else 0,
        "pauses_3s": int((ep.type == "pause ≥3 s").sum()) if len(ep) else 0,
        "longest_pause_s": float(ep.loc[ep.type.str.startswith("pause"), "length_s"].max())
        if len(ep) and ep.type.str.startswith("pause").any() else None,
        "brady_runs": int((ep.type == "bradycardia <40 bpm").sum()) if len(ep) else 0,
    }
    return m


def sleep_metrics(n: Night, subject_summary: dict) -> dict:
    s = subject_summary
    scored = bool(np.isin(n.stages, [0, 1, 2, 3, 4]).any())
    has_events = len(n.ev_onset) > 0
    oahi = s["oahi"] if scored and has_events and np.isfinite(s["oahi"]) else None
    sp = n.spo2[np.isfinite(n.spo2)]
    return {"sleep_scored": scored, "apneas_scored": has_events,
            "obstructive_ahi": oahi, "ahi_all": s["ahi"] if oahi is not None else None,
            "severity": (None if oahi is None else "none" if oahi < 5 else "mild" if oahi < 15
                         else "moderate" if oahi < 30 else "severe"),
            "t90_pct": float(s["t90"]) if sp.size and np.isfinite(s["t90"]) else None,
            "min_spo2": float(sp.min()) if sp.size else None,
            "n_obstructive_events": int(np.isin(n.ev_type, TARGET_TYPES).sum())}


def apnea_link(seg: pd.DataFrame) -> dict:
    """Per-patient rate ratio of ectopy after apneas vs apnea-free sleep with a Poisson CI."""
    if seg is None or not len(seg) or seg.exposed.nunique() < 2:
        return {}
    out = {}
    for col, name in (("n_v", "ventricular"), ("n_s", "supraventricular"), (None, "any")):
        a_cnt = seg[seg.exposed == 1][col].sum() if col else (seg[seg.exposed == 1][["n_v", "n_s"]].sum().sum())
        b_cnt = seg[seg.exposed == 0][col].sum() if col else (seg[seg.exposed == 0][["n_v", "n_s"]].sum().sum())
        a_n, b_n = seg[seg.exposed == 1].n_beats.sum(), seg[seg.exposed == 0].n_beats.sum()
        r = {"after_apnea_per_1000": 1000 * a_cnt / max(a_n, 1), "apnea_free_per_1000": 1000 * b_cnt / max(b_n, 1),
             "after_apnea_count": int(a_cnt), "apnea_free_count": int(b_cnt)}
        if a_cnt > 0 and b_cnt > 0:
            rr = (a_cnt / a_n) / (b_cnt / b_n)
            se = np.sqrt(1 / a_cnt + 1 / b_cnt)
            r.update({"rate_ratio": float(rr), "ci95": [float(rr * np.exp(-1.96 * se)), float(rr * np.exp(1.96 * se))]})
        out[name] = r
    return out


def flags(holter: dict, sleep: dict, link: dict, rhythm_score: float | None, ep: pd.DataFrame) -> list[dict]:
    """Ordered list of {level, title, rule, evidence}."""
    F = []

    def add(level, key, title, evidence):
        F.append({"level": level, "key": key, "title": title, "rule": FLAG_RULES[key], "evidence": evidence})

    h = holter
    if h["nsvt_runs"]:
        add("review", "nsvt", "Non-sustained ventricular tachycardia",
            f"{h['nsvt_runs']} run(s); longest {h['longest_v_run_beats']} beats")
    if h["ventricular_burden_pct"] >= 10:
        add("review", "pvc_burden_high", "High ventricular ectopic burden", f"{h['ventricular_burden_pct']:.1f}% of beats")
    elif h["ventricular_per_h"] >= 30:
        add("watch", "pvc_frequent", "Frequent ventricular ectopic beats", f"{h['ventricular_per_h']:.0f} per hour")
    if h["af_episodes_30s"]:
        add("review", "af", "Atrial-fibrillation-like rhythm",
            f"{h['af_episodes_30s']} episode(s) ≥30 s; burden {h['af_burden_pct']:.1f}%; longest {h['af_longest_min']:.1f} min")
    elif h["af_burden_pct"] > 0:
        add("info", "af_short", "Brief AF-like irregularity", f"{h['af_burden_pct']:.1f}% of rhythm windows")
    if h["pauses_3s"]:
        add("review", "pause3", "Pauses ≥3 s", f"{h['pauses_3s']}; longest {h['longest_pause_s']:.1f} s")
    elif h["pauses_2s"]:
        add("watch", "pause2", "Pauses 2-3 s", f"{h['pauses_2s']}")
    if h["brady_runs"]:
        add("watch", "brady", "Sustained bradycardia", f"{h['brady_runs']} run(s); minimum 1-min HR {h['hr_min_1min']:.0f} bpm")
    if h["svt_runs"]:
        add("watch", "svt", "Supraventricular tachycardia runs", f"{h['svt_runs']} run(s)")
    lk = link.get("any", {})
    if lk.get("ci95") and lk["ci95"][0] > 1:
        n_after = int(ep.after_apnea.sum()) if len(ep) else 0
        add("watch", "apnea_linked", "Ectopy linked to apneas",
            f"{lk['rate_ratio']:.1f}x more ectopic beats after apneas (95% CI {lk['ci95'][0]:.1f}-{lk['ci95'][1]:.1f}); "
            f"{n_after} arrhythmia episode(s) began within 90 s of an apnea")
    if sleep["severity"] == "severe":
        add("watch", "osa_severe", "Severe obstructive sleep apnea", f"obstructive AHI {sleep['obstructive_ahi']:.0f}/h")
    elif sleep["severity"] == "moderate":
        add("info", "osa_moderate", "Moderate obstructive sleep apnea", f"obstructive AHI {sleep['obstructive_ahi']:.0f}/h")
    if sleep["t90_pct"] is not None and sleep["t90_pct"] >= 10:
        add("info", "hypoxemia", "Prolonged low oxygen", f"{sleep['t90_pct']:.0f}% of the night with SpO2 <90%")
    if rhythm_score is not None and rhythm_score >= 0.5:
        add("watch", "rhythm_score", "Heart-disease-like night rhythm", f"score {rhythm_score:.2f}")
    if h["beats_unreadable_pct"] >= 20:
        add("info", "quality", "Low ECG quality", f"{h['beats_unreadable_pct']:.0f}% of beats unreadable")
    return sorted(F, key=lambda f: LEVELS[f["level"]])
