"""
Tables built from cached nights.

event_table()   one row per eligible obstructive/mixed apnea or hypopnea:
                  * cardiac response OUTCOMES (measured during/after the event)
                      dhr          event-related heart-rate response: peak HR in
                                   [end-5 s, end+25 s] minus mean HR in [onset-20 s, onset]
                      hr_dip       bradycardic dip during the event (baseline - min HR)
                      desat        SpO2 desaturation (pre-event median - nadir)
                      cortical     post-event EEG activation: log(alpha+beta power)
                                   post (end..end+15 s) minus pre (onset-20..onset)
                      arousal      scored arousal starting within [end-5 s, end+15 s]
                  * PRE-EVENT PREDICTORS (window [onset-W, onset]; nothing after onset)
                      eeg_*, ecg_*, and covariates (stage, time of night, event history)

window_table()  sliding windows for the apnea-forecasting task:
                  label 1 = an obstructive/mixed apnea or hypopnea starts within
                  `horizon` s after the window end, 0 = no event of any kind starts
                  within horizon+30 s. Windows that overlap any respiratory event
                  are dropped, so a "pre-event" window can never just be the recovery
                  from the previous event.

Feature naming: eeg_* uses only EEG, ecg_* only ECG-derived beats/HR, cov_* neither.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .datasets import EPOCH_S, Night
from .signals import EEG_BANDS, GRID_HZ, clean_rr

TARGET_TYPES = ("obstructive", "mixed", "hypopnea")
BAND_NAMES = list(EEG_BANDS)
warnings.filterwarnings("ignore", category=RuntimeWarning)   # nanmean of all-NaN slices -> NaN


def _idx(t: float) -> int:
    return int(round(t * GRID_HZ))


def _seg(x: np.ndarray, t0: float, t1: float) -> np.ndarray:
    a, b = max(0, _idx(t0)), min(len(x), _idx(t1))
    return x[a:b] if b > a else x[:0]


def _valid_frac(x: np.ndarray) -> float:
    return float(np.isfinite(x).mean()) if len(x) else 0.0


def _smooth(x: np.ndarray, sec: float = 3.0) -> np.ndarray:
    k = max(1, int(sec * GRID_HZ))
    # copy=True: pandas 3 returns a read-only view here, and the next line writes into it
    s = pd.Series(x).rolling(k, center=True, min_periods=1).mean().to_numpy(copy=True)
    s[~np.isfinite(x)] = np.nan
    return s


def stage_at(n: Night, t: float) -> int:
    e = int(t // EPOCH_S)
    return int(n.stages[e]) if 0 <= e < len(n.stages) else -1


# --------------------------------------------------------------------------- #
# Pre-event / pre-window features
# --------------------------------------------------------------------------- #
def window_features(n: Night, t_end: float, win: float, hr_s: np.ndarray | None = None) -> dict:
    """Features of the window [t_end - win, t_end]. Uses only data before t_end."""
    t0 = t_end - win
    f: dict[str, float] = {}

    # ---- EEG -----------------------------------------------------------------
    bp = _seg(n.eeg_bp, t0, t_end)                        # [frames, 5]
    f["eeg_valid"] = _valid_frac(bp[:, 0]) if len(bp) else 0.0
    if len(bp) and f["eeg_valid"] > 0.5:
        tot = np.nansum(bp, 1)
        rel = bp / tot[:, None]
        for j, b in enumerate(BAND_NAMES):
            f[f"eeg_rel_{b}"] = float(np.nanmean(rel[:, j]))
        f["eeg_log_total"] = float(np.log10(np.nanmean(tot) + 1e-12))
        a, be, de, th = (np.nanmean(bp[:, BAND_NAMES.index(k)]) for k in
                         ("alpha", "beta", "delta", "theta"))
        f["eeg_alpha_delta"] = float(np.log10((a + 1e-12) / (de + 1e-12)))
        f["eeg_beta_alpha"] = float(np.log10((be + 1e-12) / (a + 1e-12)))
        f["eeg_fast_slow"] = float(np.log10((a + be + 1e-12) / (de + th + 1e-12)))
        # dynamics: last third vs first third of the window ("subtle changes before onset")
        k = len(bp) // 3
        if k >= 4:
            first, last = rel[:k], rel[-k:]
            for b in ("delta", "alpha", "beta"):
                j = BAND_NAMES.index(b)
                f[f"eeg_d_{b}"] = float(np.nanmean(last[:, j]) - np.nanmean(first[:, j]))
            f["eeg_d_log_total"] = float(np.log10(np.nanmean(tot[-k:]) + 1e-12)
                                         - np.log10(np.nanmean(tot[:k]) + 1e-12))
            # temporal variability of alpha+beta (fluctuating cortical activation)
            ab = np.log10(bp[:, BAND_NAMES.index("alpha")] + bp[:, BAND_NAMES.index("beta")] + 1e-12)
            f["eeg_ab_std"] = float(np.nanstd(ab))

    # ---- ECG / heart rate ----------------------------------------------------
    hr = _seg(n.hr, t0, t_end)
    f["ecg_valid"] = _valid_frac(hr)
    if f["ecg_valid"] > 0.5:
        tt = np.arange(len(hr)) / GRID_HZ
        ok = np.isfinite(hr)
        f["ecg_hr_mean"] = float(np.nanmean(hr))
        f["ecg_hr_std"] = float(np.nanstd(hr))
        f["ecg_hr_range"] = float(np.nanpercentile(hr, 95) - np.nanpercentile(hr, 5))
        f["ecg_hr_slope"] = float(np.polyfit(tt[ok], hr[ok], 1)[0] * 60) if ok.sum() > 10 else np.nan
        k = len(hr) // 3
        f["ecg_d_hr"] = float(np.nanmean(hr[-k:]) - np.nanmean(hr[:k]))
        b = n.beats[(n.beats >= t0) & (n.beats < t_end)]
        tm, rr = clean_rr(b)
        if rr.size >= 5:
            f["ecg_sdnn"] = float(np.std(rr) * 1000)
            f["ecg_rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000)
            f["ecg_pnn50"] = float(np.mean(np.abs(np.diff(rr)) > 0.05))
            # slow (> 3 s) vs fast (beat-to-beat) heart-rate fluctuation
            if hr_s is not None:
                hs = _seg(hr_s, t0, t_end)
                f["ecg_slow_fast"] = float(np.nanstd(hs) / (np.nanstd(hr - hs) + 1e-6))
    return f


def covariates(n: Night, t: float, ev_on: np.ndarray, ev_off: np.ndarray) -> dict:
    """Information available at time t that is neither EEG nor ECG."""
    st = stage_at(n, t)
    prev = ev_off[ev_off <= t]
    return {
        "cov_stage_N1": float(st == 1), "cov_stage_N2": float(st == 2),
        "cov_stage_N3": float(st == 3), "cov_stage_REM": float(st == 4),
        "cov_hours": t / 3600.0,
        "cov_events_prev10min": float(((ev_on >= t - 600) & (ev_on < t)).sum()),
        "cov_since_last_event": float(min(t - prev.max(), 600.0)) if prev.size else 600.0,
    }


# --------------------------------------------------------------------------- #
# Aim 1 / Aim 3: event-level cardiac response table
# --------------------------------------------------------------------------- #
def event_table(n: Night, pre_win: float = 60.0, min_dur: float = 10.0,
                max_dur: float = 120.0, require_clean_pre: bool = True) -> pd.DataFrame:
    rows = []
    hr_s = _smooth(n.hr, 3.0)
    on, off, typ = n.ev_onset, n.ev_end, n.ev_type
    ab = np.log10(n.eeg_bp[:, BAND_NAMES.index("alpha")]
                  + n.eeg_bp[:, BAND_NAMES.index("beta")] + 1e-12)
    for i in range(len(on)):
        if typ[i] not in TARGET_TYPES:
            continue
        t0, t1 = on[i], off[i]
        dur = t1 - t0
        if not (min_dur <= dur <= max_dur) or t0 < pre_win or t1 + 30 > n.duration_s:
            continue
        if stage_at(n, t0) not in (1, 2, 3, 4):
            continue
        others = np.arange(len(on)) != i
        overlap_pre = (off[others] > t0 - pre_win) & (on[others] < t0)
        if require_clean_pre and overlap_pre.any():
            continue

        base = _seg(hr_s, t0 - 20, t0)
        post = _seg(hr_s, t1 - 5, t1 + 25)
        during = _seg(hr_s, t0, t1)
        if _valid_frac(base) < 0.7 or _valid_frac(post) < 0.7:
            continue
        b = float(np.nanmean(base))
        r = {"dataset": n.dataset, "subject": n.subject, "record": n.record,
             "onset": t0, "end": t1, "duration": dur, "type": typ[i],
             "dhr": float(np.nanmax(post)) - b,
             "hr_dip": b - float(np.nanmin(during)) if _valid_frac(during) > 0.5 else np.nan,
             "hr_baseline": b}
        sp_pre, sp_post = _seg(n.spo2, t0 - 30, t0), _seg(n.spo2, t0, t1 + 30)
        r["desat"] = (float(np.nanmedian(sp_pre) - np.nanmin(sp_post))
                      if _valid_frac(sp_pre) > 0.5 and _valid_frac(sp_post) > 0.5 else np.nan)
        pre_ab, post_ab = _seg(ab, t0 - 20, t0), _seg(ab, t1, t1 + 15)
        r["cortical"] = (float(np.nanmean(post_ab) - np.nanmean(pre_ab))
                         if _valid_frac(pre_ab) > 0.5 and _valid_frac(post_ab) > 0.5 else np.nan)
        r["arousal"] = float(((n.ar_onset >= t1 - 5) & (n.ar_onset <= t1 + 15)).any())
        r.update(covariates(n, t0, on, off))
        r.update(window_features(n, t0, pre_win, hr_s))
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Aim 2: apnea forecasting windows
# --------------------------------------------------------------------------- #
def window_table(n: Night, win: float = 60.0, horizon: float = 30.0, step: float = 10.0,
                 neg_buffer: float = 30.0) -> pd.DataFrame:
    hr_s = _smooth(n.hr, 3.0)
    on, off, typ = n.ev_onset, n.ev_end, n.ev_type
    target_on = on[np.isin(typ, TARGET_TYPES)]
    rows = []
    for t in np.arange(win, n.duration_s - horizon - neg_buffer, step):
        if stage_at(n, t) not in (1, 2, 3, 4) or stage_at(n, t - win) not in (1, 2, 3, 4):
            continue
        if ((off > t - win) & (on < t)).any():         # window overlaps an event
            continue
        pos = ((target_on > t) & (target_on <= t + horizon)).any()
        any_soon = ((on > t) & (on <= t + horizon + neg_buffer)).any()
        if not pos and any_soon:
            continue                                    # ambiguous (central event / buffer zone)
        r = {"dataset": n.dataset, "subject": n.subject, "record": n.record, "t": t,
             "y": int(pos)}
        r.update(covariates(n, t, on, off))
        r.update(window_features(n, t, win, hr_s))
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Subject-level summaries (cardiac burden)
# --------------------------------------------------------------------------- #
def subject_summary(n: Night) -> dict:
    sleep = np.isin(n.stages, [1, 2, 3, 4])
    tst_h = sleep.sum() * EPOCH_S / 3600.0
    in_sleep = np.array([stage_at(n, t) in (1, 2, 3, 4) for t in n.ev_onset], bool)
    obs = np.isin(n.ev_type, TARGET_TYPES) & in_sleep
    allr = np.isin(n.ev_type, TARGET_TYPES + ("central",)) & in_sleep
    grid_epoch = np.minimum((np.arange(len(n.hr)) / GRID_HZ // EPOCH_S).astype(int), len(sleep) - 1)
    hr_sleep = n.hr[sleep[grid_epoch]] if sleep.any() else n.hr[:0]
    t_mid, rr = clean_rr(n.beats)
    st_at_beat = np.array([stage_at(n, t) for t in t_mid]) if len(t_mid) else np.array([])
    rr_sleep = rr[np.isin(st_at_beat, [1, 2, 3, 4])] if len(rr) else rr
    sp = n.spo2[np.isfinite(n.spo2)]
    return {
        "dataset": n.dataset, "subject": n.subject, "record": n.record,
        "tst_h": tst_h,
        "oahi": obs.sum() / tst_h if tst_h > 0 else np.nan,      # obstructive AHI
        "ahi": allr.sum() / tst_h if tst_h > 0 else np.nan,
        "central_frac": float((n.ev_type[in_sleep] == "central").mean()) if in_sleep.any() else np.nan,
        "sleep_hr_mean": float(np.nanmean(hr_sleep)) if len(hr_sleep) else np.nan,
        "sleep_sdnn": float(np.std(rr_sleep) * 1000) if len(rr_sleep) > 100 else np.nan,
        "t90": float((sp < 90).mean() * 100) if sp.size else np.nan,   # % time SpO2 < 90
        "min_spo2": float(sp.min()) if sp.size else np.nan,
    }
