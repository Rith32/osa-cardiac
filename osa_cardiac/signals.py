"""
Signal processing shared by every dataset adapter.

ECG  -> R-peak times (s) -> cleaned RR series -> heart rate sampled on a regular grid.
EEG  -> short-time band powers on the same grid (delta/theta/alpha/sigma/beta).
SpO2 -> 1-value-per-grid-step series with physiologically impossible values removed.

Everything is label-free and computed per record, so nothing here can leak
information across subjects or from annotations into features.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, stft

GRID_HZ = 2.0                     # common time grid for HR, EEG band power and SpO2
EEG_BANDS = {                     # Hz
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 15.0),
    "beta": (15.0, 30.0),
}


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def fill_nans(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.any():
        good = np.flatnonzero(~bad)
        if good.size == 0:
            return np.zeros_like(x)
        x[bad] = np.interp(np.flatnonzero(bad), good, x[good])
    return x


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 3) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def grid_times(duration_s: float) -> np.ndarray:
    return np.arange(0.0, duration_s, 1.0 / GRID_HZ)


# --------------------------------------------------------------------------- #
# ECG: QRS detection (Pan-Tompkins style, polarity independent)
# --------------------------------------------------------------------------- #
def detect_rpeaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Return R-peak times in seconds.

    1. band-pass 5-20 Hz, 2. squared derivative, 3. 150 ms moving integration,
    4. peaks >= 0.3 s apart above an adaptive (rolling 10-s) threshold,
    5. refine each peak to the max |filtered ECG| within +-75 ms.
    Validated against SLPDB reference beat annotations by scripts/validate_qrs.py.
    """
    x = bandpass(fill_nans(ecg), fs, 5.0, 20.0)
    energy = np.gradient(x) ** 2
    win = max(1, int(0.15 * fs))
    integ = np.convolve(energy, np.ones(win) / win, mode="same")

    # adaptive threshold: 30% of the rolling 98th percentile over 10-s blocks
    block = int(10 * fs)
    n_blocks = int(np.ceil(len(integ) / block))
    ref = np.array([np.percentile(integ[i * block:(i + 1) * block], 98) for i in range(n_blocks)])
    ref = np.repeat(ref, block)[:len(integ)]
    peaks, _ = find_peaks(integ, distance=int(0.3 * fs))
    peaks = peaks[integ[peaks] > 0.3 * ref[peaks]]

    half = int(0.075 * fs)
    ax = np.abs(x)
    refined = np.empty_like(peaks)
    for k, p in enumerate(peaks):
        lo, hi = max(0, p - half), min(len(x), p + half + 1)
        refined[k] = lo + int(np.argmax(ax[lo:hi]))
    refined = np.unique(refined)
    # enforce the refractory period again after refinement
    if refined.size > 1:
        keep = np.concatenate([[True], np.diff(refined) >= int(0.25 * fs)])
        refined = refined[keep]
    return refined / fs


def clean_rr(beat_t: np.ndarray, rr_min: float = 0.3, rr_max: float = 2.0,
             max_dev: float = 0.25, k: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """RR intervals with ectopic/artefact beats removed.

    Returns (t_mid, rr): time of each kept interval (its midpoint) and its value.
    An interval is dropped if outside [rr_min, rr_max] or deviating > max_dev
    from the median of its k neighbours.
    """
    beat_t = np.sort(np.asarray(beat_t, float))
    if beat_t.size < 3:
        return np.array([]), np.array([])
    rr = np.diff(beat_t)
    t_mid = beat_t[:-1] + rr / 2
    ok = (rr >= rr_min) & (rr <= rr_max)
    if ok.sum() >= k:
        r = np.where(ok, rr, np.nan)
        pad = k // 2
        rp = np.pad(r, pad, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(rp, k)
        med = np.nanmedian(windows, axis=1)
        ok &= np.abs(rr - med) <= max_dev * med
    return t_mid[ok], rr[ok]


def hr_on_grid(beat_t: np.ndarray, duration_s: float, max_gap: float = 3.0) -> np.ndarray:
    """Instantaneous heart rate (bpm) on the GRID_HZ grid; NaN where beats are missing."""
    t = grid_times(duration_s)
    t_mid, rr = clean_rr(beat_t)
    if rr.size < 2:
        return np.full(t.shape, np.nan, np.float32)
    hr = np.interp(t, t_mid, 60.0 / rr, left=np.nan, right=np.nan)
    # blank grid points that are far from any kept interval
    idx = np.searchsorted(t_mid, t)
    prev_t = t_mid[np.clip(idx - 1, 0, len(t_mid) - 1)]
    next_t = t_mid[np.clip(idx, 0, len(t_mid) - 1)]
    gap = np.minimum(np.abs(t - prev_t), np.abs(next_t - t))
    hr[gap > max_gap] = np.nan
    return hr.astype(np.float32)


# --------------------------------------------------------------------------- #
# EEG: short-time band power
# --------------------------------------------------------------------------- #
def eeg_bandpower_on_grid(eeg: np.ndarray, fs: float, duration_s: float,
                          win_s: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Absolute band power per band on the GRID_HZ grid (4-s Hann windows).

    Returns (bp [n_grid, n_bands], artefact_mask [n_grid] True = bad).
    Artefact: total 0.5-30 Hz power above 10x the record median or flat signal.
    """
    x = bandpass(fill_nans(eeg), fs, 0.3, 35.0)
    nper = int(win_s * fs)
    hop = int(fs / GRID_HZ)
    f, tt, Z = stft(x, fs=fs, window="hann", nperseg=nper, noverlap=nper - hop,
                    boundary="even", padded=True)
    P = (np.abs(Z) ** 2).T                           # [frames, freqs]
    bp = np.stack([P[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in EEG_BANDS.values()], 1)
    n = len(grid_times(duration_s))
    tt = tt[:n]
    bp = bp[:n]
    if len(bp) < n:                                  # pad tail
        bp = np.vstack([bp, np.full((n - len(bp), bp.shape[1]), np.nan)])
    total = bp.sum(1)
    med = np.nanmedian(total)
    bad = ~np.isfinite(total) | (total > 10 * med) | (total < 1e-3 * med)
    bp = bp.astype(np.float32)
    bp[bad] = np.nan
    return bp, bad


def spo2_on_grid(spo2: np.ndarray, fs: float, duration_s: float) -> np.ndarray:
    """SpO2 (%) averaged into GRID_HZ bins; values outside 50-100 % are NaN."""
    s = np.asarray(spo2, float)
    s[(s < 50) | (s > 100)] = np.nan
    step = int(round(fs / GRID_HZ))
    n = len(grid_times(duration_s))
    s = s[:n * step]
    if len(s) < n * step:
        s = np.concatenate([s, np.full(n * step - len(s), np.nan)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN bins -> NaN
        out = np.nanmean(s.reshape(n, step), axis=1)
    return out.astype(np.float32)
