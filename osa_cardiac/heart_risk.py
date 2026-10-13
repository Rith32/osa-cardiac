"""
Long-term heart-disease signature in nocturnal heart rhythm.

Training data (open PhysioNet Holter databases, one recording per person):
    healthy   nsrdb (18), nsr2db (54)
    disease   chfdb (15, severe heart failure), chf2db (29, heart failure NYHA I-III),
              sddb (23, people who later had sudden cardiac death; the 2 h before the
              arrest are excluded so the model cannot simply see the arrest coming)

Night proxy: the 4-h block with the lowest mean heart rate (Holters have no sleep scoring).
The same definition is used on sleep-study nights so the features are comparable.

Features: mean HR, SDNN, RMSSD, pNN50, log LF, log HF, LF/HF, SD1/SD2, DFA alpha1,
ventricular and supraventricular ectopic beats per hour.

With ~140 people a neural network would overfit, so the model is regularised logistic
regression; an MLP and gradient boosting are reported for comparison. Age is checked
as a confounder (heart-failure patients are older than many healthy controls).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.signal import welch

HEALTHY = ["nsrdb", "nsr2db"]
DISEASE = ["chfdb", "chf2db", "sddb"]
BEAT_ANN = {"nsrdb": "atr", "nsr2db": "ecg", "chfdb": "ecg", "chf2db": "ecg", "sddb": "ari"}
FEATURES = ["hr_mean", "sdnn", "rmssd", "pnn50", "log_lf", "log_hf", "lf_hf", "sd1_sd2",
            "dfa_a1", "v_per_h", "s_per_h"]
NORMAL, V_SYMS, S_SYMS = set("NLRej"), set("VEF"), set("AaJS")


def _dfa_alpha1(rr: np.ndarray) -> float:
    if len(rr) < 64:
        return np.nan
    y = np.cumsum(rr - rr.mean())
    scales = np.arange(4, 17)
    fl = []
    for n in scales:
        k = len(y) // n
        seg = y[:k * n].reshape(k, n)
        t = np.arange(n)
        coef = np.polyfit(t, seg.T, 1)
        trend = np.outer(coef[0], t) + coef[1][:, None]
        fl.append(np.sqrt(np.mean((seg - trend) ** 2)))
    return float(np.polyfit(np.log(scales), np.log(fl), 1)[0])


def lowest_hr_block(beat_t: np.ndarray, hours: float = 4.0, stop: float | None = None):
    """(start, end) of the hours-long window with the lowest mean HR, ending before `stop`."""
    if len(beat_t) < 100:
        return None
    end_all = beat_t[-1] if stop is None else min(beat_t[-1], stop)
    span = hours * 3600
    if end_all - beat_t[0] < span:
        return (beat_t[0], end_all)
    best, best_hr = None, np.inf
    for s in np.arange(beat_t[0], end_all - span + 1, 900):
        n = np.searchsorted(beat_t, s + span) - np.searchsorted(beat_t, s)
        if n > 0 and n / span < best_hr:
            best, best_hr = (s, s + span), n / span
    return best


def rhythm_features(beat_t: np.ndarray, beat_sym: np.ndarray, block) -> dict:
    """beat_sym: 'N' normal, 'V' ventricular, 'S' supraventricular (other = ignored)."""
    m = (beat_t >= block[0]) & (beat_t < block[1])
    t, s = beat_t[m], beat_sym[m]
    hours = (block[1] - block[0]) / 3600
    rr = np.diff(t)
    nn = (s[1:] == "N") & (s[:-1] == "N") & (rr > 0.3) & (rr < 2.0)
    rr_nn, t_nn = rr[nn], t[1:][nn]
    if len(rr_nn) < 500:
        return {}
    d = np.diff(rr_nn)
    f = {"hr_mean": 60 / rr_nn.mean(), "sdnn": rr_nn.std() * 1000,
         "rmssd": np.sqrt(np.mean(d ** 2)) * 1000, "pnn50": np.mean(np.abs(d) > 0.05)}
    grid = np.arange(t_nn[0], t_nn[-1], 0.25)
    x = np.interp(grid, t_nn, rr_nn)
    fr, p = welch(x - x.mean(), fs=4.0, nperseg=1024)
    lf = np.trapezoid(p[(fr >= 0.04) & (fr < 0.15)], fr[(fr >= 0.04) & (fr < 0.15)])
    hf = np.trapezoid(p[(fr >= 0.15) & (fr < 0.4)], fr[(fr >= 0.15) & (fr < 0.4)])
    f.update({"log_lf": np.log(lf * 1e6 + 1e-6), "log_hf": np.log(hf * 1e6 + 1e-6),
              "lf_hf": np.log((lf + 1e-12) / (hf + 1e-12))})
    sd1 = np.std(d) / np.sqrt(2)
    sd2 = np.sqrt(max(2 * rr_nn.var() - sd1 ** 2, 1e-12))
    f["sd1_sd2"] = sd1 / sd2
    f["dfa_a1"] = _dfa_alpha1(rr_nn[:5000])
    f["v_per_h"] = float((s == "V").sum() / hours)
    f["s_per_h"] = float((s == "S").sum() / hours)
    return {k: float(v) for k, v in f.items()}


def _age_sex(comments: list[str]):
    txt = " ".join(comments)
    m = re.search(r"Age:?\s*(\d+)", txt) or re.search(r"^\s*(\d+)\s+[MF]\b", txt.strip())
    sx = re.search(r"Sex:?\s*([MF])", txt) or re.search(r"\d+\s+([MF])\b", txt)
    return (float(m.group(1)) if m else np.nan), (sx.group(1) if sx else None)


def load_holter_subjects(raw_root: Path) -> list[dict]:
    import wfdb
    rows = []
    for db in HEALTHY + DISEASE:
        d = Path(raw_root) / db
        for r in (d / "RECORDS").read_text().split():
            h = wfdb.rdheader(str(d / r))
            a = wfdb.rdann(str(d / r), BEAT_ANN[db])
            sym = np.array(a.symbol)
            beat = np.isin(sym, list(NORMAL | V_SYMS | S_SYMS))
            t = a.sample[beat] / h.fs
            s = np.where(np.isin(sym[beat], list(V_SYMS)), "V",
                         np.where(np.isin(sym[beat], list(S_SYMS)), "S", "N"))
            stop = None
            vf = [c for c in h.comments if "vfon" in c]
            if vf:
                hh, mm, ss = map(int, re.findall(r"(\d+):(\d+):(\d+)", vf[0])[0])
                stop = hh * 3600 + mm * 60 + ss - 2 * 3600
            block = lowest_hr_block(t, stop=stop)
            if block is None:
                continue
            f = rhythm_features(t, s, block)
            if not f:
                continue
            age, sex = _age_sex(h.comments)
            rows.append({"db": db, "record": r, "disease": int(db in DISEASE),
                         "group": {"chfdb": "heart failure", "chf2db": "heart failure",
                                   "sddb": "sudden cardiac death"}.get(db, "healthy"),
                         "age": age, "sex": sex, **f})
    return rows


def night_rhythm_features(beat_t: np.ndarray, beat_cls: np.ndarray) -> dict:
    """Same features for a sleep-study night; beat_cls from BeatNet (0 N, 1 S, 2 V, -1 unknown)."""
    s = np.array(["N", "S", "V", "?"])[np.where(beat_cls < 0, 3, beat_cls)]
    block = lowest_hr_block(beat_t)
    return rhythm_features(beat_t, s, block) if block else {}
