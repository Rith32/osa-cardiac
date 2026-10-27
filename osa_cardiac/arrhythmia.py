"""
Nocturnal arrhythmia detection from a single ECG lead.

1. BeatNet   1-D CNN that labels every heartbeat as
                 N = normal, S = supraventricular ectopic, V = ventricular ectopic (incl. fusion)
             Input: 0.8 s of ECG around the R peak at 125 Hz (beat + difference from the person's own
    typical beat) + 6 RR-interval features.
             Trained on MIT-BIH Arrhythmia DS1 (de Chazal inter-patient split), tested on
             DS2, the St Petersburg INCART 12-lead DB (lead II) and SLPDB sleep recordings.
2. AFNet     1-D CNN over 64 consecutive RR intervals -> P(atrial fibrillation).
             Trained on the MIT-BIH AF database + MIT-BIH Arrhythmia rhythm labels.
3. Rules     pauses (RR > 2 s) and sustained bradycardia (HR < 40 bpm for >= 10 beats),
             which have fixed clinical definitions and need no learning.

Why a neural network here (and not for the apnea features): thousands of labelled
beats per class exist, and beat morphology is a raw-waveform pattern that CNNs
learn far better than hand-made features.
"""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .datasets import ECG_FS
from .signals import bandpass, fill_nans

CLASSES = ["N", "S", "V"]
AAMI = {**{s: 0 for s in "NLRej"}, **{s: 1 for s in "AaJS"}, **{s: 2 for s in "VEF"}}
PRE, POST = int(0.35 * ECG_FS), int(0.45 * ECG_FS)          # 43 + 56 samples
WIN = PRE + POST
MITDB_PACED = {"102", "104", "107", "217"}
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122", "124",
       "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210", "212",
       "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]
RR_LEN = 64


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def prep_ecg(x: np.ndarray, fs: float) -> np.ndarray:
    """Any-rate ECG -> 0.5-40 Hz band-passed ECG at ECG_FS (same as the night cache)."""
    x = bandpass(fill_nans(x), fs, 0.5, 40.0)
    up, down = ECG_FS, int(round(fs))
    g = gcd(up, down)
    return resample_poly(x, up // g, down // g).astype(np.float32)


def rr_features(beat_t: np.ndarray) -> np.ndarray:
    """Per-beat RR features, relative to the local rhythm so they transfer across people:
    log(pre/local), log(post/local), log(post/pre), local RR (s), pre RR (s), post RR (s)."""
    rr = np.diff(beat_t)
    pre = np.concatenate([[np.median(rr[:10])], rr])
    post = np.concatenate([rr, [np.median(rr[-10:])]])
    k = 21
    pad = np.pad(pre, k // 2, mode="edge")
    local = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), 1)
    eps = 1e-3
    return np.stack([np.log((pre + eps) / (local + eps)), np.log((post + eps) / (local + eps)),
                     np.log((post + eps) / (pre + eps)), local, pre, post], 1).astype(np.float32)


def beat_windows(ecg: np.ndarray, beat_t: np.ndarray, block: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Two-channel beat windows [n, 2, WIN] and a validity mask.

    channel 0: the beat, polarity-corrected and scaled by the record's typical QRS amplitude
    channel 1: the beat minus this person's own typical beat (median of the surrounding
               `block` beats). Ectopic beats are the ones that differ from the person's normal
               beat, which transfers across people, leads and electrode placement.
    Inverted recordings (typical beat dominated by a negative deflection) are flipped.
    """
    idx = np.round(beat_t * ECG_FS).astype(int)
    ok = (idx - PRE >= 0) & (idx + POST <= len(ecg))
    w = np.zeros((len(idx), WIN), np.float32)
    offs = np.arange(-PRE, POST)
    w[ok] = ecg[idx[ok, None] + offs[None, :]]
    w -= np.median(w, 1, keepdims=True)
    if ok.sum() > 10:
        tmpl = np.median(w[ok], 0)
        if abs(tmpl.min()) > tmpl.max():
            w = -w
        amp = np.median(np.ptp(w[ok], 1))
    else:
        amp = 1.0
    w /= amp + 1e-6
    diff = np.zeros_like(w)
    for b0 in range(0, len(w), block):
        sl = slice(b0, b0 + block)
        good = ok[sl]
        tmpl = np.median(w[sl][good], 0) if good.sum() > 5 else np.median(w[ok], 0) if ok.any() else 0
        diff[sl] = w[sl] - tmpl
    return np.stack([w, diff], 1), ok


def rr_sequences(beat_t: np.ndarray, step: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Windows of RR_LEN intervals (log RR relative to window median) and the window end time."""
    rr = np.diff(beat_t)
    if len(rr) < RR_LEN:
        return np.zeros((0, 2, RR_LEN), np.float32), np.zeros(0)
    w = np.lib.stride_tricks.sliding_window_view(rr, RR_LEN)[::step]
    rel = np.log(w / np.median(w, 1, keepdims=True))
    absl = np.log(w)                                              # absolute rate channel
    t_end = beat_t[RR_LEN::step][:len(w)]
    return np.stack([rel, absl], 1).astype(np.float32), t_end


# --------------------------------------------------------------------------- #
# Labelled data from PhysioNet arrhythmia databases
# --------------------------------------------------------------------------- #
def load_labelled_beats(db_dir: Path, record: str, lead: str | None = None, ann: str = "atr"):
    """Returns (windows, rr_feats, labels) for one record (unlabelled/paced beats dropped)."""
    import wfdb
    path = str(Path(db_dir) / record)
    h = wfdb.rdheader(path)
    ch = 0
    if lead is not None:
        names = [n.upper() for n in h.sig_name]
        ch = names.index(lead.upper()) if lead.upper() in names else 0
    x = prep_ecg(wfdb.rdrecord(path, channels=[ch]).p_signal[:, 0], h.fs)
    a = wfdb.rdann(path, ann)
    sym = np.array(a.symbol)
    is_beat = np.isin(sym, list("NLRejAaJSVEF/fQ"))
    t = a.sample[is_beat] / h.fs
    lab = np.array([AAMI.get(s, -1) for s in sym[is_beat]])
    W, ok = beat_windows(x, t)
    R = rr_features(t)
    keep = ok & (lab >= 0)
    return W[keep], R[keep], lab[keep]


def load_af_sequences(db_dir: Path, record: str, beat_ann: str):
    """RR windows labelled 1 = >=90 % AF/flutter, 0 = <=10 % AF; mixed windows dropped."""
    import wfdb
    path = str(Path(db_dir) / record)
    fs = wfdb.rdheader(path).fs
    b = wfdb.rdann(path, beat_ann)
    beats = b.sample[np.isin(b.symbol, list("NLRejAaJSVEF/fQ"))] / fs
    r = wfdb.rdann(path, "atr")
    marks = [(s / fs, n.strip("\x00")) for s, n in zip(r.sample, r.aux_note) if n.startswith("(")]
    if not marks or len(beats) < RR_LEN + 2:
        return np.zeros((0, 2, RR_LEN), np.float32), np.zeros(0, int)
    mt = np.array([m[0] for m in marks])
    in_af = np.array([m[1] in ("(AFIB", "(AFL") for m in marks])
    k = np.searchsorted(mt, beats, side="right") - 1
    beat_af = np.where(k >= 0, in_af[np.clip(k, 0, None)], False).astype(float)
    X, _ = rr_sequences(beats)
    frac = np.lib.stride_tricks.sliding_window_view(beat_af[1:], RR_LEN)[::16][:len(X)].mean(1)
    keep = (frac >= 0.9) | (frac <= 0.1)
    ok = np.isfinite(X).all((1, 2))
    return X[keep & ok], (frac[keep & ok] >= 0.9).astype(int)


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_beatnet():
    torch, nn = _torch()

    def block(i, o, k):
        return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())

    class BeatNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.wave = nn.Sequential(block(2, 32, 7), block(32, 32, 7), nn.MaxPool1d(2),
                                      block(32, 64, 5), block(64, 64, 5), nn.MaxPool1d(2),
                                      block(64, 64, 3))
            self.rr = nn.Sequential(nn.Linear(6, 32), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(128 + 32, 64), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(64, len(CLASSES)))

        def forward(self, w, r):
            h = self.wave(w)
            h = torch.cat([h.mean(2), h.amax(2), self.rr(r)], 1)
            return self.head(h)

    return BeatNet()


def build_afnet():
    torch, nn = _torch()

    class AFNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(2, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))

        def forward(self, x):
            h = self.net(x)
            return self.head(torch.cat([h.mean(2), h.amax(2)], 1)).squeeze(1)

    return AFNet()


def device():
    torch, _ = _torch()
    return "mps" if torch.backends.mps.is_available() else "cpu"


def augment_beats(w: "torch.Tensor") -> "torch.Tensor":
    """Amplitude scaling, baseline shift, noise and +-2-sample jitter: mimics other ECG devices."""
    torch, _ = _torch()
    b = w.shape[0]
    w = w * (0.75 + 0.5 * torch.rand(b, 1, 1, device=w.device))
    w = w + 0.03 * torch.randn_like(w)
    w[:, 0] = w[:, 0] + 0.1 * torch.randn(b, 1, device=w.device)
    return torch.roll(w, int(np.random.randint(-2, 3)), 2)


def predict_beats(model, W: np.ndarray, R: np.ndarray, batch: int = 4096) -> np.ndarray:
    torch, _ = _torch()
    dev = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(W), batch):
            o = model(torch.from_numpy(W[i:i + batch]).to(dev), torch.from_numpy(R[i:i + batch]).to(dev))
            out.append(torch.softmax(o, 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)))


def predict_af(model, X: np.ndarray, batch: int = 4096) -> np.ndarray:
    torch, _ = _torch()
    dev = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch]).to(dev))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# --------------------------------------------------------------------------- #
# Applying the detectors to a whole night
# --------------------------------------------------------------------------- #
def annotate_night(ecg125: np.ndarray, beats: np.ndarray, beatnet, afnet,
                   v_thr: float = 0.5, s_thr: float = 0.5, af_thr: float = 0.5) -> dict:
    """Per-beat class + AF windows + rule-based pauses/bradycardia for one night."""
    beats = np.sort(beats)
    W, ok = beat_windows(ecg125, beats)
    R = rr_features(beats)
    P = predict_beats(beatnet, W, R)
    cls = np.zeros(len(beats), int)
    cls[(P[:, 2] >= v_thr)] = 2
    cls[(P[:, 1] >= s_thr) & (cls == 0)] = 1
    cls[~ok] = -1
    # noisy beats (movement artefact, common at arousals) -> unknown, so noise cannot
    # masquerade as ectopy: high-frequency energy outside the QRS far above the record's norm
    noise = np.std(np.diff(W[:, 0, :PRE - 8], axis=1), 1) + np.std(np.diff(W[:, 0, PRE + 10:], axis=1), 1)
    cls[noise > 4 * np.median(noise[ok])] = -1
    X, t_end = rr_sequences(beats)
    p_af = predict_af(afnet, X) if len(X) else np.zeros(0)
    # Holter convention during AF: every beat arrives irregularly, so timing cannot mark a
    # beat as supraventricular ectopic (S -> N), and a ventricular call needs strong
    # morphology evidence (p(V) >= 0.9) instead of the usual 0.5.
    in_af = np.zeros(len(beats), bool)
    for j in np.flatnonzero(p_af >= af_thr):
        in_af[j * 16: j * 16 + RR_LEN + 1] = True
    cls[in_af & (cls == 1)] = 0
    cls[in_af & (cls == 2) & (P[:, 2] < 0.9)] = 0
    rr = np.diff(beats)
    pauses = beats[1:][rr > 2.0]
    hr = 60.0 / np.clip(rr, 1e-3, None)
    brady = []
    run = 0
    for i, v in enumerate(hr):
        run = run + 1 if v < 40 else 0
        if run == 10:
            brady.append(beats[i + 1])
    return {"beat_t": beats, "beat_cls": cls, "beat_p": P.astype(np.float16), "in_af": in_af,
            "af_t": t_end, "af_p": p_af.astype(np.float16),
            "pause_t": pauses, "brady_t": np.array(brady)}
