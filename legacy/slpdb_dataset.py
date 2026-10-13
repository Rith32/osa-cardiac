"""
slpdb_dataset.py  (v2: leakage-audited)
=======================================
MIT-BIH Polysomnographic Database (PhysioNet `slpdb` 1.0.0)  ->  PyTorch tensors
for an EEG + ECG multimodal model (SynthSleepNet / NeuroNet style encoders).

Pipeline
--------
1. Download WFDB records (`.hea/.dat`), per-epoch annotations (`.st`) and beat
   annotations (`.ecg`) with `wfdb`.
2. Read ONLY the EEG and ECG channels.
3. Filter the *continuous* night at native 250 Hz with `mne` (60 Hz notch +
   band-pass) BEFORE epoch slicing -> no per-epoch filter edge artefacts.
4. Resample the continuous signal 250 Hz -> 100 Hz (SynthSleepNet input rate).
5. Slice aligned 30-s epochs from the `.st` onsets and cache them UNSCALED.
6. Amplitude scaling happens in the Dataset, with statistics chosen by `norm`:
     "train"  (default) median/IQR per channel computed on TRAINING records only
              and passed to val/test  -> no statistic ever touches held-out data.
     "record" median/IQR of each record's own night (instance normalisation;
              label-free and within-subject, but uses the test night's own signal).

Leakage guards (see `audit_leakage`)
------------------------------------
* Splits are by SUBJECT (slp01a/b and slp02a/b are the same people);
  `make_loaders` refuses overlapping subjects.
* Amplitude and HRV statistics come from the training set only.
* Class-balanced sampling and `pos_weight` exist only for the training loader.
* `cardiac_proxy` is a deterministic function of the HRV features (min HR < 40
  bpm or RR > 2 s). The HRV vector is therefore NOT returned by default
  (`return_hrv=False`); feeding it to a model that predicts `cardiac_proxy`
  is target leakage.
* `cardiac_horizon=k>0` turns the proxy into a forecasting target: the label is
  "any proxy event in the NEXT k epochs", so the current epoch's ECG cannot
  trivially contain the answer.

Tensor layout
-------------
    x : float32 [2, 3000] (seq_len 1) or [L, 2, 3000]; channel 0 = EEG, 1 = ECG

Requirements: pip install wfdb mne torch numpy scipy
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, asdict
from math import gcd
from pathlib import Path
from typing import Iterator, Sequence

import mne
import numpy as np
import torch
import wfdb
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

mne.set_log_level("WARNING")

# --------------------------------------------------------------------------- #
# Dataset constants
# --------------------------------------------------------------------------- #
SLPDB_RECORDS = [
    "slp01a", "slp01b", "slp02a", "slp02b", "slp03", "slp04", "slp14", "slp16",
    "slp32", "slp37", "slp41", "slp45", "slp48", "slp59", "slp60", "slp61",
    "slp66", "slp67x",
]

HYPOPNEA_CODES = {"H", "HA"}
OBSTRUCTIVE_CODES = {"OA", "X"}          # X = obstructive apnea with arousal
CENTRAL_CODES = {"CA", "CAA"}            # CAA = central apnea with arousal
APNEA_CODES = HYPOPNEA_CODES | OBSTRUCTIVE_CODES | CENTRAL_CODES
AROUSAL_CODES = {"A", "HA", "X", "CAA", "LA"}
STAGE_MAP = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}   # MT / unknown -> -1
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
HRV_FEATURES = ["mean_hr", "min_hr", "max_rr", "sdnn", "rmssd", "n_beats"]
CACHE_VERSION = "v2"


def subject_of(record: str) -> str:
    """slp01a and slp01b are the same subject -> 'slp01'."""
    return re.match(r"slp\d+", record).group(0)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class PrepConfig:
    target_fs: int = 100
    epoch_sec: int = 30
    eeg_band: tuple[float, float] = (0.5, 35.0)
    ecg_band: tuple[float, float] = (0.5, 40.0)   # SynthSleepNet pre-training used 3-30 Hz
    notch_hz: float | None = 60.0
    eeg_preference: tuple[str, ...] = ("C4-A1", "C3-A2", "O2-A1", "C3-O1")
    pause_sec: float = 2.0
    brady_bpm: float = 40.0

    @property
    def epoch_len(self) -> int:
        return self.target_fs * self.epoch_sec

    def tag(self) -> str:
        s = f"{CACHE_VERSION}_{self.target_fs}_{self.eeg_band}_{self.ecg_band}_{self.notch_hz}"
        return re.sub(r"[^0-9a-zA-Z]+", "-", s).strip("-")


# --------------------------------------------------------------------------- #
# Signal helpers
# --------------------------------------------------------------------------- #
def _pick_channel(names: Sequence[str], kind: str, preference: Sequence[str] = ()) -> int:
    cands = [i for i, n in enumerate(names) if n.upper().startswith(kind)]
    if not cands:
        raise ValueError(f"No {kind} channel in {list(names)}")
    for pref in preference:
        for i in cands:
            if pref.upper() in names[i].upper():
                return i
    return cands[0]


def _fill_nans(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    bad = ~np.isfinite(x)
    if bad.any():
        good = np.flatnonzero(~bad)
        if good.size == 0:
            return np.zeros_like(x)
        x[bad] = np.interp(np.flatnonzero(bad), good, x[good])
    return x


def _filter(x: np.ndarray, fs: float, band: tuple[float, float], notch: float | None) -> np.ndarray:
    """Zero-phase FIR notch + band-pass on the CONTINUOUS 1-D signal."""
    x = x[np.newaxis, :].astype(np.float64)
    if notch is not None and notch < fs / 2:
        x = mne.filter.notch_filter(x, Fs=fs, freqs=notch, verbose=False)
    x = mne.filter.filter_data(x, sfreq=fs, l_freq=band[0], h_freq=band[1], verbose=False)
    return x[0]


def _resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x
    g = gcd(fs_in, fs_out)
    return resample_poly(x, fs_out // g, fs_in // g)


def robust_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel (median, IQR) for x shaped [N, C, T] (or [C, T])."""
    x = x.reshape(-1, x.shape[-2], x.shape[-1]) if x.ndim == 3 else x[None]
    flat = np.moveaxis(x, 1, 0).reshape(x.shape[1], -1)
    med = np.median(flat, axis=1)
    q25, q75 = np.percentile(flat, [25, 75], axis=1)
    iqr = np.where(q75 - q25 < 1e-8, flat.std(axis=1) + 1e-8, q75 - q25)
    return med.astype(np.float32), iqr.astype(np.float32)


def _parse_aux(aux: str) -> tuple[int, int, int, int]:
    """'2 OA' -> (stage, apnea, event_type, arousal)."""
    tokens = aux.replace("\x00", "").split()
    if not tokens:
        return -1, 0, 0, 0
    stage = STAGE_MAP.get(tokens[0], -1)
    events = set(tokens[1:])
    apnea = int(bool(events & APNEA_CODES))
    if events & OBSTRUCTIVE_CODES:
        etype = 2
    elif events & CENTRAL_CODES:
        etype = 3
    elif events & HYPOPNEA_CODES:
        etype = 1
    else:
        etype = 0
    return stage, apnea, etype, int(bool(events & AROUSAL_CODES))


def _hrv_features(beat_t: np.ndarray, t0: float, t1: float) -> tuple[np.ndarray, bool]:
    b = beat_t[np.searchsorted(beat_t, t0): np.searchsorted(beat_t, t1)]
    if b.size < 3:
        return np.zeros(len(HRV_FEATURES), np.float32), False
    rr = np.diff(b)
    rr = rr[(rr > 0.25) & (rr < 4.0)]
    if rr.size < 2:
        return np.zeros(len(HRV_FEATURES), np.float32), False
    hr = 60.0 / rr
    return np.array([hr.mean(), hr.min(), rr.max(), rr.std() * 1000.0,
                     np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000.0, float(b.size)],
                    dtype=np.float32), True


# --------------------------------------------------------------------------- #
# Record-level pre-processing (label-free, per record, cached)
# --------------------------------------------------------------------------- #
def preprocess_record(record: str, data_dir: str | Path, cache_dir: str | Path,
                      cfg: PrepConfig, overwrite: bool = False) -> Path:
    """Filter + resample the continuous night, then slice epochs. NO amplitude
    scaling here, so no statistic computed in this step can cross a split."""
    data_dir, cache_dir = Path(data_dir), Path(cache_dir) / cfg.tag()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{record}.npz"
    if out.exists() and not overwrite:
        return out

    path = str(data_dir / record)
    header = wfdb.rdheader(path)
    fs = int(round(header.fs))
    eeg_i = _pick_channel(header.sig_name, "EEG", cfg.eeg_preference)
    ecg_i = _pick_channel(header.sig_name, "ECG")
    rec = wfdb.rdrecord(path, channels=[eeg_i, ecg_i])

    # Filtering on the continuous night (criterion 3), then resampling.
    eeg = _resample(_filter(_fill_nans(rec.p_signal[:, 0]), fs, cfg.eeg_band, cfg.notch_hz),
                    fs, cfg.target_fs)
    ecg = _resample(_filter(_fill_nans(rec.p_signal[:, 1]), fs, cfg.ecg_band, cfg.notch_hz),
                    fs, cfg.target_fs)
    sig = np.stack([eeg, ecg]).astype(np.float32)

    st = wfdb.rdann(path, "st")
    try:
        bann = wfdb.rdann(path, "ecg")
        keep = np.array([s in BEAT_SYMBOLS for s in bann.symbol])
        beat_t = np.sort(bann.sample[keep] / fs)
    except Exception:
        beat_t = np.array([])

    L = cfg.epoch_len
    X, stage, apnea, etype, arousal, hrv, hrv_ok, proxy, onset = ([] for _ in range(9))
    for samp, aux in zip(st.sample, st.aux_note):
        t0 = samp / fs
        s = int(round(t0 * cfg.target_fs))
        if s < 0 or s + L > sig.shape[1]:
            continue
        sg, ap, et, ar = _parse_aux(aux)
        f, ok = _hrv_features(beat_t, t0, t0 + cfg.epoch_sec)
        X.append(sig[:, s:s + L])
        stage.append(sg); apnea.append(ap); etype.append(et); arousal.append(ar)
        hrv.append(f); hrv_ok.append(ok); onset.append(t0)
        proxy.append(int(ok and (f[1] < cfg.brady_bpm or f[2] > cfg.pause_sec)))

    np.savez_compressed(
        out, x=np.stack(X), stage=np.array(stage, np.int64), apnea=np.array(apnea, np.int64),
        event_type=np.array(etype, np.int64), arousal=np.array(arousal, np.int64),
        hrv=np.stack(hrv), hrv_valid=np.array(hrv_ok, bool),
        cardiac_proxy=np.array(proxy, np.int64), onset_sec=np.array(onset, np.float64),
        eeg_name=header.sig_name[eeg_i], ecg_name=header.sig_name[ecg_i], fs_in=fs,
    )
    return out


def download_slpdb(data_dir: str | Path, records: Sequence[str] = SLPDB_RECORDS) -> None:
    data_dir = Path(data_dir)
    missing = [r for r in records if not (data_dir / f"{r}.hea").exists()]
    if missing:
        print(f"Downloading {len(missing)} slpdb records to {data_dir} ...")
        wfdb.dl_database("slpdb", dl_dir=str(data_dir), records=missing)


def _future_any(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """y[i] = max(x[i+1 .. i+k]); valid[i] = all k future epochs exist."""
    n = len(x)
    y = np.zeros(n, np.int64)
    valid = np.zeros(n, bool)
    for i in range(n - k):
        y[i] = x[i + 1:i + 1 + k].max()
        valid[i] = True
    return y, valid


# --------------------------------------------------------------------------- #
# PyTorch Dataset
# --------------------------------------------------------------------------- #
class SLPDBDataset(Dataset):
    """
    Args:
        records:      record names for THIS split only.
        seq_len:      odd number of consecutive epochs per sample (context stays
                      inside one record, so it cannot cross a split).
        norm:         "train" | "record"   (see module docstring)
        norm_stats:   (median[C], iqr[C]) from the TRAIN dataset. Required for
                      val/test when norm="train"; computed here if this is the
                      training split (is_train=True).
        hrv_stats:    (mean, std) of HRV features from the TRAIN dataset.
        cardiac_horizon: 0 = proxy event in the current epoch (detection);
                      k>0 = any proxy event in the next k epochs (forecasting).
        return_hrv:   also return HRV features. Do NOT feed them to a model
                      that predicts cardiac_proxy (the label is built from them).
    """

    def __init__(self, records: Sequence[str], data_dir: str | Path = "slpdb",
                 cache_dir: str | Path = "slpdb_cache", cfg: PrepConfig | None = None,
                 seq_len: int = 1, download: bool = True, drop_unscored: bool = True,
                 norm: str = "train", is_train: bool = False,
                 norm_stats: tuple[np.ndarray, np.ndarray] | None = None,
                 hrv_stats: tuple[np.ndarray, np.ndarray] | None = None,
                 clip: float = 20.0, cardiac_horizon: int = 0, return_hrv: bool = False):
        assert seq_len >= 1 and seq_len % 2 == 1, "seq_len must be a positive odd number"
        assert norm in ("train", "record")
        if not is_train and norm == "train" and norm_stats is None:
            raise ValueError("Held-out split with norm='train' needs norm_stats from the train set.")
        if not is_train and hrv_stats is None:
            raise ValueError("Held-out split needs hrv_stats from the train set.")

        self.cfg = cfg or PrepConfig()
        self.records, self.seq_len, self.clip = list(records), seq_len, clip
        self.norm, self.is_train, self.return_hrv = norm, is_train, return_hrv
        self.cardiac_horizon = cardiac_horizon
        if download:
            download_slpdb(data_dir, self.records)

        self.data: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []
        for ri, rec in enumerate(self.records):
            npz = np.load(preprocess_record(rec, data_dir, cache_dir, self.cfg))
            d = {k: npz[k] for k in npz.files}
            if cardiac_horizon > 0:
                d["cardiac_target"], d["cardiac_valid"] = _future_any(d["cardiac_proxy"], cardiac_horizon)
            else:
                d["cardiac_target"], d["cardiac_valid"] = d["cardiac_proxy"], np.ones(len(d["apnea"]), bool)
            if norm == "record":
                d["_med"], d["_iqr"] = robust_stats(d["x"])
            self.data.append(d)
            for ei in range(len(d["apnea"])):
                if drop_unscored and d["stage"][ei] < 0:
                    continue
                self.index.append((ri, ei))

        # ---- statistics: computed ONLY when this is the training split ----
        if norm == "train":
            if is_train:
                rng = np.random.default_rng(0)
                allx = np.concatenate([d["x"] for d in self.data])
                sub = allx[rng.choice(len(allx), size=min(len(allx), 2000), replace=False)]
                norm_stats = robust_stats(sub)
            self.norm_stats = norm_stats
        else:
            self.norm_stats = None
        if is_train:
            all_hrv = np.concatenate([d["hrv"][d["hrv_valid"]] for d in self.data])
            hrv_stats = (all_hrv.mean(0), all_hrv.std(0) + 1e-6)
        self.hrv_stats = hrv_stats
        self.stats_source = tuple(self.records) if is_train else None

    @property
    def subjects(self) -> set[str]:
        return {subject_of(r) for r in self.records}

    def __len__(self) -> int:
        return len(self.index)

    def labels(self, key: str = "apnea") -> np.ndarray:
        return np.array([self.data[r][key][e] for r, e in self.index])

    def record_ids(self) -> np.ndarray:
        return np.array([self.records[r] for r, _ in self.index])

    @property
    def pos_weight(self) -> torch.Tensor:
        if not self.is_train:
            raise RuntimeError("pos_weight must come from the training split.")
        y = self.labels("apnea")
        return torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float32)

    def _scale(self, x: np.ndarray, d: dict) -> np.ndarray:
        med, iqr = self.norm_stats if self.norm == "train" else (d["_med"], d["_iqr"])
        return np.clip((x - med[:, None]) / iqr[:, None], -self.clip, self.clip).astype(np.float32)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        ri, ei = self.index[i]
        d = self.data[ri]
        if self.seq_len == 1:
            x = self._scale(d["x"][ei], d)
        else:
            h = self.seq_len // 2
            idx = np.clip(np.arange(ei - h, ei + h + 1), 0, len(d["x"]) - 1)
            x = np.stack([self._scale(d["x"][j], d) for j in idx])
        out = {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "apnea": torch.tensor(d["apnea"][ei], dtype=torch.float32),
            "event_type": torch.tensor(d["event_type"][ei]),
            "arousal": torch.tensor(d["arousal"][ei], dtype=torch.float32),
            "stage": torch.tensor(d["stage"][ei]),
            "cardiac_proxy": torch.tensor(d["cardiac_target"][ei], dtype=torch.float32),
            "cardiac_valid": torch.tensor(bool(d["cardiac_valid"][ei] and d["hrv_valid"][ei])),
            "record_idx": torch.tensor(ri),
            "epoch_idx": torch.tensor(ei),
        }
        if self.return_hrv:
            mu, sd = self.hrv_stats
            hrv = (d["hrv"][ei] - mu) / sd if d["hrv_valid"][ei] else np.zeros_like(mu)
            out["hrv"] = torch.tensor(hrv, dtype=torch.float32)
        return out


# --------------------------------------------------------------------------- #
# Splits, loaders and the leakage audit
# --------------------------------------------------------------------------- #
def loso_splits(records: Sequence[str] = SLPDB_RECORDS, n_val_subjects: int = 2,
                seed: int = 0) -> Iterator[tuple[list[str], list[str], list[str]]]:
    """Leave-one-subject-out folds: (train_records, val_records, test_records)."""
    subjects = sorted({subject_of(r) for r in records})
    rng = np.random.default_rng(seed)
    for test_s in subjects:
        rest = [s for s in subjects if s != test_s]
        val_s = set(rng.choice(rest, size=n_val_subjects, replace=False)) if n_val_subjects else set()
        pick = lambda ss: [r for r in records if subject_of(r) in ss]
        yield pick(set(rest) - val_s), pick(val_s), pick({test_s})


def assert_disjoint_subjects(*splits: Sequence[str]) -> None:
    seen: dict[str, int] = {}
    for k, recs in enumerate(splits):
        for s in {subject_of(r) for r in recs}:
            if s in seen:
                raise ValueError(f"Subject {s} appears in split {seen[s]} and split {k}: leakage.")
            seen[s] = k


def make_loaders(train_recs, val_recs, test_recs, data_dir="slpdb", cache_dir="slpdb_cache",
                 cfg: PrepConfig | None = None, seq_len: int = 1, batch_size: int = 64,
                 balance: bool = True, num_workers: int = 2, norm: str = "train",
                 cardiac_horizon: int = 0):
    assert_disjoint_subjects(train_recs, val_recs, test_recs)                 # criterion 1
    cfg = cfg or PrepConfig()
    common = dict(data_dir=data_dir, cache_dir=cache_dir, cfg=cfg, seq_len=seq_len,
                  norm=norm, cardiac_horizon=cardiac_horizon)
    train = SLPDBDataset(train_recs, is_train=True, **common)
    held = dict(norm_stats=train.norm_stats, hrv_stats=train.hrv_stats, **common)  # criterion 2
    val = SLPDBDataset(val_recs, **held) if val_recs else None
    test = SLPDBDataset(test_recs, **held)

    sampler = None
    if balance:                                                               # criterion 4
        y = train.labels("apnea")
        w_cls = np.array([1.0 / max((y == 0).sum(), 1), 1.0 / max((y == 1).sum(), 1)])
        sampler = WeightedRandomSampler(torch.as_tensor(w_cls[y], dtype=torch.double),
                                        num_samples=len(y), replacement=True)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    tr_dl = DataLoader(train, sampler=sampler, shuffle=sampler is None, drop_last=True, **kw)
    va_dl = DataLoader(val, shuffle=False, **kw) if val is not None else None
    te_dl = DataLoader(test, shuffle=False, **kw)   # natural distribution, fixed order
    audit_leakage(train, val, test, tr_dl, va_dl, te_dl)
    return tr_dl, va_dl, te_dl, train


def audit_leakage(train, val, test, tr_dl=None, va_dl=None, te_dl=None, verbose=True) -> dict:
    """Runtime checks for the four leakage criteria. Raises on any failure."""
    held = [d for d in (val, test) if d is not None]
    report = {}
    # 1. subject-level isolation
    for d in held:
        overlap = train.subjects & d.subjects
        assert not overlap, f"Subject overlap train/held-out: {overlap}"
    if val is not None:
        assert not (val.subjects & test.subjects), "Subject overlap val/test"
    report["1_subject_isolation"] = "PASS"
    # 2. statistics from training only
    assert train.is_train and train.stats_source == tuple(train.records)
    for d in held:
        assert not d.is_train and d.stats_source is None
        assert d.hrv_stats is train.hrv_stats, "HRV stats not inherited from train"
        if d.norm == "train":
            assert d.norm_stats is train.norm_stats, "Amplitude stats not inherited from train"
    report["2_stats_from_train_only"] = ("PASS" if train.norm == "train"
                                         else "PASS (HRV) / per-record instance norm for amplitude")
    # 3. continuous filtering happens in preprocess_record before slicing (structural)
    report["3_filter_before_slicing"] = "PASS (structural: preprocess_record filters the full night)"
    # 4. no resampling outside the training loader
    for dl in (va_dl, te_dl):
        if dl is not None:
            assert not isinstance(dl.sampler, WeightedRandomSampler), "Resampling on held-out loader"
            assert not getattr(dl, "drop_last", False)
    report["4_sampling_train_only"] = "PASS"
    report["test_prevalence_apnea"] = float(test.labels("apnea").mean())
    if verbose:
        for k, v in report.items():
            print(f"  [audit] {k}: {v}")
    return report


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="slpdb")
    ap.add_argument("--cache_dir", default="slpdb_cache")
    ap.add_argument("--seq_len", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    cfg = PrepConfig()
    print("Config:", asdict(cfg))
    train_r, val_r, test_r = next(loso_splits())
    print(f"Fold 0 -> train {len(train_r)} recs | val {val_r} | test {test_r}")
    tr_dl, va_dl, te_dl, tr_ds = make_loaders(train_r, val_r, test_r, args.data_dir,
                                              args.cache_dir, cfg, args.seq_len, args.batch_size)
    batch = next(iter(tr_dl))
    for k, v in batch.items():
        print(f"  {k:14s} {tuple(v.shape)} {v.dtype}")
