"""
Raw multichannel signals for any time window of a recording (for the signal viewer).

The analysis cache keeps only derived signals (heart rate, EEG band power, 125-Hz ECG), so the
viewer reads raw EEG / airflow / effort / SpO2 on demand from the original file:
  * Challenge 2018  data/raw/challenge2018/training/<rec>/<rec>.mat  (fetched on request, ~130 MB)
  * SLPDB           data/raw/slpdb/<rec>.dat
  * uploaded EDF    the EDF itself (via MNE, read lazily)
  * uploaded WFDB   the .hea/.dat record
Each window is padded, filtered for display by channel type, then cropped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .signals import bandpass, fill_nans

ROOT = Path(__file__).resolve().parents[1]
C2018 = ROOT / "data" / "raw" / "challenge2018"
SLPDB = ROOT / "data" / "raw" / "slpdb"
MIRROR = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/training"
PAD = 5.0


def kind_of(name: str) -> str:
    n = name.upper()
    if any(k in n for k in ("SAO2", "SPO2", "SO2", "OSAT")):
        return "spo2"
    if any(k in n for k in ("ECG", "EKG", "MLII")) or n in ("II", "I", "V1", "V5"):
        return "ecg"
    if any(k in n for k in ("AIRFLOW", "FLOW", "NASAL", "THERM", "PRESS")):
        return "airflow"
    if any(k in n for k in ("CHEST", "THOR", "ABD", "EFFORT", "RESP")):
        return "effort"
    if any(k in n for k in ("EOG", "E1-", "E2-", "LOC", "ROC")):
        return "eog"
    if any(k in n for k in ("EMG", "CHIN")):
        return "emg"
    if "EEG" in n or any(n.startswith(p) for p in ("C3", "C4", "F3", "F4", "O1", "O2", "FP", "FZ", "CZ", "PZ")):
        return "eeg"
    return "other"


DEFAULT_ORDER = ["eeg", "eog", "ecg", "airflow", "effort", "spo2"]
UNITS = {"eeg": "µV", "eog": "µV", "emg": "µV", "ecg": "mV", "airflow": "a.u.", "effort": "a.u.",
         "spo2": "%", "other": ""}


def display_filter(x: np.ndarray, fs: float, kind: str) -> np.ndarray:
    x = fill_nans(x)
    if len(x) < fs:
        return x
    try:
        if kind in ("eeg", "eog"):
            return bandpass(x, fs, 0.3, 35.0)
        if kind == "emg":
            return bandpass(x, fs, 10.0, min(100.0, 0.45 * fs))
        if kind == "ecg":
            return bandpass(x, fs, 0.5, 40.0)
        if kind in ("airflow", "effort"):
            return bandpass(x, fs, 0.05, min(2.0, 0.45 * fs))
    except ValueError:
        pass
    return x


class RawSource:
    """Lazy reader for one recording. `source` is the path the analysis was loaded from
    (EDF / .hea) or a dataset record name."""

    def __init__(self, dataset: str, record: str, source: str | None = None):
        self.dataset, self.record, self.source = dataset, record, source
        self._edf = None

    # -------------------------------------------------------------- location
    def _wfdb_path(self) -> Path | None:
        if self.source and str(self.source).lower().endswith((".hea", ".dat")):
            return Path(self.source).with_suffix("")
        if self.dataset == "challenge2018":
            return C2018 / "training" / self.record / self.record
        if self.dataset in ("slpdb", "slpdb_detector"):
            return SLPDB / self.record
        return None

    def _edf_path(self) -> Path | None:
        if self.source and str(self.source).lower().endswith((".edf", ".rec", ".bdf")):
            return Path(self.source)
        return None

    def available(self) -> bool:
        if self._edf_path():
            return self._edf_path().exists()
        p = self._wfdb_path()
        return bool(p) and p.with_suffix(".hea").exists() and (
            p.with_suffix(".mat").exists() or p.with_suffix(".dat").exists())

    def can_fetch(self) -> bool:
        return self.dataset == "challenge2018" and not self.available()

    def fetch(self) -> None:
        """Download one Challenge 2018 night's raw signals (~130 MB) from PhysioNet's mirror."""
        from .physionet import _get
        d = C2018 / "training" / self.record
        for ext in ("hea", "mat"):
            if not _get(f"{MIRROR}/{self.record}/{self.record}.{ext}", d / f"{self.record}.{ext}"):
                raise RuntimeError(f"Could not download {self.record}.{ext}")

    # -------------------------------------------------------------- reading
    def channels(self) -> list[str]:
        if self._edf_path():
            return list(self._raw().ch_names)
        import wfdb
        return list(wfdb.rdheader(str(self._wfdb_path())).sig_name)

    def default_channels(self, preferred_eeg: str | None = None) -> list[str]:
        names = self.channels()
        out = []
        for k in DEFAULT_ORDER:
            cands = [n for n in names if kind_of(n) == k]
            if not cands:
                continue
            if k == "eeg" and preferred_eeg:
                cands = sorted(cands, key=lambda n: 0 if preferred_eeg.replace(" ", "").upper() in
                               n.replace(" ", "").upper() else 1)
            out.append(cands[0])
            if k == "effort" and len(cands) > 1:
                out.append(cands[1])                          # chest and abdomen
        return out

    def _raw(self):
        if self._edf is None:
            import mne
            self._edf = mne.io.read_raw_edf(self._edf_path(), preload=False, verbose="ERROR")
        return self._edf

    def read(self, names: list[str], t0: float, t1: float) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
        """{channel: (time_s, values, kind)} for [t0, t1], display-filtered."""
        a, b = max(0.0, t0 - PAD), t1 + PAD
        out = {}
        if self._edf_path():
            raw = self._raw()
            fs = raw.info["sfreq"]
            i0, i1 = int(a * fs), min(int(b * fs), raw.n_times)
            data = raw.get_data(picks=names, start=i0, stop=i1)
            for n, x in zip(names, data):
                k = kind_of(n)
                x = x * (1e6 if k in ("eeg", "eog", "emg") else 1e3 if k == "ecg" else 1.0)
                out[n] = (fs, i0, display_filter(x, fs, k), k)
        else:
            import wfdb
            p = str(self._wfdb_path())
            h = wfdb.rdheader(p)
            fs = float(h.fs)
            i0, i1 = int(a * fs), min(int(b * fs), h.sig_len)
            rec = wfdb.rdrecord(p, sampfrom=i0, sampto=i1, channel_names=names)
            for j, n in enumerate(rec.sig_name):
                k = kind_of(n)
                x = rec.p_signal[:, j]
                if k == "ecg" and np.nanmedian(np.abs(x)) > 5:   # stored in µV -> mV
                    x = x / 1000.0
                out[n] = (fs, i0, display_filter(x, fs, k), k)
        res = {}
        for n, (fs, i0, x, k) in out.items():
            t = (i0 + np.arange(len(x))) / fs
            m = (t >= t0) & (t <= t1)
            res[n] = (t[m], x[m], k)
        return res


def minmax_decimate(t: np.ndarray, x: np.ndarray, max_points: int = 6000):
    """Keep each bin's min and max so sharp peaks (QRS, spikes) survive downsampling."""
    if len(x) <= max_points:
        return t, x
    k = int(np.ceil(len(x) / (max_points / 2)))
    n = len(x) // k
    xr, tr = x[:n * k].reshape(n, k), t[:n * k].reshape(n, k)
    imin, imax = xr.argmin(1), xr.argmax(1)
    first = np.minimum(imin, imax)
    second = np.maximum(imin, imax)
    rows = np.arange(n)
    tt = np.column_stack([tr[rows, first], tr[rows, second]]).ravel()
    xx = np.column_stack([xr[rows, first], xr[rows, second]]).ravel()
    return tt, xx
