"""
Dataset adapters -> one compact, dataset-independent cache file per night.

Every adapter turns a raw polysomnogram into the same `Night` fields:

    hr        heart rate (bpm) on the 2-Hz grid           from ECG R-peaks
    eeg_bp    5 EEG band powers on the 2-Hz grid           from one central EEG lead
    spo2      SpO2 (%) on the 2-Hz grid (NaN if absent)
    beats     R-peak times (s)
    stages    one sleep stage per 30-s epoch (W=0 N1=1 N2=2 N3=3 R=4, -1 unscored)
    events    respiratory events: onset/end (s) and type
              (obstructive | mixed | hypopnea | central | other)
    arousals  onset/end (s) of scored arousals

Supported sources
-----------------
* challenge2018 : PhysioNet/CinC Challenge 2018 training set (994 PSGs, exact event onsets)
* slpdb         : MIT-BIH Polysomnographic DB (16 subjects; events only at 30-s resolution)
* nsrr          : NSRR cohorts (SHHS, MESA, CFS, MrOS, ...) as EDF + NSRR XML annotations.
                  Written to the NSRR spec; untested until data access is granted.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from math import gcd

from scipy.signal import resample_poly

from .signals import (bandpass, detect_rpeaks, eeg_bandpower_on_grid, fill_nans, grid_times,
                      hr_on_grid, spo2_on_grid)

EPOCH_S = 30.0
STAGE_CODES = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "N4": 3, "R": 4, "REM": 4}
EVENT_TYPES = ("obstructive", "mixed", "hypopnea", "central", "other")
CACHE_VERSION = 1
ECG_FS = 125                        # stored ECG rate for beat classification (= SHHS ECG rate)


@dataclass
class Night:
    dataset: str
    record: str
    subject: str
    duration_s: float
    event_resolution_s: float          # 0 = exact onsets; 30 = epoch-level (SLPDB)
    hr: np.ndarray
    eeg_bp: np.ndarray
    spo2: np.ndarray
    beats: np.ndarray
    stages: np.ndarray
    ev_onset: np.ndarray
    ev_end: np.ndarray
    ev_type: np.ndarray
    ar_onset: np.ndarray
    ar_end: np.ndarray
    meta: dict = field(default_factory=dict)
    ecg: np.ndarray | None = field(default=None, repr=False)   # ECG_FS, saved separately

    def save(self, path: Path) -> None:
        if self.ecg is not None:
            save_ecg(ecg_path(path), self.ecg)
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k not in ("meta", "ecg")}
        d.update({f"meta_{k}": v for k, v in self.meta.items()})
        d["cache_version"] = CACHE_VERSION
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: Path) -> "Night":
        z = np.load(path, allow_pickle=False)
        kw = {k: z[k] for k in cls.__dataclass_fields__ if k not in ("meta", "ecg")}
        for k in ("dataset", "record", "subject"):
            kw[k] = str(kw[k])
        for k in ("duration_s", "event_resolution_s"):
            kw[k] = float(kw[k])
        kw["meta"] = {k[5:]: z[k].item() for k in z.files if k.startswith("meta_")}
        return cls(**kw)


def to_ecg_fs(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Band-pass 0.5-40 Hz and resample to ECG_FS (SHHS's ECG rate) for the beat classifier."""
    x = bandpass(fill_nans(ecg), fs, 0.5, 40.0)
    up, down = ECG_FS, int(round(fs))
    g = gcd(up, down)
    return resample_poly(x, up // g, down // g).astype(np.float16)


def ecg_path(night_path: Path) -> Path:
    return Path(night_path).with_name(Path(night_path).stem + ".ecg.npz")


def save_ecg(path: Path, ecg: np.ndarray) -> None:
    np.savez_compressed(path, ecg=ecg, fs=ECG_FS)


def load_ecg(night_path: Path) -> np.ndarray:
    return np.load(ecg_path(night_path))["ecg"].astype(np.float32)


def _pick(names: list[str], prefs: list[str]) -> int | None:
    up = [n.upper().replace(" ", "") for n in names]
    for p in prefs:
        p = p.upper().replace(" ", "")
        for i, n in enumerate(up):
            if n == p:
                return i
    for p in prefs:
        p = p.upper().replace(" ", "")
        for i, n in enumerate(up):
            if n.startswith(p):
                return i
    return None


def _build_night(dataset, record, subject, duration_s, res, eeg, eeg_fs, ecg, ecg_fs,
                 spo2, spo2_fs, stages, events, arousals, ref_beats=None, meta=None) -> Night:
    beats = ref_beats if ref_beats is not None else detect_rpeaks(ecg, ecg_fs)
    ecg_store = to_ecg_fs(ecg, ecg_fs)
    if eeg is not None:
        bp, _ = eeg_bandpower_on_grid(eeg, eeg_fs, duration_s)
    else:                                   # ECG-only recording (e.g. Holter / cardiology ECG)
        bp = np.full((len(grid_times(duration_s)), 5), np.nan, np.float32)
    sp = (spo2_on_grid(spo2, spo2_fs, duration_s) if spo2 is not None
          else np.full(len(bp), np.nan, np.float32))
    ev = np.array(events, dtype=object).reshape(-1, 3)
    ar = np.array(arousals, float).reshape(-1, 2)
    order = np.argsort(ev[:, 0].astype(float)) if len(ev) else np.array([], int)
    ev = ev[order]
    return Night(
        dataset=dataset, record=record, subject=subject, duration_s=float(duration_s),
        event_resolution_s=float(res), hr=hr_on_grid(beats, duration_s), eeg_bp=bp, spo2=sp,
        beats=np.asarray(beats, float), stages=np.asarray(stages, np.int8),
        ev_onset=ev[:, 0].astype(float), ev_end=ev[:, 1].astype(float),
        ev_type=ev[:, 2].astype(str) if len(ev) else np.array([], "<U12"),
        ar_onset=ar[:, 0], ar_end=ar[:, 1], meta=meta or {}, ecg=ecg_store)


# --------------------------------------------------------------------------- #
# PhysioNet / CinC Challenge 2018
# --------------------------------------------------------------------------- #
C2018_EVENT_MAP = {"resp_obstructiveapnea": "obstructive", "resp_mixedapnea": "mixed",
                   "resp_hypopnea": "hypopnea", "resp_centralapnea": "central"}


def challenge2018_records(data_dir: Path) -> list[str]:
    return sorted(p.stem for p in Path(data_dir).glob("training/*/*.hea"))


def load_challenge2018(data_dir: Path, record: str) -> Night:
    import wfdb
    path = str(Path(data_dir) / "training" / record / record)
    h = wfdb.rdheader(path)
    eeg_i = _pick(h.sig_name, ["C4-M1", "C3-M2", "F4-M1", "F3-M2"])
    ecg_i = _pick(h.sig_name, ["ECG"])
    sp_i = _pick(h.sig_name, ["SaO2", "SpO2"])
    chans = [eeg_i, ecg_i] + ([sp_i] if sp_i is not None else [])
    rec = wfdb.rdrecord(path, channels=chans)
    fs = float(h.fs)
    sig = rec.p_signal
    duration = h.sig_len / fs

    ann = wfdb.rdann(path, "arousal")
    n_epochs = int(duration // EPOCH_S)
    stages = np.full(n_epochs, -1, np.int8)
    stage_marks = [(s / fs, STAGE_CODES[a]) for s, a in zip(ann.sample, ann.aux_note)
                   if a in STAGE_CODES]
    for (t, code), nxt in zip(stage_marks, stage_marks[1:] + [(duration, None)]):
        stages[int(round(t / EPOCH_S)):int(round(nxt[0] / EPOCH_S))] = code

    events, arousals, open_ = [], [], {}
    for s, a in zip(ann.sample, ann.aux_note):
        t = s / fs
        if a.startswith("("):
            open_[a[1:]] = t
        elif a.endswith(")") and a[:-1] in open_:
            name, t0 = a[:-1], open_.pop(a[:-1])
            if name.startswith("resp_"):
                events.append((t0, t, C2018_EVENT_MAP.get(name, "other")))
            elif name.startswith("arousal"):
                arousals.append((t0, t))
    return _build_night(
        "challenge2018", record, record, duration, 0.0,
        sig[:, 0], fs, sig[:, 1], fs, sig[:, 2] if sp_i is not None else None, fs,
        stages, events, arousals, meta={"eeg_name": h.sig_name[eeg_i], "beats": "detector"})


# --------------------------------------------------------------------------- #
# MIT-BIH Polysomnographic Database (slpdb)
# --------------------------------------------------------------------------- #
SLPDB_RECORDS = ["slp01a", "slp01b", "slp02a", "slp02b", "slp03", "slp04", "slp14", "slp16",
                 "slp32", "slp37", "slp41", "slp45", "slp48", "slp59", "slp60", "slp61",
                 "slp66", "slp67x"]
_SLPDB_STAGE = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
_SLPDB_BEATS = set("NLRBAaJSVrFejnE/fQ?")


def slpdb_subject(record: str) -> str:
    return re.match(r"slp\d+", record).group(0)        # slp01a/slp01b -> slp01


def load_slpdb(data_dir: Path, record: str, beats: str = "reference") -> Night:
    """SLPDB marks events per 30-s epoch, so consecutive event epochs are merged
    into one episode whose onset/end are only known to +-30 s."""
    import wfdb
    path = str(Path(data_dir) / record)
    h = wfdb.rdheader(path)
    eeg_i = _pick(h.sig_name, ["EEG (C4-A1)", "EEG (C3-A2)", "EEG (O2-A1)", "EEG"])
    ecg_i = _pick(h.sig_name, ["ECG"])
    sp_i = _pick(h.sig_name, ["SO2", "SaO2", "SpO2"])
    chans = [eeg_i, ecg_i] + ([sp_i] if sp_i is not None else [])
    rec = wfdb.rdrecord(path, channels=chans)
    fs = float(h.fs)
    duration = h.sig_len / fs

    st = wfdb.rdann(path, "st")
    n_epochs = int(duration // EPOCH_S)
    stages = np.full(n_epochs, -1, np.int8)
    flags = np.zeros(n_epochs, "<U12")
    arousal = np.zeros(n_epochs, bool)
    for s, aux in zip(st.sample, st.aux_note):
        tok = aux.replace("\x00", "").split()
        e = int(round(s / fs / EPOCH_S))
        if not tok or e >= n_epochs:
            continue
        stages[e] = _SLPDB_STAGE.get(tok[0], -1)
        ev = set(tok[1:])
        if ev & {"OA", "X"}:
            flags[e] = "obstructive"
        elif ev & {"H", "HA"}:
            flags[e] = "hypopnea"
        elif ev & {"CA", "CAA"}:
            flags[e] = "central"
        arousal[e] = bool(ev & {"A", "HA", "X", "CAA", "LA"})

    events, e = [], 0
    while e < n_epochs:
        if flags[e]:
            j = e
            while j + 1 < n_epochs and flags[j + 1]:
                j += 1
            kinds = set(flags[e:j + 1])
            kind = ("obstructive" if "obstructive" in kinds else
                    "hypopnea" if "hypopnea" in kinds else "central")
            events.append((e * EPOCH_S, (j + 1) * EPOCH_S, kind))
            e = j + 1
        else:
            e += 1
    arousals = [(e * EPOCH_S, (e + 1) * EPOCH_S) for e in np.flatnonzero(arousal)]

    ref = None
    if beats == "reference":
        a = wfdb.rdann(path, "ecg")
        keep = np.array([s in _SLPDB_BEATS for s in a.symbol])
        ref = np.sort(a.sample[keep] / fs)
    return _build_night(
        "slpdb", record, slpdb_subject(record), duration, EPOCH_S,
        rec.p_signal[:, 0], fs, rec.p_signal[:, 1], fs,
        rec.p_signal[:, 2] if sp_i is not None else None, fs, stages, events, arousals,
        ref_beats=ref, meta={"eeg_name": h.sig_name[eeg_i], "beats": beats})


# --------------------------------------------------------------------------- #
# NSRR cohorts (SHHS, MESA, CFS, MrOS ...): EDF + *-nsrr.xml
# --------------------------------------------------------------------------- #
NSRR_EEG = ["C4-M1", "C4-A1", "EEG", "EEG3", "C3-M2", "C3-A2", "EEG(sec)", "EEG2"]
NSRR_ECG = ["ECG", "EKG", "ECG1", "ECG L", "ECGL"]
NSRR_SPO2 = ["SaO2", "SpO2", "SAO2", "SPO2"]


def nsrr_pairs(data_dir: Path) -> list[tuple[Path, Path]]:
    """Pair every EDF under data_dir with its NSRR XML (same stem + '-nsrr.xml')."""
    xmls = {p.name.replace("-nsrr.xml", ""): p for p in Path(data_dir).rglob("*-nsrr.xml")}
    return [(edf, xmls[edf.stem]) for edf in sorted(Path(data_dir).rglob("*.edf"))
            if edf.stem in xmls]


def nsrr_subject(stem: str) -> str:
    """shhs1-200001 and shhs2-200001 are the same person -> '200001'."""
    m = re.search(r"(\d{4,})$", stem)
    return m.group(1) if m else stem


def _nsrr_event(concept: str) -> tuple[str, str] | None:
    c = concept.lower()
    if "stage" in c or "rem sleep" in c or c.startswith("wake"):
        code = c.split("|")[-1].strip()
        return ("stage", {"0": "W", "1": "N1", "2": "N2", "3": "N3", "4": "N3", "5": "R"}
                .get(code, ""))
    if "obstructive apnea" in c:
        return ("event", "obstructive")
    if "mixed apnea" in c:
        return ("event", "mixed")
    if "central apnea" in c:
        return ("event", "central")
    if "hypopnea" in c:
        return ("event", "hypopnea")
    if c.startswith("arousal"):
        return ("arousal", "")
    return None


def load_nsrr(edf_path: Path, xml_path: Path, cohort: str = "nsrr") -> Night:
    import mne
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    names = raw.ch_names
    eeg_i, ecg_i, sp_i = _pick(names, NSRR_EEG), _pick(names, NSRR_ECG), _pick(names, NSRR_SPO2)
    if eeg_i is None or ecg_i is None:
        raise ValueError(f"{edf_path.name}: missing EEG/ECG in {names}")
    pick = [names[i] for i in (eeg_i, ecg_i, sp_i) if i is not None]
    raw.pick(pick).load_data(verbose="ERROR")
    fs = float(raw.info["sfreq"])
    data = raw.get_data()
    data[:2] *= 1e6 if np.nanmedian(np.abs(data[0])) < 1e-2 else 1.0   # V -> uV for EEG/ECG
    duration = data.shape[1] / fs

    n_epochs = int(duration // EPOCH_S)
    stages = np.full(n_epochs, -1, np.int8)
    events, arousals = [], []
    for se in ET.parse(xml_path).getroot().iter("ScoredEvent"):
        concept = (se.findtext("EventConcept") or "")
        kind = _nsrr_event(concept)
        if kind is None:
            continue
        t0 = float(se.findtext("Start") or 0)
        t1 = t0 + float(se.findtext("Duration") or 0)
        if kind[0] == "stage" and kind[1]:
            stages[int(t0 // EPOCH_S):int(round(t1 / EPOCH_S))] = STAGE_CODES[kind[1]]
        elif kind[0] == "event":
            events.append((t0, t1, kind[1]))
        elif kind[0] == "arousal":
            arousals.append((t0, t1))
    return _build_night(
        cohort, edf_path.stem, nsrr_subject(edf_path.stem), duration, 0.0,
        data[0], fs, data[1], fs, data[2] if sp_i is not None else None, fs,
        stages, events, arousals, meta={"eeg_name": names[eeg_i], "beats": "detector"})


# --------------------------------------------------------------------------- #
# Cache driver
# --------------------------------------------------------------------------- #
def cache_path(cache_dir: Path, dataset: str, record: str) -> Path:
    p = Path(cache_dir) / dataset
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{record}.npz"


def night_files(cache_dir: Path, dataset: str) -> list[Path]:
    return [p for p in sorted((Path(cache_dir) / dataset).glob("*.npz")) if not p.name.endswith(".ecg.npz")]


def load_cached(cache_dir: Path, dataset: str) -> list[Night]:
    return [Night.load(p) for p in night_files(cache_dir, dataset)]
