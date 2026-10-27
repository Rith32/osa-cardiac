"""
Load recordings from outside our curated datasets.

    load_edf(edf, annotations=None)   sleep-lab EDF/EDF+ (EEG, ECG, SpO2 picked by channel name);
                                      annotations embedded in the EDF+, or a separate EDF+
                                      scoring file, NSRR/Compumedics XML, or CSV
    load_wfdb(path)                   PhysioNet/WFDB cardiology recording (.hea/.dat), ECG only
    reference_labels(path)            expert beat + rhythm labels of a WFDB record (for validation)

Everything returns (Night, ecg125). Missing pieces are allowed: without sleep stages and
scored apneas only the heart-rhythm analysis runs; without EEG the EEG features are empty.

Annotation labels are mapped by keyword (case-insensitive), e.g.
  "Obstructive Apnea", "OA", "resp_obstructiveapnea" -> obstructive
  "Hypopnea", "Obstructive Hypopnea"                  -> hypopnea
  "Central Apnea", "Mixed Apnea"                       -> central / mixed
  "Sleep stage N2", "Stage 2 sleep|2", "N2", "W", "R"  -> sleep stage
  "Arousal"                                            -> arousal
Unrecognised labels are ignored and listed in Night.meta["ignored_labels"].
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import EPOCH_S, Night, _build_night

EEG_NAMES = ["C4-M1", "C4-A1", "C3-M2", "C3-A2", "EEG C4-A1", "EEG C3-A2", "EEG", "EEG3", "EEG(sec)",
             "F4-M1", "F3-M2", "O2-M1", "O1-M2", "FPZ-CZ", "EEG FPZ-CZ", "C4", "C3"]
ECG_NAMES = ["ECG", "EKG", "ECG1", "ECG II", "ECG L", "ECGL", "ECG I", "MLII", "II", "V5", "V1",
             "ECG2", "I"]
SPO2_NAMES = ["SaO2", "SpO2", "SAO2", "SPO2", "SO2", "OSAT"]
_STAGE = {"w": "W", "wake": "W", "n1": "N1", "n2": "N2", "n3": "N3", "n4": "N3", "r": "R", "rem": "R",
          "1": "N1", "2": "N2", "3": "N3", "4": "N3", "5": "R", "0": "W"}
STAGE_CODES = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}


def classify_label(text: str) -> tuple[str, str] | None:
    """('stage', 'N2') | ('event', 'obstructive'|'mixed'|'hypopnea'|'central') | ('arousal', '') | None"""
    t = str(text).strip().lower().replace("_", " ")
    if not t:
        return None
    if "hypopnea" in t or t in ("h", "hyp"):
        return ("event", "hypopnea")
    if "mixed" in t and "apn" in t or t in ("ma", "mixedapnea"):
        return ("event", "mixed")
    if "central" in t and "apn" in t or t in ("ca", "centralapnea"):
        return ("event", "central")
    if ("obstructive" in t and "apn" in t) or t in ("oa", "obstructiveapnea", "apnea", "apnea obstructive"):
        return ("event", "obstructive")
    if "arousal" in t:
        return ("arousal", "")
    m = re.search(r"(?:sleep stage|stage)\s*([wrn]?\d?|rem|wake)\b", t)
    if m and m.group(1):
        code = m.group(1)
        if "|" in t:                                    # NSRR "Stage 2 sleep|2"
            code = t.split("|")[-1].strip()
        return ("stage", _STAGE.get(code, ""))
    if t in _STAGE and t not in ("1", "2", "3", "4", "5", "0"):
        return ("stage", _STAGE[t])
    if t.startswith("wake") or t == "rem sleep":
        return ("stage", "W" if t.startswith("wake") else "R")
    return None


def _apply(labels, duration):
    """labels: iterable of (onset_s, duration_s, text) -> stages, events, arousals, ignored."""
    stages = np.full(int(duration // EPOCH_S), -1, np.int8)
    events, arousals, ignored = [], [], set()
    for on, dur, text in labels:
        k = classify_label(text)
        if k is None:
            ignored.add(str(text)[:40])
            continue
        on, dur = float(on), float(dur or 0)
        if k[0] == "stage" and k[1]:
            e0 = int(on // EPOCH_S)
            e1 = max(e0 + 1, int(round((on + max(dur, EPOCH_S)) / EPOCH_S)))
            stages[e0:min(e1, len(stages))] = STAGE_CODES[k[1]]
        elif k[0] == "event" and dur > 0:
            events.append((on, on + dur, k[1]))
        elif k[0] == "arousal":
            arousals.append((on, on + max(dur, 3.0)))
    return stages, events, arousals, sorted(ignored)


def pick_channel(names: list[str], prefs: list[str]) -> int | None:
    """Exact match, then names ending with a preferred label ("EEG C4-M1" ~ "C4-M1"), then prefix."""
    norm = [n.upper().replace(" ", "") for n in names]
    for test in (lambda n, p: n == p, lambda n, p: n.endswith(p), lambda n, p: n.startswith(p)):
        for p in prefs:
            p = p.upper().replace(" ", "")
            for i, n in enumerate(norm):
                if test(n, p):
                    return i
    return None


def read_annotations(path: Path) -> list[tuple[float, float, str]]:
    """EDF+ annotation file, NSRR/Compumedics XML, or CSV/TSV with onset + (duration or end) + label."""
    path = Path(path)
    if path.suffix.lower() in (".edf", ".bdf"):
        import mne
        a = mne.read_annotations(path)
        return [(float(o), float(d), str(t)) for o, d, t in zip(a.onset, a.duration, a.description)]
    if path.suffix.lower() == ".xml":
        root = ET.parse(path).getroot()
        out = []
        for se in root.iter("ScoredEvent"):
            name = se.findtext("EventConcept") or se.findtext("Name") or ""
            out.append((float(se.findtext("Start") or 0), float(se.findtext("Duration") or 0), name))
        if not out:                                     # Compumedics: SleepStages list
            stages = [s.text for s in root.iter("SleepStage")]
            ep = float(root.findtext("EpochLength") or EPOCH_S)
            out = [(i * ep, ep, {"0": "W", "1": "N1", "2": "N2", "3": "N3", "4": "N3", "5": "R"}.get(s, ""))
                   for i, s in enumerate(stages)]
        return out
    df = pd.read_csv(path, sep=None, engine="python")
    cols = {c.lower().strip(): c for c in df.columns}
    on = next((cols[c] for c in ("onset", "start", "start_s", "onset_s", "time", "start_sec") if c in cols), None)
    lab = next((cols[c] for c in ("label", "kind", "description", "event", "type", "annotation", "stage")
                if c in cols), None)
    if on is None or lab is None:
        raise ValueError(f"CSV needs an onset/start column and a label column; found {list(df.columns)}")
    if any(c in cols for c in ("duration", "duration_s", "dur")):
        dur = df[next(cols[c] for c in ("duration", "duration_s", "dur") if c in cols)].astype(float)
    elif any(c in cols for c in ("end", "end_s", "stop", "offset")):
        dur = df[next(cols[c] for c in ("end", "end_s", "stop", "offset") if c in cols)].astype(float) - df[on].astype(float)
    else:
        dur = pd.Series(np.zeros(len(df)))
    return list(zip(df[on].astype(float), dur, df[lab].astype(str)))


def load_edf(edf_path: str | Path, annotations: str | Path | None = None) -> tuple[Night, np.ndarray]:
    import mne
    edf_path = Path(edf_path)
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    names = raw.ch_names
    ecg_i, eeg_i, sp_i = pick_channel(names, ECG_NAMES), pick_channel(names, EEG_NAMES), pick_channel(names, SPO2_NAMES)
    if ecg_i is None:
        raise ValueError(f"No ECG channel recognised in {names}. Rename it to 'ECG' or add it to ECG_NAMES.")
    pick = [names[i] for i in (ecg_i, eeg_i, sp_i) if i is not None]
    raw.pick(pick).load_data(verbose="ERROR")
    fs = float(raw.info["sfreq"])
    data = {n: raw.get_data(picks=[n])[0] for n in pick}
    duration = len(data[names[ecg_i]]) / fs
    labels = [(a["onset"], a["duration"], a["description"]) for a in raw.annotations]
    if annotations:
        labels += read_annotations(annotations)
    stages, events, arousals, ignored = _apply(labels, duration)
    n = _build_night(
        "upload", edf_path.stem, edf_path.stem, duration, 0.0,
        data[names[eeg_i]] * 1e6 if eeg_i is not None else None, fs,
        data[names[ecg_i]] * 1e6, fs, data[names[sp_i]] if sp_i is not None else None, fs,
        stages, events, arousals,
        meta={"source": "edf", "ecg_channel": names[ecg_i],
              "eeg_channel": names[eeg_i] if eeg_i is not None else "",
              "spo2_channel": names[sp_i] if sp_i is not None else "",
              "ignored_labels": "; ".join(ignored[:15]), "beats": "detector"})
    return n, n.ecg.astype(np.float32)


def load_wfdb(path: str | Path, channel: str | None = None) -> tuple[Night, np.ndarray]:
    """ECG-only WFDB record (path without extension). Beats come from our detector, never
    from the record's annotations, so validation compares like with like."""
    import wfdb
    path = Path(path)
    h = wfdb.rdheader(str(path))
    ecg_i = h.sig_name.index(channel) if channel else pick_channel(h.sig_name, ECG_NAMES)
    ecg_i = 0 if ecg_i is None else ecg_i
    x = wfdb.rdrecord(str(path), channels=[ecg_i]).p_signal[:, 0]
    duration = h.sig_len / h.fs
    n = _build_night("wfdb", path.name, path.name, duration, 0.0, None, h.fs, x, h.fs, None, h.fs,
                     np.full(int(duration // EPOCH_S), -1, np.int8), [], [],
                     meta={"source": "wfdb", "ecg_channel": h.sig_name[ecg_i], "beats": "detector"})
    return n, n.ecg.astype(np.float32)


BEAT_ANNOTATORS = ("atr", "ecg", "ari", "qrs", "ann")


def reference_labels(path: str | Path) -> dict | None:
    """Expert beats (time, AAMI class) and AF intervals from a WFDB record, if present."""
    import wfdb
    from .arrhythmia import AAMI
    path = Path(path)
    for ext in BEAT_ANNOTATORS:
        if path.with_suffix(f".{ext}").exists() or (path.parent / f"{path.name}.{ext}").exists():
            a = wfdb.rdann(str(path), ext)
            fs = a.fs or wfdb.rdheader(str(path)).fs
            sym = np.array(a.symbol)
            is_beat = np.isin(sym, list("NLRejAaJSVEF/fQ"))
            marks = [(s / fs, n.strip("\x00")) for s, n in zip(a.sample, a.aux_note) if n.startswith("(")]
            af, cur = [], None
            for t, name in marks:
                if name in ("(AFIB", "(AFL") and cur is None:
                    cur = t
                elif name not in ("(AFIB", "(AFL") and cur is not None:
                    af.append((cur, t)); cur = None
            if cur is not None:
                af.append((cur, a.sample[-1] / fs))
            return {"annotator": ext, "beat_t": a.sample[is_beat] / fs,
                    "beat_cls": np.array([AAMI.get(s, -1) for s in sym[is_beat]]),
                    "af_intervals": af, "has_rhythm": bool(marks)}
    return None
