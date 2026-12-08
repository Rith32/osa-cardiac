"""Synthetic end-to-end check: python -m pytest tests/  (or python tests/test_smoke.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from osa_cardiac.datasets import Night  # noqa: E402
from osa_cardiac.features import event_table, window_table  # noqa: E402
from osa_cardiac.signals import GRID_HZ, detect_rpeaks, hr_on_grid  # noqa: E402


def synthetic_ecg(fs=200, dur=120, hr=60):
    t = np.arange(int(fs * dur)) / fs
    beats = np.arange(0.5, dur - 0.5, 60 / hr)
    x = sum(np.exp(-((t - b) ** 2) / (2 * 0.01 ** 2)) for b in beats)
    return x + 0.02 * np.random.default_rng(0).standard_normal(len(t)), beats


def test_qrs_detector_finds_beats():
    x, beats = synthetic_ecg()
    det = detect_rpeaks(x, 200)
    assert abs(len(det) - len(beats)) <= 2
    assert np.median(np.abs(det[:10] - beats[:10])) < 0.02


def test_inverted_ecg():
    x, beats = synthetic_ecg()
    assert abs(len(detect_rpeaks(-x, 200)) - len(beats)) <= 2


def test_event_response_is_measured():
    dur = 1800.0
    n_grid = int(dur * GRID_HZ)
    beats = np.arange(0, dur, 1.0)                     # 60 bpm
    # add a heart-rate surge (shorter RR) right after an event ending at 900 s
    surge = (beats > 900) & (beats < 915)
    rr = np.diff(beats)
    rr[surge[:-1]] = 0.75                               # 80 bpm
    beats = np.concatenate([[0], np.cumsum(rr)])
    n = Night("synthetic", "r1", "s1", dur, 0.0, hr_on_grid(beats, dur),
              np.ones((n_grid, 5), np.float32), np.full(n_grid, 97, np.float32), beats,
              np.full(int(dur // 30), 2, np.int8), np.array([880.0]), np.array([900.0]),
              np.array(["obstructive"]), np.array([]), np.array([]))
    ev = event_table(n)
    assert len(ev) == 1 and ev.dhr.iloc[0] > 10
    w = window_table(n)
    assert w.y.sum() >= 1 and set(w.columns) >= {"cov_hours", "eeg_rel_alpha", "ecg_hr_mean"}


def _ecg125_with_gap(gap_start, gap_len, flat=False, dur=60):
    fs = 125
    rng = np.random.default_rng(1)
    t = np.arange(dur * fs) / fs
    beats = [b for b in np.arange(0.5, dur - 0.5, 0.9) if not (gap_start < b < gap_start + gap_len)]
    x = 0.02 * rng.standard_normal(len(t))
    for b in beats:
        x += np.exp(-((t - b) ** 2) / (2 * 0.012 ** 2))
    if flat:
        x[int((gap_start + 0.4) * fs):int((gap_start + gap_len - 0.3) * fs)] = 0.0
    return x.astype(np.float32), np.array(beats)


def test_real_pause_kept_and_dropout_rejected():
    from osa_cardiac.clinical import pause_is_real
    x, b = _ecg125_with_gap(30.0, 3.6)
    i = int(np.flatnonzero(np.diff(b) > 2)[0]) + 1
    assert pause_is_real(x, b, i)                       # genuine pause: noisy baseline, no beats
    x, b = _ecg125_with_gap(30.0, 3.6, flat=True)
    i = int(np.flatnonzero(np.diff(b) > 2)[0]) + 1
    assert not pause_is_real(x, b, i)                   # flat line: lost signal


def test_episodes_without_apneas_are_numeric():
    """Regression: an ECG-only night has no apneas; the 'seconds after apnea' column must stay numeric."""
    from osa_cardiac.clinical import episodes
    from osa_cardiac.datasets import Night
    dur = 600.0
    n_grid = int(dur * GRID_HZ)
    beats = np.arange(0.5, dur, 0.8)
    cls = np.zeros(len(beats), int)
    cls[100:104] = 2                                     # a 4-beat ventricular run
    night = Night("t", "r", "s", dur, 0.0, hr_on_grid(beats, dur), np.full((n_grid, 5), np.nan, np.float32),
                  np.full(n_grid, np.nan, np.float32), beats, np.full(int(dur // 30), -1, np.int8),
                  np.array([]), np.array([]), np.array([], dtype="<U12"), np.array([]), np.array([]))
    ann = {"beat_t": beats, "beat_cls": cls, "af_t": np.array([]), "af_p": np.array([]),
           "pause_t": np.array([]), "brady_t": np.array([])}
    ep = episodes(night, ann)
    assert len(ep) >= 1 and ep.s_after_apnea_end.dtype.kind == "f" and not ep.after_apnea.any()
    ep.s_after_apnea_end.round(0)                        # the call that used to crash the app


def test_label_mapping():
    from osa_cardiac.loaders import classify_label
    assert classify_label("Obstructive Apnea") == ("event", "obstructive")
    assert classify_label("Obstructive Hypopnea") == ("event", "hypopnea")
    assert classify_label("Sleep stage N2") == ("stage", "N2")
    assert classify_label("Stage 2 sleep|2") == ("stage", "N2")
    assert classify_label("Sleep stage W") == ("stage", "W")
    assert classify_label("Central Apnea") == ("event", "central")
    assert classify_label("Lights off") is None


if __name__ == "__main__":
    for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        f()
        print("ok", f.__name__)
