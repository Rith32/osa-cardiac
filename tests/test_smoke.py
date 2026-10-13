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


if __name__ == "__main__":
    for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        f()
        print("ok", f.__name__)
