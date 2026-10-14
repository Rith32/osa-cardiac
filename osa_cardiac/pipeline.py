"""
One object that runs every trained model on one night and returns a single report.

    from osa_cardiac.pipeline import OSACardiacModel
    model = OSACardiacModel("models")
    report = model.analyze_record("tr03-0005")        # or analyze(night, ecg125)
    print(report["text"])

Steps for one night:
  1. sleep-apnea summary (obstructive AHI, oxygen, sleep time)
  2. every heartbeat labelled by BeatNet, AF by AFNet, pauses/bradycardia by rule
  3. ectopic-beat rate right after apneas vs. apnea-free sleep (this night only)
  4. for each apnea: P(large heart-rate surge)
  5. heart-disease rhythm signature score
The report is a research summary for one recording, not a diagnosis.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import apnea_arrhythmia as AA, arrhythmia as A, datasets as D, features as F
from . import heart_risk as H

ROOT = Path(__file__).resolve().parents[1]


class OSACardiacModel:
    def __init__(self, models_dir: str | Path = ROOT / "models"):
        import torch
        md = Path(models_dir)
        dev = A.device()
        self.beatnet, self.afnet = A.build_beatnet(), A.build_afnet()
        self.beatnet.load_state_dict(torch.load(md / "beatnet.pt", map_location="cpu"))
        self.afnet.load_state_dict(torch.load(md / "afnet.pt", map_location="cpu"))
        self.beatnet.to(dev).eval()
        self.afnet.to(dev).eval()
        self.cardiac = joblib.load(md / "cardiac_response.joblib")
        self.forecast = joblib.load(md / "apnea_forecast.joblib")
        self.heart = joblib.load(md / "heart_risk.joblib")

    # ------------------------------------------------------------------ #
    @staticmethod
    def load_record(name: str, cache_dir: Path = ROOT / "data" / "cache"):
        """Cached night (+ its 125-Hz ECG) by record name or .npz path; raw files otherwise."""
        p = Path(name)
        if p.suffix != ".npz":
            hits = [cache_dir / ds / f"{name}.npz" for ds in ("challenge2018", "slpdb")]
            p = next((h for h in hits if h.exists()), None)
        if p is not None and D.ecg_path(p).exists():
            return D.Night.load(p), D.load_ecg(p)
        n = (D.load_slpdb(ROOT / "data" / "raw" / "slpdb", name) if name.startswith("slp")
             else D.load_challenge2018(ROOT / "data" / "raw" / "challenge2018", name))
        return n, n.ecg.astype(np.float32)

    def analyze_record(self, name: str) -> dict:
        return self.analyze(*self.load_record(name))

    @staticmethod
    def _score(bundle, df):
        X = df.reindex(columns=bundle["features"]).to_numpy(float)
        p = bundle["model"].predict_proba(X)[:, 1]
        return p, p >= bundle["threshold"]

    # ------------------------------------------------------------------ #
    def analyze(self, n: D.Night, ecg125: np.ndarray) -> dict:
        r: dict = {"record": n.record}
        s = F.subject_summary(n)
        r["sleep"] = {"total_sleep_h": round(s["tst_h"], 2), "obstructive_ahi": round(s["oahi"], 1),
                      "severity": ("none" if s["oahi"] < 5 else "mild" if s["oahi"] < 15 else
                                   "moderate" if s["oahi"] < 30 else "severe"),
                      "time_spo2_below_90_pct": round(s["t90"], 1) if np.isfinite(s["t90"]) else None}

        ann = A.annotate_night(ecg125, n.beats, self.beatnet, self.afnet)
        c, h = ann["beat_cls"], max(s["tst_h"], 1e-6)
        afp = ann["af_p"].astype(float)
        r["arrhythmia"] = {"beats": int(len(c)), "ventricular_ectopic_per_h": round((c == 2).sum() / h, 1),
                           "supraventricular_ectopic_per_h": round((c == 1).sum() / h, 1),
                           "af_percent_of_night": round(100 * float((afp >= 0.5).mean()), 1) if len(afp) else 0.0,
                           "pauses_over_2s": int(len(ann["pause_t"])),
                           "bradycardia_runs": int(len(ann["brady_t"]))}

        seg = AA.segment_table(n, ann)
        trig = {}
        if len(seg) and seg.exposed.nunique() == 2:
            after, ctrl = seg[seg.exposed == 1], seg[seg.exposed == 0]
            ra = (after.n_v + after.n_s).sum() / after.n_beats.sum() * 1000
            rc = (ctrl.n_v + ctrl.n_s).sum() / ctrl.n_beats.sum() * 1000
            trig = {"ectopic_per_1000_beats_after_apnea": round(ra, 2),
                    "ectopic_per_1000_beats_apnea_free_sleep": round(rc, 2),
                    "ratio": round(ra / rc, 2) if rc > 0 else None}
        r["apnea_triggered_ectopy"] = trig

        ev = F.event_table(n, require_clean_pre=False)
        ev = ev[(ev.eeg_valid > 0.5) & (ev.ecg_valid > 0.5)]
        if len(ev):
            _, hi = self._score(self.cardiac, ev)
            r["apnea_events"] = {"scored": int(len(ev)), "predicted_large_hr_surge": int(hi.sum()),
                                 "median_hr_surge_bpm": round(float(ev.dhr.median()), 1)}
        f = H.night_rhythm_features(ann["beat_t"], c)
        if f:
            hr = self.heart
            score = float(hr["model"].predict_proba(pd.DataFrame([f])[hr["features"]].to_numpy(float))[0, 1])
            r["heart_disease_rhythm_score"] = round(score, 2)
        r["text"] = self.explain(r)
        return r

    @staticmethod
    def explain(r: dict) -> str:
        sl, ar = r["sleep"], r["arrhythmia"]
        lines = [f"Record {r['record']}: {sl['total_sleep_h']} h of sleep, obstructive AHI "
                 f"{sl['obstructive_ahi']} events/h ({sl['severity']} sleep apnea), "
                 + (f"{sl['time_spo2_below_90_pct']}% of the night with oxygen below 90%."
                    if sl["time_spo2_below_90_pct"] is not None else "oxygen not recorded.")]
        lines.append(f"Heart rhythm: {ar['ventricular_ectopic_per_h']} ventricular and "
                     f"{ar['supraventricular_ectopic_per_h']} supraventricular extra beats per hour; "
                     f"AF-like rhythm in {ar['af_percent_of_night']}% of the night; "
                     f"{ar['pauses_over_2s']} pauses > 2 s.")
        t = r.get("apnea_triggered_ectopy") or {}
        if t.get("ratio") is not None:
            lines.append(f"Extra beats were {t['ratio']}x as frequent in the 90 s after apneas as in "
                         f"apnea-free sleep ({t['ectopic_per_1000_beats_after_apnea']} vs "
                         f"{t['ectopic_per_1000_beats_apnea_free_sleep']} per 1000 beats).")
        e = r.get("apnea_events")
        if e:
            lines.append(f"{e['predicted_large_hr_surge']} of {e['scored']} apneas were predicted to cause a "
                         f"large heart-rate surge (median surge {e['median_hr_surge_bpm']} bpm).")
        if "heart_disease_rhythm_score" in r:
            lines.append(f"Heart-disease rhythm score {r['heart_disease_rhythm_score']} (0-1; similarity of the "
                         "night-time rhythm to heart-failure / sudden-death recordings).")
        lines.append("Research output only - not a medical diagnosis.")
        return "\n".join(lines)
