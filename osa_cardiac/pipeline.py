"""
One object that runs every trained model on one night and returns a single report.

    from osa_cardiac.pipeline import OSACardiacModel
    model = OSACardiacModel("models")
    report = model.analyze_record("tr03-0005")        # or analyze(night, ecg125)
    print(report["text"])

Steps for one night:
  1. sleep-apnea summary (obstructive AHI, oxygen, sleep time) when sleep/apneas are scored
  2. every heartbeat labelled by BeatNet, AF by AFNet, pauses/bradycardia by rule
  3. Holter-style metrics and arrhythmia episodes (NSVT, couplets, bigeminy, AF, pauses)
  4. ectopic-beat rate right after apneas vs. apnea-free sleep (this night only)
  5. for each apnea: P(large heart-rate surge)
  6. heart-disease rhythm signature score, and rule-based flags for clinician review
The report is a research summary for one recording, not a diagnosis.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import apnea_arrhythmia as AA, arrhythmia as A, datasets as D, features as F
from . import clinical as C, heart_risk as H, loaders as L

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
        # The models were saved with scikit-learn 1.7.1. Loading them under another 1.7.x release warns,
        # but predictions were checked to be identical (to 1e-15), so that one warning is silenced.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")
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
    def load_any(path: str | Path, annotations: str | Path | None = None):
        """EDF/EDF+ sleep study, WFDB record (.hea), cached .npz, or a dataset record name."""
        p = Path(path)
        if p.suffix.lower() in (".edf", ".rec", ".bdf"):
            return L.load_edf(p, annotations)
        if p.suffix.lower() in (".hea", ".dat"):
            return L.load_wfdb(p.with_suffix(""))
        return OSACardiacModel.load_record(str(path))

    @staticmethod
    def _score(bundle, df):
        X = df.reindex(columns=bundle["features"]).to_numpy(float)
        p = bundle["model"].predict_proba(X)[:, 1]
        return p, p >= bundle["threshold"]

    # ------------------------------------------------------------------ #
    def analyze_full(self, n: D.Night, ecg125: np.ndarray) -> dict:
        """Everything the report and the app need (contains arrays; not JSON)."""
        s = F.subject_summary(n)
        ann = A.annotate_night(ecg125, n.beats, self.beatnet, self.afnet)
        seg = AA.segment_table(n, ann) if len(n.ev_onset) and np.isin(n.stages, [1, 2, 3, 4]).any() else None
        ep = C.episodes(n, ann, ecg125)
        holter = C.holter_metrics(n, ann, ep)
        sleep = C.sleep_metrics(n, s)
        link = C.apnea_link(seg)
        ev = F.event_table(n, require_clean_pre=False) if len(n.ev_onset) else pd.DataFrame()
        if len(ev):
            ev = ev[(ev.eeg_valid > 0.5) & (ev.ecg_valid > 0.5)].copy()
            if len(ev):
                ev["p_large_hr_surge"], ev["pred_large_hr_surge"] = self._score(self.cardiac, ev)
        f = H.night_rhythm_features(ann["beat_t"], ann["beat_cls"])
        score = (float(self.heart["model"].predict_proba(
            pd.DataFrame([f])[self.heart["features"]].to_numpy(float))[0, 1]) if f else None)
        fl = C.flags(holter, sleep, link, score, ep)
        return {"night": n, "ecg125": ecg125, "ann": ann, "episodes": ep, "segments": seg,
                "events": ev, "holter": holter, "sleep": sleep, "apnea_link": link,
                "rhythm_score": score, "flags": fl}

    def analyze(self, n: D.Night, ecg125: np.ndarray) -> dict:
        """JSON-friendly report for one recording."""
        return self.report(self.analyze_full(n, ecg125))

    def report(self, d: dict) -> dict:
        """JSON-friendly report from analyze_full() output."""
        n, ev = d["night"], d["events"]
        r = {"record": n.record, "sleep": _clean(d["sleep"]), "holter": _clean(d["holter"]),
             "apnea_link": _clean(d["apnea_link"]),
             "heart_disease_rhythm_score": None if d["rhythm_score"] is None else round(d["rhythm_score"], 2),
             "flags": d["flags"],
             "episodes": d["episodes"].assign(stage=d["episodes"].stage.astype(str)).round(2).to_dict(orient="records")}
        if len(ev):
            r["apnea_events"] = {"scored": int(len(ev)), "predicted_large_hr_surge": int(ev.pred_large_hr_surge.sum()),
                                 "median_hr_surge_bpm": round(float(ev.dhr.median()), 1)}
        r["text"] = self.explain(r)
        return r

    @staticmethod
    def explain(r: dict) -> str:
        sl, h = r["sleep"], r["holter"]
        lines = [f"Record {r['record']}: {h['recording_h']:.1f} h recorded"
                 + (f", {sl['obstructive_ahi']:.1f} obstructive apneas/hypopneas per hour of sleep "
                    f"({sl['severity']} OSA)" if sl.get("obstructive_ahi") is not None else
                    " (no scored sleep apnea events, so apnea analysis was skipped)")
                 + (f", {sl['t90_pct']:.1f}% of the night with oxygen below 90%." if sl.get("t90_pct") is not None else ".")]
        lines.append(f"Heart rhythm: mean HR {h['hr_mean']:.0f} bpm; ventricular ectopic burden "
                     f"{h['ventricular_burden_pct']:.2f}% ({h['ventricular_per_h']:.1f}/h), supraventricular "
                     f"{h['supraventricular_burden_pct']:.2f}%; {h['nsvt_runs']} NSVT run(s), {h['couplets']} couplet(s); "
                     f"AF-like rhythm {h['af_burden_pct']:.1f}%; {h['pauses_3s']} pause(s) ≥3 s.")
        lk = (r.get("apnea_link") or {}).get("any", {})
        if lk.get("rate_ratio") is not None:
            lines.append(f"Ectopic beats were {lk['rate_ratio']:.2f}x as frequent in the 90 s after apneas as in "
                         f"apnea-free sleep (95% CI {lk['ci95'][0]:.2f}-{lk['ci95'][1]:.2f}).")
        e = r.get("apnea_events")
        if e:
            lines.append(f"{e['predicted_large_hr_surge']} of {e['scored']} apneas were predicted to cause a "
                         f"large heart-rate surge (median surge {e['median_hr_surge_bpm']} bpm).")
        if r.get("heart_disease_rhythm_score") is not None:
            lines.append(f"Heart-disease rhythm score {r['heart_disease_rhythm_score']} (0-1; similarity of the "
                         "night-time rhythm to heart-failure / sudden-death recordings, not a probability).")
        for f in r.get("flags", []):
            lines.append(f"[{f['level'].upper()}] {f['title']}: {f['evidence']}")
        lines.append("Research output only - not a medical diagnosis. Confirm flagged events on the ECG.")
        return "\n".join(lines)


def _clean(obj):
    """Round floats and turn numpy scalars into plain Python for JSON."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 3)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj
