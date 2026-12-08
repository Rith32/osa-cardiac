"""
Which parameters matter? Writes results/importance/.

1. Permutation importance (held-out, subject-grouped 5-fold CV, logistic regression) for
     apnea_forecast    an apnea / hypopnea starting in the next 30 s
     cardiac_response  a large heart-rate surge after an apnea (top tertile of dHR)
   For each fold the model is fitted on training subjects; on the test subjects one parameter
   (or one group of parameters) is shuffled and the drop in AUROC is recorded (5 repeats).
   A bigger drop = the model relies on it more. Correlated parameters share credit, so the
   group results are the more robust ones.

2. Determinants of the heart-rate surge (dHR) - linear mixed model with a random intercept per
   person, predictors standardised (per 1 SD) so their sizes can be compared:
   SpO2 desaturation, event duration, cortical (EEG) activation, baseline heart rate,
   pre-event HRV (RMSSD), event type and sleep stage.

  python scripts/feature_importance.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import features as F, modeling as M  # noqa: E402
from osa_cardiac.datasets import load_cached  # noqa: E402

OUT = ROOT / "results" / "importance"
TABLES = ROOT / "data" / "tables"
NAMES = {
    "cov_events_prev10min": "Apneas in previous 10 min", "cov_since_last_event": "Time since last apnea",
    "cov_hours": "Time of night", "cov_stage_N1": "Stage N1", "cov_stage_N2": "Stage N2",
    "cov_stage_N3": "Stage N3", "cov_stage_REM": "REM sleep",
    "ecg_hr_mean": "Heart rate (mean)", "ecg_hr_std": "Heart rate variability (SD)",
    "ecg_hr_range": "Heart rate range", "ecg_hr_slope": "Heart rate trend",
    "ecg_d_hr": "Heart rate change", "ecg_sdnn": "HRV: SDNN", "ecg_rmssd": "HRV: RMSSD",
    "ecg_pnn50": "HRV: pNN50", "ecg_slow_fast": "HR slow/fast fluctuation",
    "eeg_rel_delta": "EEG delta", "eeg_rel_theta": "EEG theta", "eeg_rel_alpha": "EEG alpha",
    "eeg_rel_sigma": "EEG sigma", "eeg_rel_beta": "EEG beta", "eeg_alpha_delta": "EEG alpha/delta",
    "eeg_beta_alpha": "EEG beta/alpha", "eeg_fast_slow": "EEG fast/slow", "eeg_d_delta": "EEG delta change",
    "eeg_d_alpha": "EEG alpha change", "eeg_d_beta": "EEG beta change",
    "eeg_d_log_total": "EEG power change", "eeg_ab_std": "EEG alpha+beta variability",
}
GROUPS = {"Context (sleep stage, apnea history, time)": "cov_", "ECG / heart rate variability": "ecg_",
          "EEG": "eeg_"}


def tables(nights, rng):
    TABLES.mkdir(parents=True, exist_ok=True)
    ev_p, w_p = TABLES / "events_clean.pkl", TABLES / "windows_h30.pkl"
    if ev_p.exists() and w_p.exists():
        return pd.read_pickle(ev_p), pd.read_pickle(w_p)
    ev = pd.concat([F.event_table(n) for n in nights], ignore_index=True)
    ev = ev[(ev.eeg_valid > 0.5) & (ev.ecg_valid > 0.5)].reset_index(drop=True)
    wins = []
    for n in nights:
        w = F.window_table(n, horizon=30.0)
        if len(w):
            pos, neg = w[w.y == 1], w[w.y == 0]
            if len(neg) > 600:
                neg = neg.iloc[rng.choice(len(neg), 600, replace=False)]
            wins.append(pd.concat([pos, neg]))
    w = pd.concat(wins, ignore_index=True)
    w = w[(w.eeg_valid > 0.5) & (w.ecg_valid > 0.5)].reset_index(drop=True)
    ev.to_pickle(ev_p)
    w.to_pickle(w_p)
    return ev, w


def permutation_importance(df, feats, y, repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    X, g = df[feats].to_numpy(float), df.subject.to_numpy()
    units = {f: [f] for f in feats}
    units.update({k: [f for f in feats if f.startswith(p)] for k, p in GROUPS.items()})
    drops = {u: [] for u in units}
    base_all = []
    for tr, te in GroupKFold(5).split(X, groups=g):
        m = clone(M.make_model("logreg", "binary")).fit(X[tr], y[tr])
        Xte = X[te].copy()
        base = roc_auc_score(y[te], m.predict_proba(Xte)[:, 1])
        base_all.append(base)
        for u, cols in units.items():
            idx = [feats.index(c) for c in cols]
            for _ in range(repeats):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[:, idx] = Xp[perm][:, idx]               # shuffle the group's rows together
                drops[u].append(base - roc_auc_score(y[te], m.predict_proba(Xp)[:, 1]))
    rows = [{"parameter": NAMES.get(u, u), "key": u, "is_group": u in GROUPS,
             "auroc_drop": float(np.mean(v)), "sd": float(np.std(v))} for u, v in drops.items()]
    return pd.DataFrame(rows).sort_values("auroc_drop", ascending=False), float(np.mean(base_all))


def dhr_determinants(ev):
    import statsmodels.formula.api as smf
    d = ev.dropna(subset=["dhr", "desat", "duration", "cortical", "hr_baseline", "ecg_rmssd"]).copy()
    d["stage"] = np.select([d.cov_stage_REM == 1, d.cov_stage_N3 == 1, d.cov_stage_N1 == 1],
                           ["REM", "N3", "N1"], "N2")
    cont = {"desat": "SpO2 desaturation", "duration": "Event duration", "cortical": "EEG cortical activation",
            "hr_baseline": "Baseline heart rate", "ecg_rmssd": "Pre-event HRV (RMSSD)"}
    sds = {}
    for c in cont:
        sds[c] = float(d[c].std())
        d[c + "_z"] = (d[c] - d[c].mean()) / d[c].std()
    terms = " + ".join(f"{c}_z" for c in cont) + \
        " + C(type, Treatment('hypopnea')) + C(stage, Treatment('N2'))"
    m = smf.mixedlm(f"dhr ~ {terms}", d, groups=d["subject"]).fit(reml=True)
    ci = m.conf_int()
    rows = []
    for k in m.params.index:
        if k in ("Intercept", "Group Var"):
            continue
        base = k.replace("_z", "")
        label = cont.get(base, k.replace("C(type, Treatment('hypopnea'))[T.", "Type: ")
                         .replace("C(stage, Treatment('N2'))[T.", "Stage: ").replace("]", ""))
        rows.append({"parameter": label, "bpm_effect": float(m.params[k]),
                     "ci_low": float(ci.loc[k, 0]), "ci_high": float(ci.loc[k, 1]),
                     "p": float(m.pvalues[k]),
                     "per": f"per 1 SD ({sds[base]:.1f} {'%' if base == 'desat' else 's' if base == 'duration' else 'bpm' if base == 'hr_baseline' else 'ms' if base == 'ecg_rmssd' else 'log units'})"
                     if base in cont else "vs reference (hypopnea / N2)"})
    out = pd.DataFrame(rows)
    out.attrs["n_events"], out.attrs["n_subjects"] = len(d), int(d.subject.nunique())
    return out


def plot(imp, title, path):
    import matplotlib.pyplot as plt
    top = imp[~imp.is_group].head(12).iloc[::-1]
    grp = imp[imp.is_group].iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.4]})
    for ax, d, ttl in ((axes[0], grp, "By signal group"), (axes[1], top, "Top individual parameters")):
        ax.barh(d.parameter, d.auroc_drop.clip(lower=0), xerr=d.sd, color="#2a78d6", ecolor="#52514e", capsize=2)
        ax.set_title(ttl, loc="left", fontsize=11)
        ax.set_xlabel("Drop in AUROC when shuffled (held-out)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    nights = load_cached(ROOT / "data" / "cache", "challenge2018")
    print(f"{len(nights)} nights; building tables (cached after the first run) ...", flush=True)
    ev, w = tables(nights, rng)
    res = {}

    feats = M.columns_for(w, "cov+eeg+ecg")
    imp, base = permutation_importance(w, feats, w.y.to_numpy().astype(int))
    imp.to_csv(OUT / "apnea_forecast_importance.csv", index=False)
    plot(imp, f"What predicts an apnea in the next 30 s (AUROC {base:.2f})", OUT / "fig_importance_forecast.png")
    res["apnea_forecast"] = {"auroc": base, "groups": imp[imp.is_group][["parameter", "auroc_drop"]].to_dict("records"),
                             "top": imp[~imp.is_group].head(8)[["parameter", "auroc_drop"]].to_dict("records")}
    print("apnea forecast", round(base, 3)); print(imp.head(14).round(4).to_string(index=False), flush=True)

    feats = M.columns_for(ev, "cov+eeg+ecg")
    y = (ev.dhr >= np.nanpercentile(ev.dhr, 66.7)).astype(int).to_numpy()   # cut-off only defines the label
    imp, base = permutation_importance(ev, feats, y)
    imp.to_csv(OUT / "cardiac_response_importance.csv", index=False)
    plot(imp, f"What predicts a large heart-rate surge after an apnea (AUROC {base:.2f})",
         OUT / "fig_importance_cardiac.png")
    res["cardiac_response"] = {"auroc": base, "groups": imp[imp.is_group][["parameter", "auroc_drop"]].to_dict("records"),
                               "top": imp[~imp.is_group].head(8)[["parameter", "auroc_drop"]].to_dict("records")}
    print("cardiac response", round(base, 3)); print(imp.head(14).round(4).to_string(index=False), flush=True)

    det = dhr_determinants(ev)
    det.to_csv(OUT / "dhr_determinants.csv", index=False)
    res["dhr_determinants"] = {"n_events": det.attrs["n_events"], "n_subjects": det.attrs["n_subjects"],
                               "effects": det.to_dict("records")}
    print(f"dHR determinants ({det.attrs['n_events']} events, {det.attrs['n_subjects']} people):")
    print(det.round(4).to_string(index=False))
    (OUT / "importance.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
