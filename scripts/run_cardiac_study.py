"""
Sleep apnea -> nocturnal arrhythmia -> heart-disease signature, on sleep-study nights.

Needs: prepare_data.py (nights with ECG), train_arrhythmia.py, annotate_arrhythmias.py,
       train_heart_risk.py.

  python scripts/run_cardiac_study.py --dataset challenge2018

Writes results/cardiac_<dataset>/: segments.csv, subjects.csv, triggers.json, eventnet.json,
heart_risk_by_osa.json, fig_*.png, summary.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from osa_cardiac import apnea_arrhythmia as AA, arrhythmia as A, datasets as D, features as F  # noqa: E402
from osa_cardiac import heart_risk as H, modeling as M  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(dataset, cache):
    nights, anns = [], []
    for p in D.night_files(cache, dataset):
        q = cache / f"{dataset}_arrhythmia" / p.name
        if q.exists():
            nights.append(D.Night.load(p))
            z = np.load(q)
            anns.append({k: z[k] for k in z.files})
    return nights, anns


# --------------------------------------------------------------------------- #
def train_eventnet(X, S, y, epochs=15, seed=0):
    torch.manual_seed(seed)
    dev = A.device()
    m = AA.build_eventnet(X.shape[1], S.shape[1]).to(dev)
    pw = torch.tensor(np.sqrt((len(y) - y.sum()) / max(y.sum(), 1)), dtype=torch.float32, device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt, St, yt = torch.from_numpy(X), torch.from_numpy(S), torch.from_numpy(y.astype(np.float32))
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            loss = loss_fn(m(Xt[b].to(dev), St[b].to(dev)), yt[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


def eventnet_predict(m, X, S):
    dev = next(m.parameters()).device
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(torch.from_numpy(X).to(dev), torch.from_numpy(S).to(dev))).cpu().numpy()


def summary_feats(X, S):
    """Hand-made summary of the same sequence for the logistic-regression baseline."""
    last, first = X[:, :, -60:].mean(2), X[:, :, :60].mean(2)
    return np.hstack([S, last, last - first, X.std(2)])


def eventnet_study(X, S, y, groups, n_boot):
    CH_ALL, CH_NO_EEG = list(range(7)), [0, 6]
    variants = {
        "prior ectopy only (logistic)": ("lr", lambda X, S: S[:, :1]),
        "context + summary features (logistic)": ("lr", summary_feats),
        "EventNet: HR + SpO2 (no EEG)": ("nn", CH_NO_EEG),
        "EventNet: HR + EEG + SpO2": ("nn", CH_ALL),
    }
    preds, res = {}, {}
    for name, (kind, spec) in variants.items():
        p = np.zeros(len(y))
        for k, (tr, te) in enumerate(GroupKFold(5).split(X, groups=groups)):
            if kind == "lr":
                Z = spec(X, S)
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000,
                                                                       class_weight="balanced"))
                p[te] = m.fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            else:
                Xc = X[:, spec]
                p[te] = eventnet_predict(train_eventnet(Xc[tr], S[tr], y[tr], seed=k), Xc[te], S[te])
        df = pd.DataFrame({"subject": groups, "y": y, "p": p})
        preds[name] = df
        sc = M.binary_scores(y, p)
        sc["ci95"] = M.subject_bootstrap_ci(df, "binary", n_boot)
        res[name] = sc
        print(f"  {name}: AUROC {sc['auroc']:.3f} [{sc['ci95'][0]:.3f}, {sc['ci95'][1]:.3f}], "
              f"AUPRC {sc['auprc']:.3f} (prevalence {sc['prevalence']:.3f})", flush=True)
    res["EEG adds to EventNet"] = M.paired_bootstrap(preds["EventNet: HR + EEG + SpO2"],
                                                     preds["EventNet: HR + SpO2 (no EEG)"], "binary", n_boot)
    res["EventNet vs prior ectopy only"] = M.paired_bootstrap(preds["EventNet: HR + EEG + SpO2"],
                                                              preds["prior ectopy only (logistic)"],
                                                              "binary", n_boot)
    return res


# --------------------------------------------------------------------------- #
def fig_rates(trig: dict, out: Path):
    import matplotlib.pyplot as plt
    labels, vals, lo, hi = [], [], [], []
    for outcome, name in (("n_ect", "any ectopic"), ("n_v", "ventricular"), ("n_s", "supraventricular")):
        r = trig.get(outcome, {}).get("main", {}).get("exposed")
        if r:
            labels.append(name); vals.append(r["rate_ratio"])
            lo.append(r["rate_ratio"] - r["ci95"][0]); hi.append(r["ci95"][1] - r["rate_ratio"])
    em = trig.get("n_ect", {}).get("effect_modifiers", {})
    for k, name in (("after_arousal", "extra: EEG arousal"), ("after_desat4", "extra: desat ≥4%")):
        if k in em:
            labels.append(name); vals.append(em[k]["rate_ratio"])
            lo.append(em[k]["rate_ratio"] - em[k]["ci95"][0]); hi.append(em[k]["ci95"][1] - em[k]["rate_ratio"])
    if not vals:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    y = np.arange(len(vals))[::-1]
    ax.errorbar(vals, y, xerr=[lo, hi], fmt="o", color=SERIES[0], ecolor=INK2, ms=8, capsize=3)
    ax.axvline(1, color=INK2, lw=1, ls="--")
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.xaxis.set_major_locator(FixedLocator([0.5, 0.75, 1, 1.25, 1.5, 2, 3]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Rate ratio vs. apnea-free sleep (95% CI, log scale)", color=INK, fontsize=10)
    ax.set_title("Ectopic beats in the 90 s after an apnea", color=INK, fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def _evidence(p: float) -> str:
    return ("strong evidence" if p < 0.001 else "moderate evidence" if p < 0.01 else
            "weak evidence" if p < 0.05 else "no reliable evidence")


def conclusions(trig, ev, corr, by_osa, n_nights) -> list[str]:
    """Plain-language statements; wording is tied to p-values / CIs so it never overclaims."""
    out = []
    for o, name in (("n_v", "ventricular ectopic beats"), ("n_s", "supraventricular ectopic beats")):
        r = trig.get(o, {}).get("main", {}).get("exposed")
        if r:
            out.append(f"- **Apneas and {name}:** in the 90 s after an apnea the rate is "
                       f"{r['rate_ratio']:.2f}x that of apnea-free sleep in the same person "
                       f"(95% CI {r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}, p={r['p']:.2g}): {_evidence(r['p'])}"
                       + (" (supraventricular detection is less reliable; treat as exploratory)."
                          if o == "n_s" else "."))
    em = trig.get("n_ect", {}).get("effect_modifiers", {})
    for k, name in (("after_arousal", "an EEG arousal at the end of the apnea"),
                    ("after_desat4", "an oxygen drop of 4 % or more")):
        if k in em:
            r = em[k]
            out.append(f"- **Does {name} add risk?** extra rate ratio {r['rate_ratio']:.2f} "
                       f"(95% CI {r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}, p={r['p']:.2g}): {_evidence(r['p'])}.")
    nn, base = ev.get("EventNet: HR + EEG + SpO2"), ev.get("prior ectopy only (logistic)")
    if nn and base:
        d = ev["EventNet vs prior ectopy only"]
        e = ev["EEG adds to EventNet"]
        out.append(f"- **Predicting post-apnea ectopy:** EventNet AUROC {nn['auroc']:.2f} vs "
                   f"{base['auroc']:.2f} using only the person's recent ectopy "
                   f"(difference {d['delta']:+.3f}, 95% CI {d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}). "
                   + ("The physiological signals add predictive value." if d['ci95'][0] > 0 else
                      "Who has ectopy at all explains most of the prediction; the signals add little.")
                   + f" EEG contribution: {e['delta']:+.3f} (95% CI {e['ci95'][0]:+.3f} to {e['ci95'][1]:+.3f}).")
    for key, name in (("heart_risk ~ t90", "time with SpO2 < 90 %"), ("heart_risk ~ oahi", "obstructive AHI")):
        r = corr.get(key)
        if r:
            out.append(f"- **Heart-disease rhythm signature vs {name}:** Spearman rho {r['rho']:.2f} "
                       f"(p={r['p']:.2g}, n={r['n']}): {_evidence(r['p'])}.")
    out.append("- **Not established here:** causation, long-term cardiac events, or anything about "
               "individual patients. The sleep cohort has no age/sex or outcome data (age could "
               "drive both hypoxia and HRV), and the heart-risk model was trained on Holter "
               "recordings, not sleep studies. SHHS outcome data is needed to test real events.")
    return out


def fig_risk_by_osa(subj, out: Path):
    import matplotlib.pyplot as plt
    d = subj.dropna(subset=["heart_risk", "osa"])
    groups = [g.heart_risk.to_numpy() for _, g in d.groupby("osa", observed=True)]
    labels = [str(k) for k, _ in d.groupby("osa", observed=True)]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bp = ax.boxplot(groups, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 1.5})
    for b in bp["boxes"]:
        b.set(facecolor=SERIES[0], alpha=0.35, edgecolor=INK2)
    rng = np.random.default_rng(0)
    for i, g in enumerate(groups):
        ax.scatter(i + 1 + rng.uniform(-0.15, 0.15, len(g)), g, s=8, color=SERIES[0], alpha=0.6, lw=0)
    ax.set_xticks(range(1, len(labels) + 1), [f"{l}\n(n={len(g)})" for l, g in zip(labels, groups)], fontsize=9)
    ax.set_ylabel("Heart-disease rhythm score", color=INK, fontsize=10)
    ax.set_title("Night-time heart-rhythm signature by OSA severity", color=INK, fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="challenge2018")
    ap.add_argument("--cache_dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--n_boot", type=int, default=500)
    a = ap.parse_args()
    cache = Path(a.cache_dir)
    out = ROOT / "results" / f"cardiac_{a.dataset}"
    out.mkdir(parents=True, exist_ok=True)
    nights, anns = load(a.dataset, cache)
    print(f"{len(nights)} nights with arrhythmia annotations")

    # ---- per-night arrhythmia burden + heart-risk score -----------------------
    hr_model = joblib.load(ROOT / "models" / "heart_risk.joblib")
    subj, segs = [], []
    for n, ann in zip(nights, anns):
        s = F.subject_summary(n)
        sleep = np.isin(n.stages, [1, 2, 3, 4])
        bt, c = ann["beat_t"], ann["beat_cls"]
        in_sleep = sleep[np.clip((bt // D.EPOCH_S).astype(int), 0, len(sleep) - 1)]
        h = max(s["tst_h"], 1e-6)
        afp = ann["af_p"].astype(float)
        s.update({"v_per_h": (c[in_sleep] == 2).sum() / h, "s_per_h": (c[in_sleep] == 1).sum() / h,
                  "af_fraction": float((afp >= 0.5).mean()) if len(afp) else np.nan,
                  "pauses_per_h": len(ann["pause_t"]) / h, "brady_runs": len(ann["brady_t"])})
        f = H.night_rhythm_features(bt, c)
        if f:
            s["heart_risk"] = float(hr_model["model"].predict_proba(
                pd.DataFrame([f])[hr_model["features"]].to_numpy(float))[0, 1])
            s.update({f"rhythm_{k}": v for k, v in f.items()})
        subj.append(s)
        segs.append(AA.segment_table(n, ann))
    subj, seg = pd.DataFrame(subj), pd.concat(segs, ignore_index=True)
    subj.to_csv(out / "subjects.csv", index=False)
    seg.to_csv(out / "segments.csv", index=False)
    subj["osa"] = pd.cut(subj.oahi, [-1, 5, 15, 30, 1e9], labels=["none (<5)", "mild (5-15)",
                                                                 "moderate (15-30)", "severe (≥30)"])
    by_osa = subj.groupby("osa", observed=True)[["v_per_h", "s_per_h", "af_fraction", "pauses_per_h",
                                                 "heart_risk"]].median()
    by_osa.insert(0, "n", subj.groupby("osa", observed=True).size())
    print("\nArrhythmia burden and heart-risk score by OSA severity (medians):")
    print(by_osa.round(3).to_string())
    corr = {}
    for x in ("oahi", "t90"):
        for yv in ("v_per_h", "s_per_h", "af_fraction", "heart_risk"):
            d = subj[[x, yv]].dropna()
            r = spearmanr(d[x], d[yv])
            corr[f"{yv} ~ {x}"] = {"rho": float(r.statistic), "p": float(r.pvalue), "n": len(d)}
    (out / "heart_risk_by_osa.json").write_text(json.dumps(
        {"by_osa_median": by_osa.reset_index().astype({"osa": str}).to_dict(orient="records"),
         "spearman": corr}, indent=2, default=float))

    # ---- triggering ------------------------------------------------------------
    print("\nDo apneas trigger ectopic beats? (within-person Poisson GEE)")
    trig = {}
    for outcome in ("n_ect", "n_v", "n_s"):
        trig[outcome] = AA.trigger_models(seg, outcome)
        mm = trig[outcome].get("main", {}).get("exposed")
        if mm:
            print(f"  {outcome}: rate ratio after apnea {mm['rate_ratio']:.2f} "
                  f"[{mm['ci95'][0]:.2f}, {mm['ci95'][1]:.2f}] p={mm['p']:.2g} "
                  f"({trig[outcome]['n_subjects']} people with ectopy)", flush=True)
    em = trig["n_ect"].get("effect_modifiers", {})
    for k in ("after_arousal", "after_desat4"):
        if k in em:
            print(f"  extra rate ratio {k}: {em[k]['rate_ratio']:.2f} "
                  f"[{em[k]['ci95'][0]:.2f}, {em[k]['ci95'][1]:.2f}] p={em[k]['p']:.2g}")
    (out / "triggers.json").write_text(json.dumps(trig, indent=2, default=float))
    fig_rates(trig, out / "fig_triggers.png")

    # ---- EventNet ---------------------------------------------------------------
    print("\nPredicting an ectopic beat in the 90 s after an apnea, from the 90 s before it ends:")
    Xs, Ss, ys, gs = [], [], [], []
    for n, ann in zip(nights, anns):
        X, S, y, _ = AA.event_sequences(n, ann, seg)
        if len(y):
            Xs.append(X); Ss.append(S); ys.append(y); gs.append(np.full(len(y), n.subject))
    X, S, y, g = map(np.concatenate, (Xs, Ss, ys, gs))
    print(f"  {len(y)} events, {int(y.sum())} followed by ectopy, {len(np.unique(g))} people")
    ev = eventnet_study(X, S, y, g, a.n_boot)
    (out / "eventnet.json").write_text(json.dumps(ev, indent=2, default=float))

    # ---- summary ---------------------------------------------------------------
    fig_risk_by_osa(subj, out / "fig_heart_risk_by_osa.png")
    concl = conclusions(trig, ev, corr, by_osa, len(nights))
    print("\nConclusions:\n" + "\n".join(concl))
    md = [f"# Sleep apnea → nocturnal arrhythmia → heart-disease signature ({a.dataset})", "",
          f"{len(nights)} nights.", "", "## Conclusions (generated from the statistics below)", "",
          *concl, "", "## Arrhythmia burden and heart-risk score by OSA severity", "",
          by_osa.round(3).to_markdown() if hasattr(by_osa, "to_markdown") else by_osa.round(3).to_string(),
          "", "```json", json.dumps(corr, indent=2), "```", "", "## Triggering (rate ratios)", "",
          "```json", json.dumps(trig, indent=2, default=float), "```", "", "## EventNet", "",
          "```json", json.dumps(ev, indent=2, default=float), "```"]
    (out / "summary.md").write_text("\n".join(md))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
