"""
Run the full study on one or more cached datasets and write results/<name>/:

  events.csv, windows.csv, subjects.csv         analysis tables
  aim1_cardiac_response.json                    high-dHR classification + dHR regression ablations
  aim2_forecast_h<H>.json                       apnea forecasting ablations per horizon
  aim3_patterns.json, aim3_cluster_profile.csv  response phenotypes, EEG-HR lag
  determinants_mixedlm.txt                      dHR mixed model
  fig_*.png, summary.md                         figures + auto-written results summary

Examples
--------
  python scripts/run_study.py --datasets challenge2018 --name c2018
  python scripts/run_study.py --datasets slpdb --name slpdb_pilot --skip_aim2
  python scripts/run_study.py --datasets challenge2018 --pre_win 30 --name c2018_pre30   # sensitivity
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import features as F, modeling as M, patterns as P  # noqa: E402
from osa_cardiac.datasets import load_cached  # noqa: E402

# figure colours: reference categorical palette (validated, light mode), fixed order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def jdump(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: float(o) if np.isscalar(o) else str(o)))


def build_tables(nights, a):
    ev, win, subj = [], [], []
    for n in nights:
        ev.append(F.event_table(n, pre_win=a.pre_win, require_clean_pre=not a.allow_overlap))
        if not a.skip_aim2:
            for h in a.horizons:
                win.append(F.window_table(n, win=a.pre_win, horizon=h, step=a.step).assign(horizon=h))
        subj.append(F.subject_summary(n))
    ev = pd.concat(ev, ignore_index=True)
    win = pd.concat(win, ignore_index=True) if win else pd.DataFrame()
    return ev, win, pd.DataFrame(subj)


def quality_filter(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df.eeg_valid > 0.5) & (df.ecg_valid > 0.5)].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_event_locked(hr, eeg, out: Path):
    import matplotlib.pyplot as plt
    t = np.arange(-P.PRE, P.POST + 1)
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True)
    for ax, X, lab in ((axes[0], hr, "Δ heart rate (bpm)"), (axes[1], eeg, "Δ log10 α+β EEG power")):
        m = X.mean(0)
        se = X.std(0) / np.sqrt(len(X))
        ax.fill_between(t, m - 1.96 * se, m + 1.96 * se, color=SERIES[0], alpha=0.18, lw=0)
        ax.plot(t, m, color=SERIES[0], lw=2)
        ax.axvline(0, color=INK2, lw=1, ls="--")
        ax.set_ylabel(lab, color=INK, fontsize=10)
        _style(ax)
    axes[0].set_title(f"Event-locked response (n = {len(hr)} events, mean ± 95% CI)",
                      color=INK, fontsize=11, loc="left")
    axes[1].set_xlabel("Time relative to event termination (s)", color=INK, fontsize=10)
    axes[0].text(1, axes[0].get_ylim()[1] * 0.9, "event ends", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_clusters(centers, counts, out: Path):
    import matplotlib.pyplot as plt
    t = np.arange(-P.PRE, P.POST + 1)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, c in enumerate(centers):
        ax.plot(t, c, color=SERIES[k % len(SERIES)], lw=2, label=f"Phenotype {k} (n={counts[k]})")
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_xlabel("Time relative to event termination (s)", color=INK, fontsize=10)
    ax.set_ylabel("Δ heart rate (bpm)", color=INK, fontsize=10)
    ax.set_title("Heart-rate response phenotypes (k-means centroids)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_ablation(res: dict, metric: str, title: str, out: Path):
    import matplotlib.pyplot as plt
    sets = list(M.FEATURE_SETS)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    w = 0.38
    for j, kind in enumerate(res):
        v = [res[kind]["sets"][s][metric] for s in sets]
        lo = [v[i] - res[kind]["sets"][s]["ci95"][0] for i, s in enumerate(sets)]
        hi = [res[kind]["sets"][s]["ci95"][1] - v[i] for i, s in enumerate(sets)]
        x = np.arange(len(sets)) + (j - 0.5) * w
        ax.bar(x, v, width=w - 0.03, color=SERIES[j], label=kind)
        ax.errorbar(x, v, yerr=[lo, hi], fmt="none", ecolor=INK2, lw=1, capsize=2)
    if metric == "auroc":
        ax.axhline(0.5, color=INK2, lw=1, ls=":")
        ax.set_ylim(0.4, max(0.85, ax.get_ylim()[1]))
    ax.set_xticks(np.arange(len(sets)), sets, fontsize=9)
    ax.set_ylabel(metric.upper() + " (subject-bootstrap 95% CI)", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def fmt_ablation(res: dict, metric: str) -> str:
    lines = [f"| model | feature set | {metric} | 95% CI |", "|---|---|---|---|"]
    for kind, r in res.items():
        for s, v in r["sets"].items():
            lines.append(f"| {kind} | {s} | {v[metric]:.3f} | {v['ci95'][0]:.3f} – {v['ci95'][1]:.3f} |")
    lines += ["", f"| model | comparison | Δ{metric} | 95% CI | p (bootstrap) |", "|---|---|---|---|---|"]
    for kind, r in res.items():
        for c, v in r["comparisons"].items():
            lines.append(f"| {kind} | {c} | {v['delta']:+.3f} | {v['ci95'][0]:+.3f} – {v['ci95'][1]:+.3f} | {v['p_boot']:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["challenge2018"])
    ap.add_argument("--cache_dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--pre_win", type=float, default=60.0, help="pre-event window (s)")
    ap.add_argument("--allow_overlap", action="store_true",
                    help="keep events whose pre-window overlaps another event (sensitivity)")
    ap.add_argument("--horizons", type=float, nargs="+", default=[30.0, 60.0])
    ap.add_argument("--step", type=float, default=10.0)
    ap.add_argument("--models", nargs="+", default=["logreg", "hgb"])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max_windows_per_subject", type=int, default=600,
                    help="subsample negatives per subject to keep Aim 2 tractable")
    ap.add_argument("--skip_aim2", action="store_true")
    a = ap.parse_args()

    name = a.name or "+".join(a.datasets)
    out = ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    nights = [n for d in a.datasets for n in load_cached(Path(a.cache_dir), d)]
    if not nights:
        sys.exit(f"No cached nights for {a.datasets}; run scripts/prepare_data.py first.")
    if any(n.event_resolution_s > 0 for n in nights):
        print("NOTE: some nights only have epoch-level (30 s) event timing; "
              "treat event-locked results as a pilot.")
    print(f"{len(nights)} nights from {len(set(n.subject for n in nights))} subjects")

    ev_all, win_all, subj = build_tables(nights, a)
    ev = quality_filter(ev_all)
    ev.to_csv(out / "events.csv", index=False)
    subj.to_csv(out / "subjects.csv", index=False)
    print(f"events: {len(ev)} usable ({len(ev_all)} eligible) from {ev.subject.nunique()} subjects "
          f"[{time.time() - t0:.0f}s]")
    summary = {"n_nights": len(nights), "n_subjects": int(subj.subject.nunique()),
               "n_events_usable": len(ev), "n_events_eligible": len(ev_all),
               "subjects_with_events": int(ev.subject.nunique()),
               "dhr": ev.dhr.describe().to_dict(), "config": vars(a)}

    # ------------------------------------------------------------- Aim 1 -----
    print("\nAim 1a: predict HIGH cardiac response (top tertile of dHR, cut on training fold)")
    tert = lambda tr: float(np.nanpercentile(tr["dhr"], 66.7))
    r1, p1 = M.run_ablation(ev, "binary", a.models, target="dhr", label_fn=tert,
                            n_boot=a.n_boot, n_splits=a.folds)
    print("\nAim 1b: regress dHR")
    r1b, p1b = M.run_ablation(ev, "regression", a.models, target="dhr", n_boot=a.n_boot,
                              n_splits=a.folds)
    jdump({"high_response": r1, "dhr_regression": r1b}, out / "aim1_cardiac_response.json")
    pd.concat([p1.assign(task="high_response"), p1b.assign(task="dhr_regression")]).to_csv(
        out / "aim1_predictions.csv")
    fig_ablation(r1, "auroc", "Aim 1 · predicting a high heart-rate response from pre-event signals",
                 out / "fig_aim1_ablation.png")

    # ------------------------------------------------------------- Aim 2 -----
    r2 = {}
    if not a.skip_aim2 and len(win_all):
        win = quality_filter(win_all)
        rng = np.random.default_rng(0)
        for h in a.horizons:
            w = win[win.horizon == h]
            # cap negatives per subject (keeps all positives) -> class balance differs from the
            # natural rate, so AUROC is the headline metric for this aim
            keep = []
            for _, g in w.groupby("subject"):
                pos, neg = g[g.y == 1], g[g.y == 0]
                if len(neg) > a.max_windows_per_subject:
                    neg = neg.iloc[rng.choice(len(neg), a.max_windows_per_subject, replace=False)]
                keep.append(pd.concat([pos, neg]))
            w = pd.concat(keep).reset_index(drop=True)
            w.to_csv(out / f"windows_h{int(h)}.csv", index=False)
            print(f"\nAim 2: forecast event onset within {h:.0f}s — {len(w)} windows, "
                  f"{int(w.y.sum())} positive, {w.subject.nunique()} subjects")
            if w.y.sum() < 20:
                print("  too few positives; skipped")
                continue
            r, pr = M.run_ablation(w, "binary", a.models, n_boot=a.n_boot, n_splits=a.folds)
            r2[h] = r
            jdump(r, out / f"aim2_forecast_h{int(h)}.json")
            fig_ablation(r, "auroc", f"Aim 2 · forecasting apnea/hypopnea onset within {h:.0f} s",
                         out / f"fig_aim2_h{int(h)}.png")

    # ------------------------------------------------------------- Aim 3 -----
    print("\nAim 3: event-locked dynamics and response phenotypes")
    nmap = {n.record: n for n in nights}
    hr_tr, eeg_tr, keep = P.event_locked(nmap, ev)
    r3 = {"n_events_locked": int(keep.sum())}
    if keep.sum() >= 30:
        fig_event_locked(hr_tr, eeg_tr, out / "fig_event_locked.png")
        labels, centers, info = P.cluster_phenotypes(hr_tr)
        prof, tests = P.cluster_profile(ev[keep].reset_index(drop=True), labels)
        prof.to_csv(out / "aim3_cluster_profile.csv")
        fig_clusters(centers, prof.n_events.to_list(), out / "fig_phenotypes.png")
        r3.update({"clustering": info, "kruskal_p": tests, "eeg_hr_lag": P.eeg_hr_lag(hr_tr, eeg_tr)})
        ev.loc[keep, "phenotype"] = labels
        ev.to_csv(out / "events.csv", index=False)

    # subject-level cardiac burden
    per = ev.groupby("subject").agg(mean_dhr=("dhr", "mean"), mean_desat=("desat", "mean"),
                                    n_events=("dhr", "size"))
    sj = subj.groupby("subject").mean(numeric_only=True).join(per, how="inner")
    from scipy.stats import spearmanr
    corr = {}
    for x in ("oahi", "t90", "sleep_hr_mean", "sleep_sdnn", "mean_desat"):
        d = sj[["mean_dhr", x]].dropna()
        if len(d) >= 8:
            r = spearmanr(d.mean_dhr, d[x])
            corr[f"mean_dhr~{x}"] = {"rho": float(r.statistic), "p": float(r.pvalue), "n": len(d)}
    r3["subject_level_spearman"] = corr
    sj.to_csv(out / "subjects_with_burden.csv")
    jdump(r3, out / "aim3_patterns.json")
    mm = P.determinants(ev)
    (out / "determinants_mixedlm.txt").write_text(mm)
    jdump(summary, out / "summary.json")

    # ------------------------------------------------------------- summary ---
    md = [f"# Results: {name}", "",
          f"- Nights: {len(nights)}; subjects: {summary['n_subjects']}",
          f"- Eligible obstructive/mixed apneas + hypopneas with a clean {a.pre_win:.0f}-s pre-window: "
          f"{len(ev_all)}; usable after signal-quality checks: {len(ev)} "
          f"({ev.subject.nunique()} subjects)",
          f"- ΔHR (bpm): median {ev.dhr.median():.1f}, IQR {ev.dhr.quantile(.25):.1f}–{ev.dhr.quantile(.75):.1f}",
          "", "## Aim 1a · High cardiac response (top-tertile ΔHR) from pre-event EEG/ECG", "",
          fmt_ablation(r1, "auroc"), "", "## Aim 1b · ΔHR regression", "", fmt_ablation(r1b, "r2")]
    for h, r in r2.items():
        md += ["", f"## Aim 2 · Forecasting onset within {h:.0f} s", "", fmt_ablation(r, "auroc")]
    md += ["", "## Aim 3 · Patterns", "", "```json", json.dumps(r3, indent=2, default=str), "```",
           "", "## ΔHR determinants (mixed model)", "", "```", mm, "```"]
    (out / "summary.md").write_text("\n".join(md))
    print(f"\nDone in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
