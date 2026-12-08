"""
OSA-Cardiac: sleep apnea and nocturnal arrhythmia review tool (research use only).

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import charts  # noqa: E402
from osa_cardiac import datasets as D, physionet as PN, validate as V  # noqa: E402
from osa_cardiac.clinical import FLAG_RULES  # noqa: E402
from osa_cardiac.pipeline import OSACardiacModel  # noqa: E402

st.set_page_config(page_title="OSA-Cardiac", layout="wide")
UPLOADS = ROOT / "data" / "uploads"
LEVEL_STYLE = {"review": ":red-background[**REVIEW**]",
               "watch": ":orange-background[**WATCH**]",
               "info": ":gray-background[**INFO**]"}


@st.cache_resource(show_spinner="Loading models ...")
def get_model() -> OSACardiacModel:
    return OSACardiacModel()


@st.cache_data(show_spinner=False, max_entries=4)
def run_analysis(source: str, annotations: str | None, _stamp: float) -> dict:
    m = get_model()
    n, ecg = m.load_any(source, annotations)
    res = m.analyze_full(n, ecg)
    res["source"] = source if Path(source).exists() else None
    return res


def fmt(v, unit="", nd=1):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}{unit}" if isinstance(v, (float, np.floating)) else f"{v}{unit}"


# --------------------------------------------------------------------------- #
# Analyze
# --------------------------------------------------------------------------- #
def save_uploads(files) -> Path:
    h = hashlib.sha1("".join(f"{f.name}{f.size}" for f in files).encode()).hexdigest()[:12]
    d = UPLOADS / h
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        p = d / Path(f.name).name
        if not p.exists():
            p.write_bytes(f.getbuffer())
    return d


def pick_source() -> tuple[str | None, str | None]:
    mode = st.radio("Recording source", ["Sample recording", "Example from our datasets", "Upload files",
                                         "File on this computer"], horizontal=True)
    if mode == "Sample recording":
        st.caption("Included with the app: MIT-BIH Arrhythmia Database record 233, a 30-minute two-lead ECG with "
                   "frequent ventricular ectopic beats (PhysioNet, ODC-By licence). It is ECG only, so the sleep "
                   "apnea parts are skipped. It was held out from model training.")
        return str(ROOT / "samples" / "233.hea"), None
    if mode == "Example from our datasets":
        recs = [p.stem for p in D.night_files(ROOT / "data" / "cache", "challenge2018")] + \
               [p.stem for p in D.night_files(ROOT / "data" / "cache", "slpdb")]
        if not recs:
            st.info("No cached datasets yet. Run `python scripts/run_all.py --quick` first, or upload a file.")
            return None, None
        suggested = {"tr03-1292 (AF + ventricular ectopy)": "tr03-1292",
                     "tr03-0029 (severe sleep apnea)": "tr03-0029",
                     "tr03-0005 (mild apnea, ventricular runs)": "tr03-0005", "slp04 (SLPDB)": "slp04"}
        labels = [k for k, v in suggested.items() if v in recs] + [r for r in recs if r not in suggested.values()]
        choice = st.selectbox("Recording", labels, help="Type to search all 994 Challenge 2018 nights + SLPDB.")
        return suggested.get(choice, choice), None
    if mode == "Upload files":
        files = st.file_uploader(
            "Sleep study: one .edf (+ optional scoring file: .xml, .csv, or EDF+ scoring .edf).  "
            "ECG record: .hea + .dat (+ .atr).",
            accept_multiple_files=True, type=["edf", "rec", "bdf", "xml", "csv", "tsv", "hea", "dat", "atr", "ecg", "ari", "qrs"])
        if not files:
            return None, None
        d = save_uploads(files)
        # the largest EDF is the recording; a second (small) EDF is an EDF+ scoring file
        edfs = sorted((p for p in d.iterdir() if p.suffix.lower() in (".edf", ".rec", ".bdf")),
                      key=lambda p: p.stat().st_size, reverse=True)
        edf = edfs[0] if edfs else None
        hea = next((p for p in d.iterdir() if p.suffix.lower() == ".hea"), None)
        ann = next((p for p in d.iterdir() if p.suffix.lower() in (".xml", ".csv", ".tsv")), None) or \
            (edfs[1] if len(edfs) > 1 else None)
        if edf:
            return str(edf), str(ann) if ann else None
        if hea:
            return str(hea), None
        st.warning("Add an .edf file, or a .hea + .dat pair.")
        return None, None
    path = st.text_input("Path to an .edf, .hea or cached .npz file", placeholder="/Users/you/Downloads/night1.edf")
    ann = st.text_input("Optional scoring file (.xml / .csv / EDF+ scoring .edf)", placeholder="")
    if path and not Path(path).exists():
        st.error("File not found.")
        return None, None
    return (path or None), (ann or None)


def show_flags(res):
    st.subheader("Findings for review")
    if not res["flags"]:
        st.success("No findings met a review threshold. Normal-looking results still need clinical judgement.")
    for f in res["flags"]:
        badge = LEVEL_STYLE[f["level"]]
        with st.container(border=True):
            st.markdown(f"{badge} **{f['title']}** — {f['evidence']}")
            st.caption(f"Rule: {f['rule']}")


def show_kpis(res):
    h, s = res["holter"], res["sleep"]
    sev = f" ({s['severity']})" if s["severity"] else ""
    rows = [[("Recorded", fmt(h["recording_h"], " h"), None),
             (f"Obstructive AHI{sev}", fmt(s["obstructive_ahi"], " /h"), "Obstructive apneas + hypopneas per hour of sleep."),
             ("Time with SpO2 <90%", fmt(s["t90_pct"], "%"), None),
             ("Mean heart rate", fmt(h["hr_mean"], " bpm", 0), None)],
            [(f"Ventricular ectopy ({h['ventricular_per_h']:.0f}/h)", fmt(h["ventricular_burden_pct"], "%", 2),
              "Share of all beats that are ventricular ectopic beats; beats per hour in brackets."),
             ("AF-like rhythm (% of night)", fmt(h["af_burden_pct"], "%"), None),
             ("Longest verified pause", fmt(h["longest_pause_s"], " s"),
              "Gaps caused by lost signal or missed beats are excluded after checking the ECG."),
             ("Heart-disease rhythm score", fmt(res["rhythm_score"], "", 2),
              "0-1 similarity of the night-time rhythm to heart-failure / sudden-cardiac-death "
              "recordings. Not a probability of disease.")]]
    for row in rows:
        cols = st.columns(4)
        for c, (label, value, helptext) in zip(cols, row):
            c.metric(label, value, help=helptext, border=True)


def holter_table(res) -> pd.DataFrame:
    h = res["holter"]
    rows = [("Heart rate mean / min (1-min) / max (1-min)",
             f"{fmt(h['hr_mean'], '', 0)} / {fmt(h['hr_min_1min'], '', 0)} / {fmt(h['hr_max_1min'], '', 0)} bpm"),
            ("SDNN / RMSSD", f"{fmt(h['sdnn_ms'], '', 0)} / {fmt(h['rmssd_ms'], '', 0)} ms"),
            ("Ventricular ectopic beats", f"{h['ventricular_beats']} ({h['ventricular_burden_pct']:.2f}%, {h['ventricular_per_h']:.1f}/h)"),
            ("Couplets / NSVT runs / longest run", f"{h['couplets']} / {h['nsvt_runs']} / {h['longest_v_run_beats']} beats"),
            ("Ventricular bigeminy episodes", h["bigeminy_episodes"]),
            ("Supraventricular ectopic beats", f"{h['supraventricular_beats']} ({h['supraventricular_burden_pct']:.2f}%)"),
            ("SVT runs (≥3 at >100 bpm)", h["svt_runs"]),
            ("AF-like rhythm: burden / episodes ≥30 s / longest",
             f"{h['af_burden_pct']:.1f}% / {h['af_episodes_30s']} / {h['af_longest_min']:.1f} min"),
            ("Pauses 2-3 s / ≥3 s / longest", f"{h['pauses_2s'] - h['pauses_3s']} / {h['pauses_3s']} / {fmt(h['longest_pause_s'], ' s')}"),
            ("Bradycardia runs (<40 bpm, ≥10 beats)", h["brady_runs"]),
            ("Beats analysed / unreadable", f"{h['beats_total']} / {h['beats_unreadable_pct']:.1f}%")]
    return pd.DataFrame(rows, columns=["Measure", "Value"]).astype(str)


def link_table(res) -> pd.DataFrame | None:
    lk = res["apnea_link"]
    if not lk:
        return None
    rows = []
    for name in ("ventricular", "supraventricular", "any"):
        r = lk.get(name, {})
        ci = r.get("ci95")
        rows.append({"Ectopic beats": name, "After apneas (per 1000 beats)": round(r.get("after_apnea_per_1000", np.nan), 2),
                     "Apnea-free sleep (per 1000 beats)": round(r.get("apnea_free_per_1000", np.nan), 2),
                     "Rate ratio (95% CI)": f"{r['rate_ratio']:.2f} ({ci[0]:.2f}-{ci[1]:.2f})" if ci else "too few beats"})
    return pd.DataFrame(rows)


def apnea_table(res) -> pd.DataFrame | None:
    ev, ann = res["events"], res["ann"]
    if ev is None or not len(ev):
        return None
    bt, c = ann["beat_t"], ann["beat_cls"]
    after = [int(((bt >= e) & (bt < e + 90) & np.isin(c, [1, 2])).sum()) for e in ev.end]
    out = pd.DataFrame({"start": [charts.hhmm(t) for t in ev.onset], "type": ev.type,
                        "duration (s)": ev.duration.round(0), "SpO2 drop (%)": ev.desat.round(1),
                        "HR surge (bpm)": ev.dhr.round(1),
                        "P(large HR surge)": ev.get("p_large_hr_surge", pd.Series(np.nan, index=ev.index)).round(2),
                        "ectopic beats in next 90 s": after, "_t": ev.onset.to_numpy()})
    return out.reset_index(drop=True)


def page_analyze():
    st.title("Analyze a recording")
    st.caption("Sleep studies (EDF + scoring) get the full apnea-and-heart analysis. ECG-only recordings "
               "(Holter, PhysioNet) get the heart-rhythm analysis. Recordings are processed by whichever computer "
               "runs this app: your own when you start it locally.")
    source, annot = pick_source()
    if not source:
        return
    if st.button("Analyze", type="primary") or st.session_state.get("last_source") == (source, annot):
        st.session_state["last_source"] = (source, annot)
        stamp = Path(source).stat().st_mtime if Path(source).exists() else 0.0
        with st.spinner("Detecting beats, classifying arrhythmias, linking to apneas ..."):
            try:
                res = run_analysis(source, annot, stamp)
            except Exception as e:
                msg = str(e)
                st.error(f"Could not analyze this recording: {msg[:400]}{' ...' if len(msg) > 400 else ''}")
                return
        render_result(res)


def render_result(res):
    n = res["night"]
    st.divider()
    st.header(f"Recording {n.record}")
    meta = n.meta
    bits = [f"ECG: {meta.get('ecg_channel', 'ECG')}"]
    if meta.get("eeg_channel") or meta.get("eeg_name"):
        bits.append(f"EEG: {meta.get('eeg_channel') or meta.get('eeg_name')}")
    if not res["sleep"]["sleep_scored"]:
        bits.append("no sleep scoring → apnea analysis skipped")
    if meta.get("ignored_labels"):
        bits.append(f"unrecognised labels ignored: {meta['ignored_labels']}")
    st.caption(" · ".join(bits))
    show_kpis(res)
    left, right = st.columns(2)
    with left:
        show_flags(res)
    with right:
        st.subheader("Holter-style summary")
        st.dataframe(holter_table(res), hide_index=True, width="stretch", height=422,
                     column_config={"Measure": st.column_config.TextColumn(width="medium"),
                                    "Value": st.column_config.TextColumn(width="medium")})
        lt = link_table(res)
        if lt is not None:
            st.subheader("Ectopy after apneas vs. apnea-free sleep")
            st.dataframe(lt, hide_index=True, width="stretch")
            st.caption("Same patient, same night: rate in the 90 s after each apnea vs. sleep ≥2 min from any "
                       "breathing event. A 95% CI entirely above 1 means apneas are linked to extra beats in this patient.")

    st.subheader("Whole night")
    st.caption("Click a red diamond to open that episode in the signal viewer below. Drag across the chart to zoom "
               "in, double-click to zoom out.")
    fig = charts.timeline(res)
    sel = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points",
                          key=f"tl_{n.record}", config={"scrollZoom": False, "displaylogo": False})
    ep = res["episodes"]
    jump = None                                  # (unique key, seconds, label) of a newly chosen item
    try:
        pts = sel.selection.points if sel else []
        if pts and pts[0].get("customdata") is not None:
            i = int(pts[0]["customdata"])
            jump = (f"tl{i}", float(ep.loc[i].start), f"{ep.loc[i].type} at {charts.hhmm(ep.loc[i].start)}")
    except Exception:
        pass

    st.subheader("Events")
    tabs = st.tabs(["Arrhythmia episodes", "Apnea events"])
    with tabs[0]:
        if len(ep):
            types = sorted(ep.type.unique())
            c1, c2 = st.columns([3, 2])
            chosen = c1.multiselect("Show types", types, default=[t for t in types if t != "ventricular couplet"] or types)
            only_apnea = c2.checkbox("Only episodes starting within 90 s after an apnea", value=False)
            view = ep[ep.type.isin(chosen)]
            if only_apnea:
                view = view[view.after_apnea]
            show = view.assign(start_clock=[charts.hhmm(t) for t in view.start],
                               after_apnea_s=view.s_after_apnea_end.round(0))[
                ["start_clock", "type", "beats", "duration_s", "stage", "after_apnea_s"]].round(1)
            st.caption(f"{len(view)} episode(s). Click a row to open it in the signal viewer.")
            ev_sel = st.dataframe(show, hide_index=False, width="stretch", height=240,
                                  on_select="rerun", selection_mode="single-row", key=f"ep_{n.record}")
            rows = ev_sel.selection.rows if ev_sel else []
            if rows:
                e = view.iloc[rows[0]]
                jump = (f"ep{view.index[rows[0]]}", float(e.start),
                        f"{e.type} at {charts.hhmm(e.start)}" +
                        (f", {e.s_after_apnea_end:.0f} s after an apnea ended" if e.after_apnea else ""))
        else:
            st.info("No arrhythmia episodes detected.")
    with tabs[1]:
        at = apnea_table(res)
        if at is None:
            st.info("No scored apnea events in this recording.")
        else:
            st.caption("Click a row to open the apnea in the signal viewer.")
            a_sel = st.dataframe(at.drop(columns="_t"), width="stretch", height=240,
                                 on_select="rerun", selection_mode="single-row", key=f"ap_{n.record}")
            rows = a_sel.selection.rows if a_sel else []
            if rows:
                jump = (f"ap{rows[0]}", float(at._t.iloc[rows[0]]), f"{at.type.iloc[rows[0]]} at {at.start.iloc[rows[0]]}")

    signal_viewer(res, jump)

    st.subheader("Download")
    m = get_model()
    report = m.report(res)
    c = st.columns(3)
    c[0].download_button("Report (JSON)", json.dumps(report, indent=2, default=str), f"{n.record}_report.json")
    c[1].download_button("Arrhythmia episodes (CSV)", ep.to_csv(index=False), f"{n.record}_episodes.csv")
    c[2].download_button("Summary (text)", report["text"], f"{n.record}_summary.txt")



# --------------------------------------------------------------------------- #
# Signal viewer
# --------------------------------------------------------------------------- #
BASE = datetime(2000, 1, 1)


def _dt(sec: float) -> datetime:
    return BASE + timedelta(seconds=int(max(sec, 0)))


def _sec(dt: datetime) -> float:
    return (dt - BASE).total_seconds()


def _event_times(res, what: str) -> np.ndarray:
    n, ep, ann = res["night"], res["episodes"], res["ann"]
    if what == "arrhythmia episodes":
        return np.sort(ep.start.to_numpy(float)) if len(ep) else np.array([])
    if what == "apneas / hypopneas":
        return np.sort(n.ev_onset[np.isin(n.ev_type, ["obstructive", "mixed", "hypopnea"])].astype(float))
    if what == "ventricular beats":
        return ann["beat_t"][ann["beat_cls"] == 2]
    if what == "supraventricular beats":
        return ann["beat_t"][ann["beat_cls"] == 1]
    return np.array([])


def _fallback_channels(res, t0, t1) -> dict:
    """Signals available without the raw file: cached ECG, heart rate, SpO2, EEG band power."""
    from osa_cardiac.datasets import ECG_FS
    from osa_cardiac.signals import GRID_HZ
    n, ecg = res["night"], res["ecg125"]
    out = {}
    i0, i1 = int(t0 * ECG_FS), min(int(t1 * ECG_FS), len(ecg))
    out["ECG"] = (np.arange(i0, i1) / ECG_FS, ecg[i0:i1].astype(float), "ecg")
    g0, g1 = int(t0 * GRID_HZ), min(int(t1 * GRID_HZ), len(n.hr))
    tg = np.arange(g0, g1) / GRID_HZ
    out["Heart rate"] = (tg, n.hr[g0:g1].astype(float), "hr")
    if np.isfinite(n.spo2[g0:g1]).any():
        out["SpO2"] = (tg, n.spo2[g0:g1].astype(float), "spo2")
    bp = n.eeg_bp[g0:g1].astype(float)
    if np.isfinite(bp).any():
        with np.errstate(all="ignore"):
            rel = (bp[:, 2] + bp[:, 4]) / bp.sum(1)
        out["EEG alpha+beta share"] = (tg, rel, "other")
    return out


def signal_viewer(res, jump):
    from osa_cardiac.rawsignals import RawSource
    n = res["night"]
    rec, dur = n.record, float(n.duration_s)
    sk, wk, lk, jk = f"vs_{rec}", f"vw_{rec}", f"vlast_{rec}", f"vjump_{rec}"
    st.subheader("Signal viewer")
    st.session_state.setdefault(wk, 30)
    st.session_state.setdefault(sk, _dt(min(dur / 2, max(0.0, dur - 30))))
    # a newly chosen episode/apnea moves the viewer there (once; afterwards you can scroll freely)
    if jump and st.session_state.get(lk) != jump[0]:
        st.session_state[lk] = jump[0]
        st.session_state[jk] = jump[2]
        st.session_state[sk] = _dt(min(max(jump[1] - 5, 0), dur - 5))

    win = st.session_state[wk]

    def move(delta):
        cur = _sec(st.session_state[sk])
        st.session_state[sk] = _dt(min(max(cur + delta, 0), max(dur - st.session_state[wk], 0)))

    def step(direction, what):
        times = _event_times(res, what)
        cur = _sec(st.session_state[sk]) + 5
        nxt = times[times > cur + 1] if direction > 0 else times[times < cur - 1]
        if len(nxt):
            t = nxt[0] if direction > 0 else nxt[-1]
            st.session_state[sk] = _dt(max(t - 5, 0))
            single = {"arrhythmia episodes": "arrhythmia episode", "apneas / hypopneas": "apnea / hypopnea",
                      "ventricular beats": "ventricular beat", "supraventricular beats": "supraventricular beat"}
            st.session_state[jk] = f"{single.get(what, what)} at {charts.hhmm(t)}"

    def goto():
        txt = st.session_state.get(f"vgo_{rec}", "").strip()
        try:
            parts = [float(p) for p in txt.split(":")]
            sec = sum(v * 60 ** i for i, v in enumerate(reversed(parts)))
            st.session_state[sk] = _dt(min(max(sec, 0), dur - 5))
        except ValueError:
            pass

    st.slider("Position in the night (hh:mm:ss from start)", min_value=_dt(0), max_value=_dt(max(dur - 5, 1)),
              step=timedelta(seconds=1), format="HH:mm:ss", key=sk)
    c = st.columns([1, 1, 1, 1, 2.2, 1.6])
    c[0].button("Back 1 window", on_click=move, args=(-win,), width="stretch", help="Back one full window")
    c[1].button("Back ½ window", on_click=move, args=(-win / 2,), width="stretch")
    c[2].button("Forward ½ window", on_click=move, args=(win / 2,), width="stretch")
    c[3].button("Forward 1 window", on_click=move, args=(win,), width="stretch", help="Forward one full window")
    c[4].select_slider("Window length", options=[10, 30, 60, 120, 300], key=wk,
                       format_func=lambda v: f"{v} s" if v < 60 else f"{v // 60} min")
    c[5].text_input("Go to (hh:mm:ss)", key=f"vgo_{rec}", on_change=goto, placeholder="2:15:30")
    e = st.columns([2, 1, 1, 3])
    what = e[0].selectbox("Step through", ["arrhythmia episodes", "apneas / hypopneas", "ventricular beats",
                                            "supraventricular beats"], key=f"vwhat_{rec}")
    e[1].button("← previous", on_click=step, args=(-1, what), width="stretch")
    e[2].button("next →", on_click=step, args=(1, what), width="stretch")
    if st.session_state.get(jk):
        e[3].markdown(f"<div style='padding-top:1.9rem'>Showing: <b>{st.session_state[jk]}</b></div>",
                      unsafe_allow_html=True)

    t0 = _sec(st.session_state[sk])
    t1 = min(t0 + win, dur)
    src = RawSource(n.dataset, rec, res.get("source"))
    channels = None
    if src.available():
        all_ch = src.channels()
        default = src.default_channels(n.meta.get("eeg_name") or n.meta.get("eeg_channel"))
        pick = st.multiselect("Channels", all_ch, default=default, key=f"vch_{rec}")
        if pick:
            try:
                channels = src.read(pick, t0, t1)
            except Exception as ex:
                st.warning(f"Could not read raw channels ({ex}); showing derived signals.")
    elif src.can_fetch():
        st.info("Showing the analysed ECG, heart rate and SpO2. Raw EEG, EOG, airflow and breathing-effort "
                "channels for this night are not on this computer yet.")
        if st.button("Load raw channels for this night (downloads ~130 MB once)"):
            with st.spinner("Downloading from PhysioNet ..."):
                src.fetch()
            st.rerun()
    if channels is None:
        channels = _fallback_channels(res, t0, t1)
    st.plotly_chart(charts.signal_view(res, channels, t0, t1), width="stretch",
                    config={"scrollZoom": False, "displaylogo": False}, key=f"sv_{rec}")
    st.caption("Shaded purple: scored breathing events (labelled at the top); light orange: arousals; sleep "
               "stage of each 30-s epoch along the top. On the ECG row: **V** = ventricular extra beat, "
               "**S** = supraventricular extra beat, **N** = normal, **?** = unreadable (noise). "
               "Use the buttons and slider to move through the night; drag on the chart to pan, double-click to reset.")

# --------------------------------------------------------------------------- #
# Validate
# --------------------------------------------------------------------------- #
def page_validate():
    st.title("Check the models against expert labels")
    st.caption("Point this at any ECG dataset with expert beat labels (WFDB format: .hea + .dat + .atr/.ecg/...). "
               "The full pipeline runs exactly as in a real analysis and is scored against the experts.")
    mode = st.radio("Dataset", ["Download from PhysioNet", "Folder on this computer"], horizontal=True)
    folder = None
    if mode == "Download from PhysioNet":
        c = st.columns([2, 1, 1])
        db = c[0].text_input("PhysioNet database name", "incartdb",
                             help="The part after physionet.org/content/, e.g. incartdb, svdb, ltafdb, nstdb, edb.")
        ver = c[1].text_input("Version", "1.0.0")
        mx = c[2].number_input("Max records", 1, 500, 25)
        st.caption("Good independent tests: **incartdb** (12-lead arrhythmia), **svdb** (supraventricular), "
                   "**edb** (European ST-T), **ltafdb** (long-term AF, large).")
        if db in PN.TRAINING_DBS:
            st.warning(f"`{db}` was used for {PN.TRAINING_DBS[db]}. Scores will look better than on new data.")
        if st.button("Download and validate", type="primary"):
            bar = st.progress(0.0, "Downloading ...")
            try:
                folder = PN.download(db, ROOT / "data" / "raw", ver, int(mx),
                                     progress=lambda f, r: bar.progress(f, f"Downloading {r}"))
            except ValueError as e:
                st.error(str(e))
                return
    else:
        path = st.text_input("Folder with WFDB records", str(ROOT / "data" / "raw" / "incartdb"))
        name = Path(path).name
        if name in PN.TRAINING_DBS:
            st.warning(f"`{name}` was used for {PN.TRAINING_DBS[name]}. Scores will look better than on new data.")
        if st.button("Validate", type="primary"):
            folder = Path(path)
    if folder is None:
        if "validation" in st.session_state:             # keep the last results on screen
            show_validation(*st.session_state["validation"])
        return
    recs = V.find_records(folder)
    if not recs:
        st.error("No records with both a signal file and an annotation file found there.")
        return
    bar = st.progress(0.0, "Analyzing ...")
    table, pooled = V.validate_folder(folder, get_model(), progress=lambda f, r: bar.progress(f, f"Analyzing {r}"))
    st.session_state["validation"] = (str(folder), table, pooled)
    show_validation(str(folder), table, pooled)


def show_validation(folder, table, pooled):
    st.success(f"{pooled['records']} records, {pooled['hours']:.1f} h, {pooled['expert_beats']:,} expert-labelled beats")
    def pair(a, b):
        return f"{fmt(100 * a, '%', 0) if a is not None else '—'} / {fmt(100 * b, '%', 0) if b is not None else '—'}"
    c = st.columns(4)
    c[0].metric("Heartbeats found", fmt(100 * pooled["beat_detection_sensitivity"], "%"), border=True)
    c[1].metric("Ventricular: found / correct", pair(pooled["V_sensitivity"], pooled["V_ppv"]), border=True,
                help=f"{pooled['V_expert_beats']:,} expert-labelled ventricular beats")
    c[2].metric("Supraventric.: found / correct", pair(pooled["S_sensitivity"], pooled["S_ppv"]), border=True,
                help=f"{pooled['S_expert_beats']:,} expert-labelled supraventricular beats")
    if "af_auroc" in pooled:
        c[3].metric("AF: found / correct-negative", pair(pooled["af_sensitivity"], pooled["af_specificity"]),
                    border=True, help=f"AUROC {pooled['af_auroc']:.3f} over {pooled['af_segments']:,} 30-s segments")
    else:
        c[3].metric("Atrial fibrillation", "not tested", border=True,
                    help="No AF in this dataset's expert rhythm labels" if "af_segments" in pooled
                    else "This dataset has no expert rhythm labels")
    st.caption("“Found” = sensitivity (share of the experts' beats the model also labelled that way). "
               "“Correct” = positive predictive value (share of the model's labels the experts agree with).")
    cm = pd.DataFrame(pooled["confusion_rows_expert_cols_model"], index=["expert N", "expert S", "expert V"],
                      columns=["model N", "model S", "model V"])
    st.subheader("Beat-by-beat agreement")
    st.dataframe(cm, width="stretch")
    st.subheader("Per record")
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.download_button("Per-record results (CSV)", table.to_csv(index=False), "validation_per_record.csv")
    st.download_button("Summary (JSON)", json.dumps(pooled, indent=2, default=float), "validation_summary.json")


# --------------------------------------------------------------------------- #
# Model performance
# --------------------------------------------------------------------------- #
def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def page_performance():
    st.title("How good are the models?")
    st.caption("Every number below comes from people or hospitals the model did not train on.")
    am = _load(ROOT / "results" / "arrhythmia_metrics.json")
    if am:
        st.subheader("Heartbeat classifier (BeatNet, neural network)")
        rows = [{"Test set": k, "Ventricular found": v["V_sensitivity"], "Ventricular correct": v["V_ppv"],
                 "Supraventricular found": v["S_sensitivity"], "Supraventricular correct": v["S_ppv"],
                 "Ectopic vs normal AUROC": v.get("ectopic_vs_normal_auroc")} for k, v in am["beatnet"].items()]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.caption("Supraventricular beats are hard to separate from normal beats on one lead; treat S results as "
                   "screening only.")
        st.subheader("Atrial fibrillation detector (AFNet, neural network)")
        af = am["afnet"]
        st.dataframe(pd.DataFrame([{"Model": k, **v} for k, v in af.items() if isinstance(v, dict) and "auroc" in v]).round(3),
                     hide_index=True, width="stretch")
    hr = _load(ROOT / "results" / "heart_risk_metrics.json")
    if hr:
        st.subheader("Heart-disease rhythm score")
        rows = [{"Comparison": k, "AUROC": v["auroc_mean"]} for k, v in hr["models"].items()]
        rows += [{"Comparison": k, "AUROC": v["auroc_mean"]} for k, v in hr.items()
                 if isinstance(v, dict) and "auroc_mean" in v and k != "models"]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.caption("Trained on Holter recordings of heart-failure and sudden-cardiac-death patients vs. healthy "
                   "people. It measures similarity, not future risk: no outcome data was available.")
    st.subheader("Apnea models (994 sleep studies, external test on SLPDB)")
    import joblib
    rows = []
    for name in ("cardiac_response", "apnea_forecast"):
        p = ROOT / "models" / f"{name}.joblib"
        if p.exists():
            b = joblib.load(p)
            rows.append({"Model": name, "Internal AUROC (held-out people)": b["cv_scores"]["auroc"],
                         "People": b["n_subjects"]})
    ext = _load(ROOT / "results" / "external_slpdb.json") or {}
    for r in rows:
        r["SLPDB AUROC (other hospital)"] = ext.get(r["Model"], {}).get("auroc")
    if rows:
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    trig = _load(ROOT / "results" / "cardiac_challenge2018" / "triggers.json")
    if trig:
        st.subheader("Cohort finding: apneas trigger ectopic beats")
        rows = []
        for o, name in (("n_v", "ventricular"), ("n_s", "supraventricular"), ("n_ect", "any")):
            m = trig[o].get("main", {}).get("exposed")
            if m:
                rows.append({"Ectopic beats": name, "Rate ratio after apnea": m["rate_ratio"],
                             "95% CI": f"{m['ci95'][0]:.2f}-{m['ci95'][1]:.2f}", "p": m["p"]})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
        for fig in ("fig_triggers.png", "fig_heart_risk_by_osa.png"):
            p = ROOT / "results" / "cardiac_challenge2018" / fig
            if p.exists():
                st.image(str(p), width=760)


def page_about():
    st.title("About OSA-Cardiac")
    st.markdown("""
**What it does.** Reads an overnight recording and reports heart-rhythm problems, sleep apnea,
and how the two are connected: which arrhythmias happen right after breathing pauses.

**What goes in.** A sleep study (EDF with scored sleep stages and breathing events, as XML, CSV or
EDF+ annotations) for the full analysis, or any single-lead ECG (EDF or PhysioNet/WFDB) for the
heart-rhythm part alone.

**How flags work.** Each flag shows the rule that produced it. Thresholds follow common clinical
conventions but are screening cut-offs to prompt review, not diagnoses. Beat and rhythm labels come
from neural networks and must be confirmed on the ECG strip.
""")
    st.subheader("Flag rules")
    st.dataframe(pd.DataFrame(list(FLAG_RULES.items()), columns=["Flag", "Rule"]), hide_index=True,
                 width="stretch")
    st.warning("Research software. Not a medical device and not validated for clinical decisions. "
               "Files are processed by the computer running this app. Run it on your own computer for any "
               "patient data, and only with de-identified data your institution has approved. Never upload "
               "patient recordings to a copy of this app hosted on the internet.")


PAGES = {"Analyze a recording": page_analyze, "Validate on labelled data": page_validate,
         "Model performance": page_performance, "About & limitations": page_about}
with st.sidebar:
    st.markdown("### OSA-Cardiac")
    page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.caption("Sleep apnea → nocturnal arrhythmia review. Research use only.")
PAGES[page]()
