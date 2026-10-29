"""Plotly figures for the app: whole-night timeline and ECG strips."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from osa_cardiac.datasets import ECG_FS, EPOCH_S
from osa_cardiac.signals import GRID_HZ

# fixed colour per meaning (never re-used for something else)
C_HR, C_SPO2 = "#2a78d6", "#1baf7a"
C_V, C_S, C_AF = "#eb6834", "#eda100", "#e87ba4"
C_EVENT = {"obstructive": "#4a3aa7", "mixed": "#7c6fd1", "hypopnea": "#9a8fe0", "central": "#8a8a85"}
C_N = "#8a8a85"
STAGE_Y = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}                 # W, REM, N1, N2, N3 (hypnogram order)
STAGE_LABEL = ["N3", "N2", "N1", "REM", "Wake"]


def hhmm(t: float) -> str:
    t = int(max(t, 0))
    return f"{t // 3600:d}:{(t % 3600) // 60:02d}:{t % 60:02d}"


def _binned(x: np.ndarray, sec: float):
    k = max(1, int(sec * GRID_HZ))
    n = len(x) // k
    if n == 0:
        return np.array([]), np.array([])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            y = np.nanmedian(x[:n * k].reshape(n, k), 1)
    return (np.arange(n) * k + k / 2) / GRID_HZ / 3600, y


def timeline(res: dict) -> go.Figure:
    n, ann, ep = res["night"], res["ann"], res["episodes"]
    staged = bool(np.isin(n.stages, [0, 1, 2, 3, 4]).any())
    has_spo2 = bool(np.isfinite(n.spo2).any())
    rows = (["Sleep stage"] if staged else []) + (["Breathing events"] if len(n.ev_onset) else []) + \
           ["Heart rate (bpm)"] + (["SpO2 (%)"] if has_spo2 else []) + ["Heart rhythm events"]
    heights = {"Sleep stage": 0.14, "Breathing events": 0.12, "Heart rate (bpm)": 0.3,
               "SpO2 (%)": 0.18, "Heart rhythm events": 0.2}
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        row_heights=[heights[r] for r in rows], subplot_titles=rows)
    row = {name: i + 1 for i, name in enumerate(rows)}

    if staged:
        t = np.arange(len(n.stages)) * EPOCH_S / 3600
        y = np.array([STAGE_Y.get(int(s), np.nan) for s in n.stages], float)
        fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(shape="hv", color=C_N, width=1.5),
                                 name="Sleep stage", showlegend=False,
                                 hovertemplate="%{x:.2f} h<extra></extra>"), row=row["Sleep stage"], col=1)
        fig.update_yaxes(tickvals=list(range(5)), ticktext=STAGE_LABEL, row=row["Sleep stage"], col=1)

    if len(n.ev_onset):
        kinds = [k for k in C_EVENT if (n.ev_type == k).any()]
        for yi, k in enumerate(kinds):
            m = n.ev_type == k
            xs, ys = [], []
            for a, b in zip(n.ev_onset[m], n.ev_end[m]):
                xs += [a / 3600, b / 3600, None]
                ys += [yi, yi, None]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C_EVENT[k], width=9),
                                     name=k, legendgroup="events", hoverinfo="skip"),
                          row=row["Breathing events"], col=1)
        fig.update_yaxes(tickvals=list(range(len(kinds))), ticktext=kinds, range=[-0.7, len(kinds) - 0.3],
                         row=row["Breathing events"], col=1)

    x, y = _binned(n.hr, 5)
    fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", line=dict(color=C_HR, width=1.2), name="Heart rate",
                               hovertemplate="%{x:.2f} h: %{y:.0f} bpm<extra></extra>"),
                  row=row["Heart rate (bpm)"], col=1)
    af = ep[ep.type == "AF-like rhythm"] if len(ep) else ep
    for _, e in af.iterrows():
        fig.add_vrect(x0=e.start / 3600, x1=e.end / 3600, fillcolor=C_AF, opacity=0.18, line_width=0,
                      row=row["Heart rate (bpm)"], col=1)
    if has_spo2:
        x, y = _binned(n.spo2, 5)
        fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", line=dict(color=C_SPO2, width=1.2), name="SpO2",
                                   hovertemplate="%{x:.2f} h: %{y:.0f}%<extra></extra>"),
                      row=row["SpO2 (%)"], col=1)
        fig.add_hline(y=90, line=dict(color=C_N, dash="dot", width=1), row=row["SpO2 (%)"], col=1)

    r = row["Heart rhythm events"]
    bt, c = ann["beat_t"], ann["beat_cls"]
    lanes = ["Ventricular beat", "Supraventricular beat", "Episode"]
    for code, lane, col in ((2, 0, C_V), (1, 1, C_S)):
        t = bt[c == code] / 3600
        fig.add_trace(go.Scattergl(x=t, y=np.full(len(t), lane), mode="markers",
                                   marker=dict(symbol="line-ns-open", size=10, color=col, line=dict(width=1.2)),
                                   name=lanes[lane], hovertemplate="%{x:.3f} h<extra>" + lanes[lane] + "</extra>"),
                      row=r, col=1)
    if len(ep):
        show = ep[ep.type != "AF-like rhythm"]
        fig.add_trace(go.Scatter(x=show.start / 3600, y=np.full(len(show), 2), mode="markers",
                                 marker=dict(size=9, color="#d64545", symbol="diamond", line=dict(width=1, color="white")),
                                 customdata=show.index.to_numpy(), text=show.type, name="Episode (click)",
                                 hovertemplate="%{text}<br>%{x:.3f} h<extra>click to view ECG</extra>"),
                      row=r, col=1)
    fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["V beats", "S beats", "Episodes"], range=[-0.6, 2.6], row=r, col=1)
    fig.update_xaxes(title_text="Hours from start of recording", row=len(rows), col=1)
    fig.update_layout(height=170 * len(rows) + 80, margin=dict(l=10, r=10, t=40, b=40),
                      legend=dict(orientation="h", y=-0.08), hovermode="closest", dragmode="zoom")
    return fig


def ecg_strip(res: dict, center: float, half: float = 6.0, title: str = "") -> go.Figure:
    n, ann, ecg = res["night"], res["ann"], res["ecg125"]
    a, b = max(0.0, center - half), min(len(ecg) / ECG_FS, center + half)
    i0, i1 = int(a * ECG_FS), int(b * ECG_FS)
    t = np.arange(i0, i1) / ECG_FS
    x = ecg[i0:i1].astype(float)
    fig = go.Figure()
    for on, off, k in zip(n.ev_onset, n.ev_end, n.ev_type):
        if off > a and on < b:
            fig.add_vrect(x0=max(on, a), x1=min(off, b), fillcolor=C_EVENT.get(k, C_N), opacity=0.12,
                          line_width=0, annotation_text=f"{k} apnea" if k != "hypopnea" else "hypopnea",
                          annotation_position="top left", annotation_font_size=11)
    fig.add_trace(go.Scatter(x=t, y=x, mode="lines", line=dict(color="#222", width=1), name="ECG",
                             hoverinfo="skip"))
    m = (ann["beat_t"] >= a) & (ann["beat_t"] <= b)
    names = {0: "N", 1: "S", 2: "V", -1: "?"}
    cols = {0: C_N, 1: C_S, 2: C_V, -1: "#bbbbbb"}
    top = np.nanmax(x) if len(x) else 1
    for cls in (0, 1, 2, -1):
        mm = m & (ann["beat_cls"] == cls)
        if mm.any():
            bt = ann["beat_t"][mm]
            fig.add_trace(go.Scatter(x=bt, y=np.full(len(bt), top * 1.08), mode="text+markers",
                                     text=[names[cls]] * len(bt), textposition="top center",
                                     marker=dict(size=6, color=cols[cls]), textfont=dict(color=cols[cls], size=12),
                                     name={0: "normal", 1: "supraventricular", 2: "ventricular", -1: "unreadable"}[cls],
                                     hovertemplate="%{x:.2f} s<extra></extra>"))
    rr = np.diff(ann["beat_t"][m])
    if len(rr):
        mid = ann["beat_t"][m][:-1] + rr / 2
        fig.add_trace(go.Scatter(x=mid, y=np.full(len(mid), np.nanmin(x) * 1.1 if len(x) else 0),
                                 mode="text", text=[f"{v:.2f}" for v in rr], textfont=dict(size=9, color=C_N),
                                 name="RR (s)", hoverinfo="skip"))
    fig.update_xaxes(range=[a, b], dtick=1, minor=dict(dtick=0.2, showgrid=True, gridcolor="rgba(214,69,69,0.10)"),
                     gridcolor="rgba(214,69,69,0.25)", title_text=f"seconds from start (clock {hhmm(a)} - {hhmm(b)})")
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=40), title=title,
                      legend=dict(orientation="h", y=-0.3), showlegend=True)
    return fig


# --------------------------------------------------------------------------- #
# Multi-channel signal viewer
# --------------------------------------------------------------------------- #
ROW_COLOR = {"eeg": "#2a2a2a", "eog": "#5a5a55", "emg": "#5a5a55", "ecg": "#1b1b1b",
             "airflow": C_HR, "effort": "#4a3aa7", "spo2": C_SPO2, "hr": C_HR, "other": "#5a5a55"}
ROW_WEIGHT = {"eeg": 1.3, "eog": 0.9, "emg": 0.7, "ecg": 1.4, "airflow": 1.0, "effort": 0.8,
              "spo2": 0.8, "hr": 0.8, "other": 0.8}
STAGE_NAME = {-1: "unscored", 0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}


def signal_view(res: dict, channels: dict, t0: float, t1: float) -> go.Figure:
    """channels: {label: (time_s, values, kind)} already cut to [t0, t1].
    Breathing events are shaded on every row; beat labels sit on the ECG row."""
    from osa_cardiac.rawsignals import UNITS, minmax_decimate
    n, ann = res["night"], res["ann"]
    labels = list(channels)
    weights = [ROW_WEIGHT.get(channels[k][2], 0.8) for k in labels]
    fig = make_subplots(rows=len(labels), cols=1, shared_xaxes=True, vertical_spacing=0.012,
                        row_heights=[w / sum(weights) for w in weights])
    span = t1 - t0
    for r, name in enumerate(labels, start=1):
        t, x, kind = channels[name]
        t, x = minmax_decimate(t, x, 8000)
        fig.add_trace(go.Scattergl(x=t, y=x, mode="lines", line=dict(color=ROW_COLOR.get(kind, "#555"), width=0.9),
                                   name=name, showlegend=False,
                                   hovertemplate=f"{name}: %{{y:.1f}} {UNITS.get(kind, '')}<extra>%{{x:.1f}} s</extra>"),
                      row=r, col=1)
        fig.update_yaxes(title_text=f"{name}<br><sub>{UNITS.get(kind, '')}</sub>", title_font=dict(size=10),
                         tickfont=dict(size=8), row=r, col=1, zeroline=False, showgrid=False)
        if kind == "spo2":
            fig.add_hline(y=90, line=dict(color=C_N, dash="dot", width=1), row=r, col=1)
        if kind == "ecg":
            m = (ann["beat_t"] >= t0) & (ann["beat_t"] <= t1)
            bt, cls = ann["beat_t"][m], ann["beat_cls"][m]
            top = np.nanpercentile(x, 99.5) if len(x) else 1
            for code, col, lab in ((1, C_S, "S"), (2, C_V, "V"), (-1, "#bbbbbb", "?")):
                mm = cls == code
                if mm.any():
                    fig.add_trace(go.Scatter(x=bt[mm], y=np.full(mm.sum(), top * 1.15),
                                             mode="markers+text" if span <= 90 else "markers",
                                             text=[lab] * int(mm.sum()), textposition="top center",
                                             textfont=dict(color=col, size=11), marker=dict(color=col, size=7,
                                             symbol="triangle-down"), showlegend=False,
                                             hovertemplate=f"{lab} beat %{{x:.2f}} s<extra></extra>"), row=r, col=1)
            if span <= 30:
                nn = cls == 0
                fig.add_trace(go.Scatter(x=bt[nn], y=np.full(nn.sum(), top * 1.15), mode="text", text=["N"] * int(nn.sum()),
                                         textfont=dict(color=C_N, size=9), showlegend=False, hoverinfo="skip"),
                              row=r, col=1)
    # breathing events and arousals on every row
    for on, off, k in zip(n.ev_onset, n.ev_end, n.ev_type):
        if off > t0 and on < t1:
            fig.add_vrect(x0=max(on, t0), x1=min(off, t1), fillcolor=C_EVENT.get(k, C_N), opacity=0.13,
                          line_width=0, row="all", col=1)
            fig.add_annotation(x=(max(on, t0) + min(off, t1)) / 2, y=1.0, yref="paper", yanchor="bottom",
                               text=k, showarrow=False, font=dict(size=10, color=C_EVENT.get(k, C_N)))
    for on, off in zip(n.ar_onset, n.ar_end):
        if off > t0 and on < t1:
            fig.add_vrect(x0=max(on, t0), x1=min(off, t1), fillcolor="#eda100", opacity=0.08, line_width=0,
                          row="all", col=1)
    # sleep stage of each 30-s epoch along the top
    for e in range(int(t0 // EPOCH_S), int(t1 // EPOCH_S) + 1):
        if 0 <= e < len(n.stages) and span <= 600:
            xs = max(e * EPOCH_S, t0)
            fig.add_annotation(x=xs, y=1.0, yref="paper", yanchor="top", xanchor="left", showarrow=False,
                               text=STAGE_NAME.get(int(n.stages[e]), ""), font=dict(size=9, color=C_N))
    tick = 1 if span <= 15 else 5 if span <= 60 else 10 if span <= 180 else 30
    ticks = np.arange(np.ceil(t0 / tick) * tick, t1 + 1e-6, tick)
    fig.update_xaxes(range=[t0, t1], tickvals=ticks, ticktext=[hhmm(v) for v in ticks], showgrid=True,
                     gridcolor="rgba(214,69,69,0.18)", tickfont=dict(size=9),
                     minor=dict(dtick=0.2, showgrid=span <= 15, gridcolor="rgba(214,69,69,0.07)"))
    fig.update_xaxes(title_text="time from start of recording (h:mm:ss)", row=len(labels), col=1)
    fig.update_layout(height=max(380, 105 * len(labels) + 80), margin=dict(l=10, r=10, t=30, b=40),
                      hovermode="x unified", dragmode="pan")
    return fig
