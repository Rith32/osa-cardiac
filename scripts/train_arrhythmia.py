"""
Train and test the arrhythmia networks; saves models/beatnet.pt, models/afnet.pt and
results/arrhythmia_metrics.json.

BeatNet: train MIT-BIH DS1 (val = 4 DS1 records for early stopping)
         test  MIT-BIH DS2 (new patients), INCART lead II (new hospital/device), SLPDB (sleep ECG)
AFNet:   5-fold record-grouped CV on MIT-BIH AF DB + MIT-BIH Arrhythmia, then final fit on all;
         false-alarm check on 18 healthy 24-h recordings (nsrdb); compared to logistic regression
         on classic RR-irregularity features.

  python scripts/train_arrhythmia.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from osa_cardiac import arrhythmia as A  # noqa: E402
from osa_cardiac.datasets import SLPDB_RECORDS  # noqa: E402

RAW = ROOT / "data" / "raw"
VAL = ["119", "215", "220"]          # keeps the S-rich records 209/207/201/223 in training
torch.manual_seed(0)
np.random.seed(0)


def stack(parts):
    W, R, y, g = zip(*parts)
    return np.concatenate(W), np.concatenate(R), np.concatenate(y), np.concatenate(g)


def load_set(db, records, lead=None, ann="atr"):
    parts = []
    for r in records:
        W, R, y = A.load_labelled_beats(RAW / db, r, lead=lead, ann=ann)
        parts.append((W, R, y, np.full(len(y), f"{db}/{r}")))
    return stack(parts)


def beat_report(y, P) -> dict:
    yh = P.argmax(1)
    cm = confusion_matrix(y, yh, labels=[0, 1, 2])
    rep = {"n_beats": int(len(y)), "counts": {c: int((y == i).sum()) for i, c in enumerate(A.CLASSES)},
           "confusion_rows_true_cols_pred": cm.tolist(),
           "accuracy": float((yh == y).mean()),
           "macro_f1": float(f1_score(y, yh, labels=[0, 1, 2], average="macro", zero_division=0))}
    for i, c in enumerate(A.CLASSES):
        tp = cm[i, i]
        rep[f"{c}_sensitivity"] = float(tp / max(cm[i].sum(), 1))
        rep[f"{c}_ppv"] = float(tp / max(cm[:, i].sum(), 1))
    ect = np.isin(y, [1, 2]).astype(int)
    if ect.any() and not ect.all():
        rep["ectopic_vs_normal_auroc"] = float(roc_auc_score(ect, P[:, 1] + P[:, 2]))
    return rep


def train_beatnet(W, R, y, Wv, Rv, yv, epochs=30):
    dev = A.device()
    m = A.build_beatnet().to(dev)
    freq = np.bincount(y, minlength=3)
    w = torch.tensor((freq.sum() / np.maximum(freq, 1)) ** 0.5, dtype=torch.float32, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w / w.mean())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Wt, Rt, yt = (torch.from_numpy(a) for a in (W, R, y.astype(np.int64)))
    best, state = -1, None
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            o = m(A.augment_beats(Wt[b].to(dev)), Rt[b].to(dev))
            loss = loss_fn(o, yt[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        pv = A.predict_beats(m, Wv, Rv)
        f1 = f1_score(yv, pv.argmax(1), labels=[1, 2], average="macro", zero_division=0)
        print(f"  epoch {ep + 1:2d}  val macro-F1(S,V) {f1:.3f}", flush=True)
        if f1 > best:
            best, state = f1, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    return m


# --------------------------------------------------------------------------- #
def af_features(X):
    """Classic AF features from an RR window (for the logistic-regression baseline)."""
    rr = np.exp(X[:, 1])
    d = np.diff(rr, axis=1)
    return np.stack([np.sqrt((d ** 2).mean(1)) / rr.mean(1), rr.std(1) / rr.mean(1),
                     (np.abs(d) > 0.05).mean(1), np.log(rr.mean(1)),
                     ((d[:, 1:] * d[:, :-1]) < 0).mean(1)], 1)


def train_afnet(X, y, epochs=15):
    dev = A.device()
    m = A.build_afnet().to(dev)
    pw = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float32, device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw.sqrt())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = loss_fn(m(Xt[b].to(dev)), yt[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


def main():
    out = {}
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    t0 = time.time()

    # ---------------- BeatNet ----------------
    print("Loading labelled beats ...", flush=True)
    tr_recs = [r for r in A.DS1 if r not in VAL]
    W, R, y, _ = load_set("mitdb", tr_recs)
    Wv, Rv, yv, _ = load_set("mitdb", VAL)
    Wt, Rt, yt, _ = load_set("mitdb", [r for r in A.DS2 if r not in A.MITDB_PACED])
    inc = sorted((RAW / "incartdb" / "RECORDS").read_text().split())
    Wi, Ri, yi, _ = load_set("incartdb", inc, lead="II")
    Ws, Rs, ys, _ = load_set("slpdb", SLPDB_RECORDS, ann="ecg")
    print(f"train {len(y)} beats {np.bincount(y)}, val {len(yv)}, DS2 {len(yt)}, INCART {len(yi)}, "
          f"SLPDB {len(ys)} [{time.time() - t0:.0f}s]", flush=True)

    print("Training BeatNet (CNN) ...", flush=True)
    bn = train_beatnet(W, R, y, Wv, Rv, yv)
    torch.save(bn.state_dict(), ROOT / "models" / "beatnet.pt")
    out["beatnet"] = {}
    for name, (Wx, Rx, yx) in {"MIT-BIH DS2 (new patients)": (Wt, Rt, yt),
                                "INCART (new hospital, lead II)": (Wi, Ri, yi),
                                "SLPDB (sleep ECG)": (Ws, Rs, ys)}.items():
        rep = beat_report(yx, A.predict_beats(bn, Wx, Rx))
        out["beatnet"][name] = rep
        print(f"  {name}: acc {rep['accuracy']:.3f} | V sens {rep['V_sensitivity']:.3f} "
              f"PPV {rep['V_ppv']:.3f} | S sens {rep['S_sensitivity']:.3f} PPV {rep['S_ppv']:.3f} "
              f"| ectopic AUROC {rep.get('ectopic_vs_normal_auroc', float('nan')):.3f}", flush=True)

    # ---------------- AFNet ----------------
    print("Loading AF rhythm data ...", flush=True)
    Xs, ys_, gs = [], [], []
    for r in (RAW / "afdb" / "RECORDS").read_text().split():
        X, yy = A.load_af_sequences(RAW / "afdb", r, "qrs")
        Xs.append(X); ys_.append(yy); gs.append(np.full(len(yy), f"afdb/{r}"))
    for r in (RAW / "mitdb" / "RECORDS").read_text().split():
        if r in A.MITDB_PACED:
            continue
        X, yy = A.load_af_sequences(RAW / "mitdb", r, "atr")
        Xs.append(X); ys_.append(yy); gs.append(np.full(len(yy), f"mitdb/{r}"))
    X, yaf, g = np.concatenate(Xs), np.concatenate(ys_), np.concatenate(gs)
    print(f"  {len(yaf)} RR windows, {int(yaf.sum())} AF, {len(np.unique(g))} records", flush=True)

    oof_nn, oof_lr = np.zeros(len(yaf)), np.zeros(len(yaf))
    F = af_features(X)
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, groups=g)):
        torch.manual_seed(k)
        oof_nn[te] = A.predict_af(train_afnet(X[tr], yaf[tr]), X[te])
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(F[tr], yaf[tr])
        oof_lr[te] = lr.predict_proba(F[te])[:, 1]
    af = {}
    for name, p in (("AFNet (CNN)", oof_nn), ("logistic regression on RR features", oof_lr)):
        yh = p >= 0.5
        af[name] = {"auroc": float(roc_auc_score(yaf, p)),
                    "sensitivity": float(yh[yaf == 1].mean()), "specificity": float(1 - yh[yaf == 0].mean())}
        print(f"  {name}: record-grouped CV AUROC {af[name]['auroc']:.3f}, sens "
              f"{af[name]['sensitivity']:.3f}, spec {af[name]['specificity']:.3f}", flush=True)
    afnet = train_afnet(X, yaf)
    torch.save(afnet.state_dict(), ROOT / "models" / "afnet.pt")

    # false alarms on healthy people (no AF expected)
    fa = []
    import wfdb
    for r in (RAW / "nsrdb" / "RECORDS").read_text().split():
        a = wfdb.rdann(str(RAW / "nsrdb" / r), "atr")
        fs = wfdb.rdheader(str(RAW / "nsrdb" / r)).fs
        beats = a.sample[np.isin(a.symbol, list("NLRejAaJSVEF"))] / fs
        Xn, _ = A.rr_sequences(beats)
        Xn = Xn[np.isfinite(Xn).all((1, 2))]
        fa.append(float((A.predict_af(afnet, Xn) >= 0.5).mean()))
    af["healthy_nsrdb_false_alarm_fraction_of_windows"] = {"median": float(np.median(fa)),
                                                           "max": float(np.max(fa))}
    print(f"  healthy 24-h recordings: median {np.median(fa) * 100:.2f}% of windows flagged AF "
          f"(max {np.max(fa) * 100:.2f}%)", flush=True)
    out["afnet"] = af
    (ROOT / "results" / "arrhythmia_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
