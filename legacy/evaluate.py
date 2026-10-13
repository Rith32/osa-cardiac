"""
evaluate.py — leakage-safe LOSO evaluation for the slpdb EEG+ECG pipeline.

For every leave-one-subject-out fold:
  1. build loaders with `make_loaders` (subject-disjoint, train-only stats,
     train-only sampling; `audit_leakage` raises if anything is violated),
  2. train a model on the training subjects (early stopping on VALIDATION AUPRC),
  3. pick each head's decision threshold on the VALIDATION subjects only,
  4. predict the held-out TEST subject with that frozen threshold.

Test predictions from all folds are then pooled (each subject scored by the
model and threshold of the fold that never saw it) and reported per head:
  Accuracy, Precision, Recall/Sensitivity, Specificity, F1 (binary/macro/weighted),
  Balanced accuracy, MCC, AUROC, AUPRC (+ prevalence = AUPRC chance level),
  TP/FP/TN/FN, sklearn classification_report, per-subject table and
  subject-level bootstrap 95% CIs.

Usage
-----
  # baseline CNN, all 16 folds
  python evaluate.py --data_dir ./slpdb --out results/
  # quick check on 3 folds
  python evaluate.py --folds 3 --epochs 5
  # score predictions from your own model (e.g. the SynthSleepNet adaptation)
  python evaluate.py --predictions my_preds.csv     # cols: subject,head,y,p,threshold

Plug in your own model: give `run_loso` a `model_fn()` returning an nn.Module whose
forward(x) returns {"apnea": logits[B], "cardiac": logits[B]}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

HEADS = {"apnea": ["Normal", "Apnea/Hypopnea"],
         "cardiac": ["Stable", "Cardiac proxy event"]}


# --------------------------------------------------------------------------- #
# Metrics (pure numpy / sklearn)
# --------------------------------------------------------------------------- #
def choose_threshold(y: np.ndarray, p: np.ndarray, method: str = "f1") -> float:
    """Pick a decision threshold on VALIDATION data. Never call this on test data."""
    if len(np.unique(y)) < 2:
        return 0.5
    if method == "youden":
        from sklearn.metrics import roc_curve
        fpr, tpr, thr = roc_curve(y, p)
        return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.nanargmax(f1)])


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold) -> dict:
    """threshold may be a scalar or a per-sample array (pooled LOSO folds)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    yhat = (p >= np.asarray(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "prevalence": float(y.mean()),
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall_sensitivity": recall_score(y, yhat, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "f1": f1_score(y, yhat, zero_division=0),
        "f1_macro": f1_score(y, yhat, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, yhat, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, yhat) if both else float("nan"),
        "mcc": matthews_corrcoef(y, yhat) if both else float("nan"),
        "auroc": roc_auc_score(y, p) if both else float("nan"),
        "auprc": average_precision_score(y, p) if both else float("nan"),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def subject_bootstrap(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% CIs resampling SUBJECTS (not epochs), since epochs within a night are correlated."""
    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in df.groupby("subject")}
    subs = list(groups)
    keys = ["auroc", "auprc", "f1", "recall_sensitivity", "specificity"]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        b = pd.concat([groups[s] for s in rng.choice(subs, size=len(subs), replace=True)])
        m = binary_metrics(b.y.values, b.p.values, b.threshold.values)
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
            for k, v in vals.items()}


def report_head(df: pd.DataFrame, head: str, n_boot: int = 1000) -> dict:
    d = df[df["head"] == head]
    m = binary_metrics(d.y.values, d.p.values, d.threshold.values)
    names = HEADS.get(head, ["0", "1"])
    yhat = (d.p.values >= d.threshold.values).astype(int)
    print(f"\n{'=' * 72}\nHEAD: {head}   (pooled over {d.subject.nunique()} held-out subjects, "
          f"{len(d)} epochs, prevalence {m['prevalence']:.3f})\n{'=' * 72}")
    print(f"Accuracy {m['accuracy']:.3f} | Precision {m['precision']:.3f} | "
          f"Sensitivity {m['recall_sensitivity']:.3f} | Specificity {m['specificity']:.3f}")
    print(f"F1 {m['f1']:.3f} | F1-macro {m['f1_macro']:.3f} | F1-weighted {m['f1_weighted']:.3f} | "
          f"Balanced acc {m['balanced_accuracy']:.3f} | MCC {m['mcc']:.3f}")
    print(f"AUROC {m['auroc']:.3f} | AUPRC {m['auprc']:.3f}  (AUPRC chance = prevalence "
          f"{m['prevalence']:.3f})")
    print(f"\nConfusion matrix            pred {names[0]:>14s}  pred {names[1]:>18s}")
    print(f"  true {names[0]:<20s} TN={m['TN']:<14d}  FP={m['FP']}")
    print(f"  true {names[1]:<20s} FN={m['FN']:<14d}  TP={m['TP']}")
    print("\n" + classification_report(d.y.values.astype(int), yhat, labels=[0, 1],
                                       target_names=names, digits=3, zero_division=0))
    per_subj = []
    for s, g in d.groupby("subject"):
        r = binary_metrics(g.y.values, g.p.values, g.threshold.values)
        per_subj.append({"subject": s, **{k: r[k] for k in
                         ("n", "prevalence", "auroc", "auprc", "f1", "recall_sensitivity",
                          "specificity", "TP", "FP", "TN", "FN")}})
    per_subj = pd.DataFrame(per_subj)
    print("Per-subject (AUROC/AUPRC are NaN when a subject has only one class):")
    print(per_subj.round(3).to_string(index=False))
    if n_boot and d.subject.nunique() > 1:
        m["ci95_subject_bootstrap"] = subject_bootstrap(d, n_boot)
        print("Subject-bootstrap 95% CI:",
              {k: [round(a, 3), round(b, 3)] for k, (a, b) in m["ci95_subject_bootstrap"].items()})
    m["per_subject"] = per_subj.to_dict(orient="records")
    return m


def evaluate_predictions(df: pd.DataFrame, out_dir: Path | None = None, n_boot: int = 1000) -> dict:
    """df columns: subject, head, y, p, threshold (threshold chosen on validation)."""
    results = {h: report_head(df, h, n_boot) for h in df["head"].unique()}
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "test_predictions.csv", index=False)
        (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
        print(f"\nSaved {out_dir/'metrics.json'} and {out_dir/'test_predictions.csv'}")
    return results


# --------------------------------------------------------------------------- #
# Model, training and prediction (torch imported lazily)
# --------------------------------------------------------------------------- #
def baseline_model():
    """Small two-stream 1-D CNN (EEG stream, ECG stream) with two heads.
    A placeholder until the SynthSleepNet encoders + cross-attention are wired in."""
    import torch
    import torch.nn as nn

    def stream():
        return nn.Sequential(
            nn.Conv1d(1, 16, 50, stride=6), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 8), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 8), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            nn.Flatten())

    class TwoStream(nn.Module):
        def __init__(self):
            super().__init__()
            self.eeg, self.ecg = stream(), stream()
            self.trunk = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3))
            self.apnea, self.cardiac = nn.Linear(64, 1), nn.Linear(64, 1)

        def forward(self, x):                      # x: [B, 2, T] (use seq_len=1)
            h = self.trunk(torch.cat([self.eeg(x[:, :1]), self.ecg(x[:, 1:2])], 1))
            return {"apnea": self.apnea(h).squeeze(1), "cardiac": self.cardiac(h).squeeze(1)}

    return TwoStream()


def predict(model, loader, device) -> dict[str, np.ndarray]:
    import torch
    model.eval()
    out = {"apnea_p": [], "apnea_y": [], "cardiac_p": [], "cardiac_y": [], "cardiac_valid": [],
           "record_idx": [], "epoch_idx": []}
    with torch.no_grad():
        for b in loader:
            o = model(b["x"].to(device))
            out["apnea_p"].append(torch.sigmoid(o["apnea"]).cpu().numpy())
            out["cardiac_p"].append(torch.sigmoid(o["cardiac"]).cpu().numpy())
            for k_out, k_in in (("apnea_y", "apnea"), ("cardiac_y", "cardiac_proxy"),
                                ("cardiac_valid", "cardiac_valid"), ("record_idx", "record_idx"),
                                ("epoch_idx", "epoch_idx")):
                out[k_out].append(b[k_in].numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def train_model(model, tr_dl, va_dl, device, epochs: int = 20, lr: float = 1e-3,
                cardiac_pos_weight: float = 1.0, patience: int = 4):
    """Apnea loss is unweighted because the train loader already class-balances
    (adding pos_weight too would double-correct). Early stopping on val AUPRC."""
    import torch
    import torch.nn.functional as F
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    cpw = torch.tensor(cardiac_pos_weight, device=device)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for b in tr_dl:
            x = b["x"].to(device)
            o = model(x)
            loss = F.binary_cross_entropy_with_logits(o["apnea"], b["apnea"].to(device))
            mask = b["cardiac_valid"].to(device)
            if mask.any():
                loss = loss + F.binary_cross_entropy_with_logits(
                    o["cardiac"][mask], b["cardiac_proxy"].to(device)[mask], pos_weight=cpw)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(model, va_dl, device)
        score = (average_precision_score(pv["apnea_y"], pv["apnea_p"])
                 if len(np.unique(pv["apnea_y"])) == 2 else 0.0)
        print(f"    epoch {ep + 1:2d}  val AUPRC(apnea) {score:.3f}")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def run_loso(data_dir, cache_dir, out_dir: Path, model_fn=baseline_model, n_folds: int | None = None,
             epochs: int = 20, batch_size: int = 64, norm: str = "train", cardiac_horizon: int = 0,
             threshold_method: str = "f1", n_boot: int = 1000, num_workers: int = 2):
    import torch
    from slpdb_dataset import loso_splits, make_loaders, subject_of

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, audits = [], []
    for fold, (tr_r, va_r, te_r) in enumerate(loso_splits()):
        if n_folds is not None and fold >= n_folds:
            break
        print(f"\n--- Fold {fold}: test {te_r} | val {va_r} | train {len(tr_r)} records ---")
        tr_dl, va_dl, te_dl, tr_ds = make_loaders(tr_r, va_r, te_r, data_dir, cache_dir,
                                                  batch_size=batch_size, norm=norm,
                                                  cardiac_horizon=cardiac_horizon,
                                                  num_workers=num_workers)
        audits.append({"fold": fold, "test": te_r, "val": va_r, "train": tr_r})
        yc = tr_ds.labels("cardiac_proxy")
        cpw = float((len(yc) - yc.sum()) / max(yc.sum(), 1))
        torch.manual_seed(fold)
        model = train_model(model_fn().to(device), tr_dl, va_dl, device, epochs,
                            cardiac_pos_weight=cpw)

        pv, pt = predict(model, va_dl, device), predict(model, te_dl, device)
        test_ds = te_dl.dataset
        for head, mask_v, mask_t in (("apnea", np.ones_like(pv["apnea_y"], bool),
                                      np.ones_like(pt["apnea_y"], bool)),
                                     ("cardiac", pv["cardiac_valid"], pt["cardiac_valid"])):
            thr = choose_threshold(pv[f"{head}_y"][mask_v], pv[f"{head}_p"][mask_v], threshold_method)
            recs = np.array(test_ds.records)[pt["record_idx"][mask_t]]
            rows.append(pd.DataFrame({
                "fold": fold, "subject": [subject_of(r) for r in recs], "record": recs,
                "epoch_idx": pt["epoch_idx"][mask_t], "head": head,
                "y": pt[f"{head}_y"][mask_t].astype(int), "p": pt[f"{head}_p"][mask_t],
                "threshold": thr}))
            print(f"    {head}: threshold {thr:.3f} chosen on validation subjects {va_r}")

    df = pd.concat(rows, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "folds.json").write_text(json.dumps(audits, indent=2))
    return evaluate_predictions(df, out_dir, n_boot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="slpdb")
    ap.add_argument("--cache_dir", default="slpdb_cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--folds", type=int, default=None, help="run only the first N LOSO folds")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--norm", choices=["train", "record"], default="train")
    ap.add_argument("--cardiac_horizon", type=int, default=0)
    ap.add_argument("--threshold", choices=["f1", "youden"], default="f1")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--predictions", default=None, help="CSV with subject,head,y,p,threshold")
    a = ap.parse_args()
    if a.predictions:
        evaluate_predictions(pd.read_csv(a.predictions), Path(a.out), a.n_boot)
    else:
        run_loso(a.data_dir, a.cache_dir, Path(a.out), n_folds=a.folds, epochs=a.epochs,
                 batch_size=a.batch_size, norm=a.norm, cardiac_horizon=a.cardiac_horizon,
                 threshold_method=a.threshold, n_boot=a.n_boot, num_workers=a.num_workers)
