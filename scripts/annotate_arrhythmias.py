"""
Run BeatNet + AFNet + pause/bradycardia rules over every cached night that has an ECG file
-> data/cache/<dataset>_arrhythmia/<record>.npz

  python scripts/annotate_arrhythmias.py --dataset challenge2018
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import arrhythmia as A, datasets as D  # noqa: E402


def load_nets(models_dir: Path):
    dev = A.device()
    bn, af = A.build_beatnet(), A.build_afnet()
    bn.load_state_dict(torch.load(models_dir / "beatnet.pt", map_location="cpu"))
    af.load_state_dict(torch.load(models_dir / "afnet.pt", map_location="cpu"))
    return bn.to(dev).eval(), af.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="challenge2018")
    ap.add_argument("--cache_dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    bn, af = load_nets(ROOT / "models")
    out_dir = Path(a.cache_dir) / f"{a.dataset}_arrhythmia"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [p for p in D.night_files(Path(a.cache_dir), a.dataset) if D.ecg_path(p).exists()]
    for i, p in enumerate(files):
        out = out_dir / p.name
        if out.exists() and not a.overwrite:
            continue
        n = D.Night.load(p)
        ann = A.annotate_night(D.load_ecg(p), n.beats, bn, af)
        np.savez_compressed(out, **ann)
        c = ann["beat_cls"]
        if i % 25 == 0:
            print(f"[{i + 1}/{len(files)}] {n.record}: {len(c)} beats, V {int((c == 2).sum())}, "
                  f"S {int((c == 1).sum())}, AF windows {int((ann['af_p'].astype(float) >= .5).sum())}",
                  flush=True)


if __name__ == "__main__":
    main()
