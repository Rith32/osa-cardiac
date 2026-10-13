"""
Download raw PSGs and convert each night to the compact cache (data/cache/<dataset>/<record>.npz).

PhysioNet files are pulled from PhysioNet's AWS Open Data mirror, which is much
faster than physionet.org. With --delete_raw the large signal file is removed
after caching (a Challenge 2018 night is ~130 MB raw vs ~1 MB cached), so all
994 nights fit on a laptop.

Examples
--------
  python scripts/prepare_data.py slpdb
  python scripts/prepare_data.py challenge2018 --n 50              # first 50 nights
  python scripts/prepare_data.py challenge2018 --n 994 --delete_raw
  python scripts/prepare_data.py cardiac                         # arrhythmia + heart-disease databases
  python scripts/prepare_data.py nsrr --raw_dir data/raw/shhs --cohort shhs   # after NSRR access
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac import datasets as D  # noqa: E402

MIRROR = "https://physionet-open.s3.amazonaws.com"


def fetch(url: str, dest: Path, retries: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # curl uses the system certificate store (python.org builds often lack one)
    subprocess.run(["curl", "-sSfL", "--retry", str(retries), "-o", str(tmp), url], check=True)
    tmp.rename(dest)


def prepare_challenge2018(raw: Path, cache: Path, n: int, delete_raw: bool, shard: str = "0/1") -> None:
    base = f"{MIRROR}/challenge-2018/1.0.0"
    rec_list = raw / "RECORDS"
    fetch(f"{base}/RECORDS", rec_list)
    records = [l.split("/")[1] for l in rec_list.read_text().split() if l.startswith("training/")]
    k, m = map(int, shard.split("/"))                  # run several workers: --shard 0/3, 1/3, 2/3
    for i, r in list(enumerate(records[:n]))[k::m]:
        out = D.cache_path(cache, "challenge2018", r)
        if out.exists() and D.ecg_path(out).exists():
            continue
        t0 = time.time()
        d = raw / "training" / r
        try:
            for ext in ("hea", "arousal", "mat"):
                fetch(f"{base}/training/{r}/{r}.{ext}", d / f"{r}.{ext}")
            D.load_challenge2018(raw, r).save(out)
            if delete_raw:
                (d / f"{r}.mat").unlink(missing_ok=True)
            print(f"[{i + 1}/{min(n, len(records))}] {r} cached in {time.time() - t0:.0f}s", flush=True)
        except Exception:
            print(f"[{i + 1}] {r} FAILED\n{traceback.format_exc()}", flush=True)


def prepare_slpdb(raw: Path, cache: Path, beats: str) -> None:
    base = f"{MIRROR}/slpdb/1.0.0"
    for r in D.SLPDB_RECORDS:
        out = D.cache_path(cache, "slpdb" if beats == "reference" else "slpdb_detector", r)
        if out.exists() and D.ecg_path(out).exists():
            continue
        for ext in ("hea", "dat", "st", "ecg"):
            fetch(f"{base}/{r}.{ext}", raw / f"{r}.{ext}")
        n = D.load_slpdb(raw, r, beats=beats)
        if beats != "reference":
            n.dataset = "slpdb_detector"
        n.save(out)
        print(f"{r} cached ({len(n.ev_onset)} event episodes)", flush=True)


# PhysioNet cardiac databases: which files each one needs (annotations only where possible)
CARDIAC_DBS = {
    "mitdb": ("1.0.0", ["hea", "dat", "atr"]),      # beat-labelled arrhythmia ECG (training)
    "incartdb": ("1.0.0", ["hea", "dat", "atr"]),   # beat-labelled 12-lead ECG (external test)
    "afdb": ("1.0.0", ["hea", "atr", "qrs"]),       # atrial fibrillation rhythm labels + beats
    "nsrdb": ("1.0.0", ["hea", "atr"]),             # healthy, 24 h
    "nsr2db": ("1.0.0", ["hea", "ecg"]),            # healthy, 24 h RR
    "chfdb": ("1.0.0", ["hea", "ecg"]),             # severe heart failure, 20 h
    "chf2db": ("1.0.0", ["hea", "ecg"]),            # heart failure NYHA I-III, 24 h RR
    "sddb": ("1.0.0", ["hea", "ari", "atr"]),       # Holter of patients who had sudden cardiac death
}


def prepare_cardiac(raw_root: Path, which: list[str]) -> None:
    for db in which:
        ver, exts = CARDIAC_DBS[db]
        base = f"{MIRROR}/{db}/{ver}"
        d = raw_root / db
        fetch(f"{base}/RECORDS", d / "RECORDS")
        recs = (d / "RECORDS").read_text().split()
        for r in recs:
            for ext in exts:
                try:
                    fetch(f"{base}/{r}.{ext}", d / f"{r}.{ext}")
                except subprocess.CalledProcessError:
                    print(f"  {db}/{r}.{ext} not available", flush=True)
        print(f"{db}: {len(recs)} records", flush=True)


def prepare_nsrr(raw: Path, cache: Path, cohort: str, delete_raw: bool) -> None:
    pairs = D.nsrr_pairs(raw)
    print(f"Found {len(pairs)} EDF/XML pairs under {raw}")
    for i, (edf, xml) in enumerate(pairs):
        out = D.cache_path(cache, cohort, edf.stem)
        if out.exists() and D.ecg_path(out).exists():
            continue
        try:
            D.load_nsrr(edf, xml, cohort).save(out)
            if delete_raw:
                edf.unlink()
            print(f"[{i + 1}/{len(pairs)}] {edf.stem} cached", flush=True)
        except Exception:
            print(f"[{i + 1}] {edf.stem} FAILED\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["challenge2018", "slpdb", "nsrr", "cardiac"])
    ap.add_argument("--dbs", nargs="+", default=list(CARDIAC_DBS), help="cardiac: which databases")
    ap.add_argument("--raw_dir", default=None, help="default: data/raw/<dataset>")
    ap.add_argument("--cache_dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--n", type=int, default=100, help="challenge2018: number of nights")
    ap.add_argument("--delete_raw", action="store_true")
    ap.add_argument("--shard", default="0/1", help="challenge2018: worker k of m, e.g. 1/3")
    ap.add_argument("--beats", choices=["reference", "detector"], default="reference",
                    help="slpdb: use annotated beats or our QRS detector")
    ap.add_argument("--cohort", default="shhs", help="nsrr: cohort name used for the cache folder")
    a = ap.parse_args()
    raw = Path(a.raw_dir or ROOT / "data" / "raw" / a.dataset)
    cache = Path(a.cache_dir)
    if a.dataset == "cardiac":
        prepare_cardiac(Path(a.raw_dir or ROOT / "data" / "raw"), a.dbs)
    elif a.dataset == "challenge2018":
        prepare_challenge2018(raw, cache, a.n, a.delete_raw, a.shard)
    elif a.dataset == "slpdb":
        prepare_slpdb(raw, cache, a.beats)
    else:
        prepare_nsrr(raw, cache, a.cohort, a.delete_raw)
