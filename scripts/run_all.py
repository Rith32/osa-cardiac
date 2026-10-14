"""
Rebuild everything from scratch with one command: download data, train every model,
run every analysis.

  python scripts/run_all.py              # full study (~3-4 h on a laptop, ~10 GB disk)
  python scripts/run_all.py --quick      # 60 sleep studies, ~30 min, for a test run
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def step(title, *args):
    print(f"\n=== {title} ===", flush=True)
    t = time.time()
    subprocess.run([PY, *args], cwd=ROOT, check=True)
    print(f"--- done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    n = "60" if a.quick else "994"

    step("1/8 download sleep studies (Challenge 2018)", "-c", f"""
import subprocess, sys
procs = [subprocess.Popen([sys.executable, 'scripts/prepare_data.py', 'challenge2018', '--n', '{n}',
          '--delete_raw', '--shard', f'{{k}}/{a.workers}']) for k in range({a.workers})]
sys.exit(max(p.wait() for p in procs))""")
    step("2/8 download SLPDB (second sleep dataset)", "scripts/prepare_data.py", "slpdb")
    step("3/8 download heart databases", "scripts/prepare_data.py", "cardiac")
    step("4/8 train arrhythmia networks (BeatNet, AFNet)", "scripts/train_arrhythmia.py")
    step("5/8 train heart-disease rhythm model", "scripts/train_heart_risk.py")
    step("6/8 label heartbeats in every sleep study", "scripts/annotate_arrhythmias.py")
    step("7/8 train apnea models + external test", "scripts/train_model.py", "--model", "logreg")
    subprocess.run([PY, "scripts/external_test.py", "--dataset", "slpdb"], cwd=ROOT, check=True)
    step("8/8 apnea -> arrhythmia -> heart-risk study", "scripts/run_cardiac_study.py")
    print("\nResults: results/cardiac_challenge2018/summary.md  |  analyze a night: "
          "python scripts/analyze.py <record>")
