"""
Analyze one or more nights with every model at once.

  python scripts/analyze.py tr03-0005
  python scripts/analyze.py tr03-0005 slp04 --json reports/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osa_cardiac.pipeline import OSACardiacModel  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--json", default=None, help="folder to save one JSON report per record")
    a = ap.parse_args()
    model = OSACardiacModel()
    for rec in a.records:
        r = model.analyze_record(rec)
        print(r["text"], "\n")
        if a.json:
            Path(a.json).mkdir(parents=True, exist_ok=True)
            (Path(a.json) / f"{r['record']}.json").write_text(json.dumps(r, indent=2, default=float))
