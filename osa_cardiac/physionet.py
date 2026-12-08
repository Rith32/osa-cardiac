"""Download any open PhysioNet database (signals + annotations) from PhysioNet's AWS mirror."""
from __future__ import annotations

import subprocess
from pathlib import Path

MIRROR = "https://physionet-open.s3.amazonaws.com"
SIGNAL_EXTS = ("hea", "dat", "mat")
ANNOT_EXTS = ("atr", "ecg", "ari", "qrs", "st", "apn")
# databases our models were trained on: validating on them overstates performance
TRAINING_DBS = {"mitdb": "BeatNet + AFNet training (DS1 records) - not an independent test",
                "afdb": "AFNet training - not an independent test",
                "nsrdb": "heart-risk model training", "nsr2db": "heart-risk model training",
                "chfdb": "heart-risk model training", "chf2db": "heart-risk model training",
                "sddb": "heart-risk model training", "challenge-2018": "apnea model training"}


def _get(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        # curl uses the system certificate store (python.org builds on macOS often lack one)
        ok = subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(tmp), url],
                            capture_output=True).returncode == 0
    except FileNotFoundError:                          # no curl on this computer: use Python
        import urllib.error
        import urllib.request
        try:
            urllib.request.urlretrieve(url, tmp)
            ok = True
        except (urllib.error.URLError, OSError):
            ok = False
    if not ok:
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(dest)
    return True


def list_records(db: str, version: str, dest: Path) -> list[str]:
    tmp = Path(dest) / "RECORDS"
    if not _get(f"{MIRROR}/{db}/{version}/RECORDS", tmp):
        raise ValueError(f"Could not find {db} version {version} on PhysioNet's open mirror. "
                         "Check the name and version on its physionet.org/content/<name>/ page "
                         "(credentialed databases are not on the open mirror).")
    return [l.strip() for l in tmp.read_text().split() if l.strip()]


def download(db: str, dest_root: str | Path, version: str = "1.0.0", max_records: int | None = None,
             progress=None) -> Path:
    dest = Path(dest_root) / db
    recs = list_records(db, version, dest)[:max_records]
    for k, r in enumerate(recs):
        for ext in SIGNAL_EXTS + ANNOT_EXTS:
            _get(f"{MIRROR}/{db}/{version}/{r}.{ext}", dest / f"{r}.{ext}")
        if progress:
            progress((k + 1) / len(recs), r)
    return dest
