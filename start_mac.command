#!/bin/bash
# OSA-Cardiac: double-click to install (first time only) and open the app in your browser.
cd "$(dirname "$0")" || exit 1

PY=""
for c in python3.13 python3.12 python3.11 python3.14 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 14) else 1)'; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.11 or newer is needed. Download it from https://www.python.org/downloads/ and run this again."
  read -r -p "Press Enter to close."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "First run: installing OSA-Cardiac (about 5 minutes, needs internet)..."
  "$PY" -m venv .venv && .venv/bin/python -m pip install --upgrade pip -q \
    && .venv/bin/python -m pip install -r requirements.txt \
    || { echo "Installation failed. See the messages above."; read -r -p "Press Enter to close."; exit 1; }
fi

echo "Starting OSA-Cardiac. It opens in your browser; keep this window open while you use it."
.venv/bin/python -m streamlit run app/streamlit_app.py --server.headless false
