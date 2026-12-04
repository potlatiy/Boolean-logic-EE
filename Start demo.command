#!/bin/zsh
# Double-click this file in Finder to start the Boolean spam bot demo.
# It opens in your browser; close this window (or press Ctrl+C) to stop it.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up Python packages (about a minute)..."
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt || exit 1
fi
exec .venv/bin/python app.py
