#!/usr/bin/env bash
# Runs the automated tests (no YOLO models needed; a colour-based stand-in detector is used).
# The browser checks (tests/ui_*.py) need a running app and Playwright; see README > Testing.
cd "$(dirname "$0")"
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -m pytest tests "$@"
