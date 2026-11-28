#!/usr/bin/env bash
# Linux: opens the control panel. Leave this terminal open while the panel is in use.
# Run it with:   bash control_panel.sh
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "This folder is not set up yet. Run:  bash setup.sh"
  exit 1
fi
exec .venv/bin/python tools/forever_control_panel.py "$@"
