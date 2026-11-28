#!/usr/bin/env bash
# Linux: looks at this PC and at what setup.sh installed. Installs and changes nothing.
# Run it with:   bash check_pc.sh
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "This folder is not set up yet. Run:  bash setup.sh"
  exit 1
fi
exec .venv/bin/python tools/pc_setup.py --check "$@"
