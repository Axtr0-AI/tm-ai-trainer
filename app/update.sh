#!/usr/bin/env bash
# Linux: looks for a new version of the trainer and, after asking, downloads it, checks it
# and puts it in place. Your runs, your maps and this PC's setup are kept; the old code is
# kept as a backup in the folder .update. Stop training first.
#   bash update.sh            look, and update after asking
#   bash update.sh check      only look; changes nothing
#   bash update.sh rollback   put the version from before the last update back
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "This folder is not set up yet. Run:  bash setup.sh"
  exit 1
fi
exec .venv/bin/python tools/update.py "$@"
