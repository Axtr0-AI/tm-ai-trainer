#!/usr/bin/env bash
# Linux: links this PC to the AI Training Panel website and keeps it linked while this
# terminal is open. The first time it shows a code to type on the website (Link a PC).
# It connects out to the website; nothing on this PC is opened to the internet.
# Run it with:   bash panel_link.sh        (forget the link:  bash panel_link.sh --unlink)
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "This folder is not set up yet. Run:  bash setup.sh"
  exit 1
fi
exec .venv/bin/python tools/panel_link.py --site https://tm-ai-panel.trainingdesk-dcb272.workers.dev "$@"
