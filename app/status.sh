#!/usr/bin/env bash
# Linux: shows a run's state without the panel.   bash status.sh [--run-name NAME]
cd "$(dirname "$0")" || exit 1
exec .venv/bin/python tools/train_forever.py status "$@"
