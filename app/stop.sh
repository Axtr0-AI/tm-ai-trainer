#!/usr/bin/env bash
# Linux: asks a run to stop safely, without the panel.   bash stop.sh [--run-name NAME]
cd "$(dirname "$0")" || exit 1
exec .venv/bin/python tools/train_forever.py stop "$@"
