#!/usr/bin/env bash
# The front door of the AI Trainer on Linux. Everything else is in the app folder.
cd "$(dirname "$0")/app" || exit 1
exec bash start.sh "$@"
