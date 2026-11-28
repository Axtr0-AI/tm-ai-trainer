#!/usr/bin/env bash
# Linux: the front door. Opens the AI Trainer window (tools/starter.py). From that window
# the folder is set up, TICK and the control panel are started, and the trainer is updated.
# Run it with:   bash start.sh
#
# The first time, this file gets the folder's own Python: "setup.sh --python-only" fetches
# one fixed build and checks it against its fingerprint before unpacking it. Nothing else is
# installed until "Set up this PC" is clicked in the window. Later starts open the window
# straight away, and the terminal is free again at once.
cd "$(dirname "$0")" || exit 1

OWN=".python/python/bin/python3"

wait_for_key() {
  # Only when a person is there to press one.
  if [ -t 0 ]; then
    read -r -n 1 -s -p "Press a key to close." || true
    echo
  fi
}

py=""
if [ -x "$OWN" ]; then
  py="$OWN"
elif [ -x .venv/bin/python ]; then
  # A folder that was set up with the system's Python has no .python, but an environment.
  py=".venv/bin/python"
else
  echo "AI Trainer: first start in this folder."
  bash setup.sh --python-only
  if [ -x "$OWN" ]; then
    py="$OWN"
  fi
fi

if [ -z "$py" ]; then
  echo
  echo "This folder's own Python is not there, so the AI Trainer window cannot open."
  echo "Check the internet connection and run this file again."
  echo "Or run   bash setup.sh   once: it can use the system's own Python."
  wait_for_key
  exit 1
fi

if ! "$py" -c "import tkinter" >/dev/null 2>&1; then
  echo
  echo "This Python has no window toolkit (Tk), so the AI Trainer window cannot open."
  echo "On Linux Mint or Ubuntu:  sudo apt install python3-tk   Then run this file again."
  wait_for_key
  exit 1
fi

# On its own, so that closing the terminal does not close the window.
if command -v setsid >/dev/null 2>&1; then
  setsid "$py" tools/starter.py "$@" >/dev/null 2>&1 < /dev/null &
else
  nohup "$py" tools/starter.py "$@" >/dev/null 2>&1 < /dev/null &
fi
exit 0
