#!/usr/bin/env bash
# Linux: sets this folder up for training. It fetches the folder's own copy of Python (so
# nothing has to be installed with sudo), makes the folder's Python environment (.venv),
# installs the packages the trainer needs into it, and looks at the PC (graphics card,
# cores, TICK). It changes nothing outside this folder.
# Run it with:   bash setup.sh
#
# The Python it fetches is one fixed build, and the file is checked against the fingerprint
# written below before it is unpacked. To use the system's own Python instead:
#   TMRL_SYSTEM_PYTHON=1 bash setup.sh
cd "$(dirname "$0")" || exit 1

PY_VERSION="3.12.16"
PY_FROM="github.com/astral-sh/python-build-standalone"
PY_URL="https://github.com/astral-sh/python-build-standalone/releases/download/20261110/cpython-3.12.16%2B20261110-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
PY_SHA256="6a9e62dad033790aef722dbd370e0ce76ce17b73627ba3ae679f537049350b39"
OWN=".python/python/bin/python3"

fetch_python() {
  mkdir -p .python || return 1
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --silent --show-error --retry 2 -o .python/python.tar.gz "$PY_URL" || return 1
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O .python/python.tar.gz "$PY_URL" || return 1
  else
    echo "Neither curl nor wget is installed."
    return 1
  fi
  if ! echo "$PY_SHA256  .python/python.tar.gz" | sha256sum -c --quiet - >/dev/null 2>&1; then
    echo "The file that arrived is not the one expected (its fingerprint differs), so it was deleted."
    rm -f .python/python.tar.gz
    return 1
  fi
  tar -xzf .python/python.tar.gz -C .python || return 1
  rm -f .python/python.tar.gz
  [ -x "$OWN" ]
}

# "bash setup.sh --python-only" (start.sh uses it) only puts the folder's own Python in
# place: it makes no environment and installs nothing.
if [ "${1:-}" = "--python-only" ]; then
  [ -x "$OWN" ] && exit 0
  if [ -n "${TMRL_SYSTEM_PYTHON:-}" ] || [ "$(uname -m)" != "x86_64" ]; then
    exit 1
  fi
  echo "Fetching this folder's own Python $PY_VERSION (35 MB, from $PY_FROM) ..."
  fetch_python && exit 0
  echo "Python could not be fetched automatically."
  exit 1
fi

# An environment is used again only if its Python starts and has pip. One whose making was
# cut short has no pip, and one in a folder that was moved points to a Python that is no
# longer there: such a .venv is deleted here and made again below.
if [ -e .venv ] || [ -L .venv ]; then
  if ! .venv/bin/python -I -c "import pip" >/dev/null 2>&1; then
    echo "This folder's Python environment (.venv) does not work (its making was cut short, or"
    echo "the folder was moved), so it is made again ..."
    rm -rf .venv
  fi
fi

if [ ! -x .venv/bin/python ]; then
  if [ ! -x "$OWN" ] && [ -z "${TMRL_SYSTEM_PYTHON:-}" ] && [ "$(uname -m)" = "x86_64" ]; then
    echo "Fetching this folder's own Python $PY_VERSION (35 MB, from $PY_FROM) ..."
    if ! fetch_python; then
      echo "Python could not be fetched automatically."
      echo "Looking for a Python that is already on this system ..."
    fi
  fi
  py=""
  if [ -x "$OWN" ] && [ -z "${TMRL_SYSTEM_PYTHON:-}" ]; then
    py="$OWN"
  else
    for candidate in python3.12 python3.13 python3.11 python3; do
      if command -v "$candidate" >/dev/null 2>&1; then
        py="$candidate"
        break
      fi
    done
  fi
  if [ -z "$py" ]; then
    echo "No Python was found on this system either. Check the internet connection and run"
    echo "this file again, or install Python first. On Linux Mint or Ubuntu:"
    echo "  sudo apt install python3 python3-venv python3-tk"
    exit 1
  fi
  echo "Making this folder's own Python environment (.venv) ..."
  if ! "$py" -m venv .venv; then
    rm -rf .venv
    echo
    echo "The environment could not be made. With the system's own Python, Linux Mint and"
    echo "Ubuntu need:  sudo apt install python3-venv python3-tk   Then run this file again."
    exit 1
  fi
fi

exec .venv/bin/python tools/pc_setup.py "$@"
