#!/usr/bin/env bash
set -euo pipefail

# For an AMD graphics card, which PyTorch reaches from inside WSL (ROCm), not from Windows.
# ROCm 7.2.1 + ROCDXG 1.2.0 requires explicit DXG discovery. Keep this scoped to
# learner/diagnostic processes instead of changing the account's global environment.
# The Python environment with AMD's PyTorch build: $TMRL_WSL_VENV, or ~/venvs/tmrl-rocm721.
venv="${TMRL_WSL_VENV:-${HOME}/venvs/tmrl-rocm721}"
export HSA_ENABLE_DXG_DETECTION=1
export PATH="/opt/rocm/bin:${venv}/bin:${PATH}"
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if (( $# == 0 )); then
  echo "usage: $0 COMMAND [ARG ...]" >&2
  exit 2
fi

exec "$@"
