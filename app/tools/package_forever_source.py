#!/usr/bin/env python3
"""Package a forever run's champion as the --source checkpoint for a new forever run.

The output uses the {"learner": ..., "replay": ...} layout that ForeverTrainer.seed_from_source
reads: the champion's actor, critics and entropy temperature, plus the run's replay. The
champion's actor weights are copied unchanged, so a new run's comparator drives exactly like
the old champion. --alpha-multiplier scales the entropy temperature, which a fixed_source_v1
config then keeps for the whole run. Prints the SHA-256 to pass as --source-sha256.

    python tools/package_forever_source.py --run-name v2 --alpha-multiplier 4 \
        --out runs/forever/sources/v2-champion-alpha4x.pt
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from typing import Any

import torch

from tmrl_speedrun.forever_training import REPLAY_FILE, STATE_FILE, TRAINER_KIND, sha256_file
from tmrl_speedrun.safe_load import load_state

RUNS_ROOT = PROJECT_ROOT / "runs" / "forever"


def package_champion(
    root: Path, out: Path, *, alpha_multiplier: float = 1.0
) -> dict[str, Any]:
    """Write the champion of the run in ``root`` to ``out``; returns what was packaged."""

    if not math.isfinite(alpha_multiplier) or alpha_multiplier <= 0:
        raise SystemExit("--alpha-multiplier must be finite and positive")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    state_path, replay_path = root / STATE_FILE, root / REPLAY_FILE
    state = load_state(state_path)
    if not isinstance(state, dict) or state.get("kind") != TRAINER_KIND:
        raise SystemExit(f"{state_path} is not a forever-trainer state")
    learner = copy.deepcopy(state["champion"]["learner"])
    alpha_before = float(learner["log_alpha"].exp())
    with torch.no_grad():
        learner["log_alpha"] = learner["log_alpha"] + math.log(alpha_multiplier)
    alpha_after = float(learner["log_alpha"].exp())
    replay = load_state(replay_path)

    record = {key: value for key, value in state["champion"]["record"].items() if key != "evidence"}
    payload = {
        "learner": learner,
        "replay": replay,
        "packaged_from": {
            "run_name": root.name,
            "trainer_state_sha256": sha256_file(state_path),
            "replay_sha256": sha256_file(replay_path),
            "champion_record": record,
            "champion_mean_ms": (state.get("last_eval") or {}).get("champion_mean_ms"),
            "alpha_multiplier": alpha_multiplier,
            "entropy_alpha_before": alpha_before,
            "entropy_alpha_after": alpha_after,
            "packaged_at_utc": datetime.now(UTC).isoformat(),
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, out)
    return {
        "record": record,
        "alpha_before": alpha_before,
        "alpha_after": alpha_after,
        "replay_rows": int(replay["size"]),
        "sha256": sha256_file(out),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-name", required=True, help="folder under runs/forever")
    parser.add_argument("--out", required=True, help="new checkpoint path (never overwritten)")
    parser.add_argument("--alpha-multiplier", type=float, default=1.0)
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    packaged = package_champion(
        RUNS_ROOT / args.run_name, out, alpha_multiplier=args.alpha_multiplier
    )
    record = packaged["record"]
    print(f"Champion of run '{args.run_name}' ({record.get('origin')}, "
          f"promoted {record.get('promoted_at_utc')})")
    print(f"Entropy alpha {packaged['alpha_before']:.4g} -> {packaged['alpha_after']:.4g}; "
          f"replay rows {packaged['replay_rows']}")
    print(f"Wrote {out}")
    print(f"SHA-256 {packaged['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
