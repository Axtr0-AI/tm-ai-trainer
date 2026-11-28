"""What an explore track's league did, from the records in its folder (file reading only).

usage: explore_summary.py tracks/<id>

Prints every time the trail moved (a checkpoint more, or a finished lap), how the ways
beyond it grew minute by minute, and how the recorded races ended.
"""

from __future__ import annotations

import collections
import datetime
import glob
import json
import sys
from pathlib import Path


def rows_of(path: Path) -> list[dict]:
    found = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                found.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return found


def clock(unix_s: float) -> str:
    return datetime.datetime.fromtimestamp(unix_s).strftime("%H:%M:%S")


def main() -> int:
    folder = Path(sys.argv[1])
    print("--- the trail (every time it moved: time, version, checkpoints, metres of line)")
    for row in rows_of(folder / "trail-log.jsonl")[-40:]:
        worth = row.get("worth", {})
        done = f"FINISHED {worth['finish_ms'] / 1000:.3f} s" if worth.get("finished") else ""
        print(
            f"{clock(row.get('unix_s', 0))} v{row['version']}"
            f" checkpoints {worth.get('checkpoints')}"
            f" line {row.get('length_m', 0):.0f} m {done}"
        )
    ways = rows_of(folder / "ways-log.jsonl")
    print(f"--- the ways beyond the trail: {len(ways)} filings")
    if ways:
        minutes: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
        for row in ways:
            minutes[(int(row["unix_s"] // 60), int(row["level"]))].append(row)
        print(" time   checkpoints  patches  filings  new  quicker  furthest new ground (x, y, z)")
        shown = sorted(minutes)
        if len(shown) > 70:
            shown = shown[:10] + shown[-60:]
        for key in shown:
            rows = minutes[key]
            last = rows[-1]
            print(
                f"{clock(key[0] * 60)[:5]}  {key[1]:11d}  {max(r['cells'] for r in rows):7d}"
                f"  {len(rows):7d}  {sum(r['new'] for r in rows):3d}  "
                f"{sum(r['quicker'] for r in rows):7d}  {last.get('far')}"
            )
    races = []
    for name in sorted(glob.glob(str(folder / "races" / "*.jsonl"))):
        races.extend(rows_of(Path(name)))
    print(f"--- races kept for the record: {len(races)}; lines kept: "
          f"{len(glob.glob(str(folder / 'lines' / '*.csv')))}")
    if races:
        races.sort(key=lambda row: row["t"])
        start = races[0]["t"]
        buckets: dict[int, list[dict]] = collections.defaultdict(list)
        for row in races:
            buckets[int((row["t"] - start) // 300)].append(row)
        print(" min    n  by checkpoints taken   on a way  pointer  missed  stuck  time up"
              "  fell  filed  median end (x, z)")
        for bucket in sorted(buckets):
            rows = buckets[bucket]
            taken = collections.Counter(int(row["cps"]) for row in rows)
            how = collections.Counter(row.get("how") or row.get("reason") for row in rows)
            xs = sorted(row["end"][0] for row in rows)
            zs = sorted(row["end"][2] for row in rows)
            print(
                f"{bucket * 5:4d} {len(rows):4d}  {dict(sorted(taken.items()))!s:22s}"
                f" {sum(1 for row in rows if row.get('way')):8d}"
                f" {sum(1 for row in rows if row.get('pointer')):8d}"
                f" {how.get('missed', 0):7d} {how.get('stuck', 0):6d} {how.get('time_up', 0):8d}"
                f" {how.get('fell_past', 0) + how.get('fell_below', 0):5d}"
                f" {sum(1 for row in rows if row.get('filed')):6d}"
                f"  {xs[len(xs) // 2]:.0f}, {zs[len(zs) // 2]:.0f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
