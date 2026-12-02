"""Real-sample future-invariance check for the SCRUM-68 baseline backtest.

Unlike ``check_baseline_comparison.py`` this imports ``agrihungry_ml`` (run it with
``uv run python``): it exercises the *project code* rather than re-deriving its rules.

For several cut dates D inside the validation year it runs ``run_backtest(test_end=D)``
on (a) the sample as is, (b) a copy whose rows dated after D are scaled x50 and (c) a copy
whose rows dated after D are removed. Every task then has target <= D, so its history
cutoff and its fit labels are < D; any difference in the result would mean the code
read an observation dated after D. Expected: all results identical (exit 0).

Read-only: the sample is only read; nothing is written. Needs the approved sample ZIP,
unpacked to a folder outside the repository (see README). No network.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from agrihungry_ml.models import backtest as bt
from agrihungry_ml.preprocessing.region_daily import aggregate

HORIZONS = (1, 7, 14, 28)
DEFAULT_CUTS = ("2026-02-28", "2026-05-31", "2026-08-31", "2026-10-31")


def _variant(rows: list[dict[str, str]], cut: str, mode: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for r in rows:
        if r["obs_date"] > cut:
            if mode == "drop":
                continue
            if r["price_krw"].isdigit():
                r = {**r, "price_krw": str(int(r["price_krw"]) * 50)}
        out.append(r)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot-dir", required=True, type=Path)
    ap.add_argument("--cuts", nargs="*", default=list(DEFAULT_CUTS))
    ap.add_argument("--train-end", default="2025-11-29")
    args = ap.parse_args(argv)

    snap = bt.load_snapshot(args.snapshot_dir)
    train_end = date.fromisoformat(args.train_end)
    bad = 0
    for lag in bt.DEFAULT_LAGS:
        for cut in args.cuts:
            kw = {
                "train_end": train_end,
                "test_end": date.fromisoformat(cut),
                "horizons": HORIZONS,
                "lag": lag,
            }
            runs = {
                m: json.dumps(
                    bt.run_backtest(aggregate(_variant(snap.rows, cut, m)), **kw), sort_keys=True
                )
                for m in ("clean", "scale", "drop")
            }
            n_changed = sum(1 for r in snap.rows if r["obs_date"] > cut)
            same = runs["clean"] == runs["scale"] == runs["drop"]
            tasks = json.loads(runs["clean"])["test_tasks"]
            print(f"lag={lag} cut={cut} tasks={tasks} rows_after_cut={n_changed} identical={same}")
            bad += not same
    print("OK: no result depends on observations after the cut" if not bad else f"FAIL: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
