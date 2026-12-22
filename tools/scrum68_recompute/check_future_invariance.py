"""Real-sample future-invariance check for the SCRUM-68 baseline backtest.

Unlike ``check_baseline_comparison.py`` this imports ``agrihungry_ml`` (run it with
``uv run python``): it exercises the *project code* rather than re-deriving its rules.

For several cut dates D inside the validation year it runs ``run_backtest(test_end=D)``
on (a) the sample as is, (b) a copy whose rows dated after D are scaled x50 and (c) a copy
whose rows dated after D are removed. Every task then has target <= D, so its history
cutoff and its fit labels are < D; any difference in the result would mean the code
read an observation dated after D. Expected: all results identical (exit 0).

Scope: invariance of the backtest result to changes of observations/rows dated after the
chosen validation end D. It does not prove every individual forecast origin's as-of boundary,
nor the real source publication/revision history. Exit 1: a result differs; exit 2: invalid
input (non-ISO date, cut outside the validation period, empty ``--cuts``, or a cut with no
validation task or no valid row after it, where the comparison would be vacuous).

Read-only: the sample is only read; nothing is written. Needs the approved sample ZIP,
unpacked to a folder outside the repository (see README). No network.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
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


class CheckError(ValueError):
    """Input that would make the check vacuous or ill-defined (exit 2, not 0/1)."""


def _parse_day(text: str, label: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise CheckError(f"{label} is not an ISO date (YYYY-MM-DD): {text!r}") from exc


def _mutable_rows_after(rows: list[dict[str, str]], cut: str) -> int:
    """Rows dated after ``cut`` that the scale variant really changes (VALID, positive price)."""
    return sum(
        1
        for r in rows
        if r["obs_date"] > cut
        and r.get("price_status") == "VALID"
        and r["price_krw"].isdigit()
        and int(r["price_krw"]) > 0
    )


def _parse_cuts(raw: list[str], train_end: date) -> list[str]:
    if not raw:
        raise CheckError("--cuts needs at least one date (0 checks would be a vacuous pass)")
    first, last = train_end + timedelta(days=1), bt.DEFAULT_TEST_END
    cuts: list[str] = []
    for text in raw:
        day = _parse_day(text, "--cuts")
        if not first <= day <= last:
            raise CheckError(f"cut {text} is outside the validation period {first}..{last}")
        cuts.append(day.isoformat())
    return cuts


def run(args: argparse.Namespace) -> int:
    train_end = _parse_day(args.train_end, "--train-end")
    cuts = _parse_cuts(args.cuts, train_end)
    snap = bt.load_snapshot(args.snapshot_dir)
    bad = checked = 0
    for lag in bt.DEFAULT_LAGS:
        for cut in cuts:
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
            n_changed = _mutable_rows_after(snap.rows, cut)
            tasks = json.loads(runs["clean"])["test_tasks"]
            if tasks <= 0:
                raise CheckError(f"lag={lag} cut={cut}: no validation task, comparison is vacuous")
            if n_changed <= 0:
                raise CheckError(
                    f"lag={lag} cut={cut}: no valid row after the cut to alter, "
                    "comparison is vacuous"
                )
            same = runs["clean"] == runs["scale"] == runs["drop"]
            print(f"lag={lag} cut={cut} tasks={tasks} rows_after_cut={n_changed} identical={same}")
            bad += not same
            checked += 1
    if bad:
        print(f"FAIL: {bad} of {checked} comparisons differ")
        return 1
    print(f"OK: {checked} comparisons; no result depends on observations after the cut")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot-dir", required=True, type=Path)
    ap.add_argument("--cuts", nargs="+", default=list(DEFAULT_CUTS))
    ap.add_argument("--train-end", default="2025-11-29")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except CheckError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
