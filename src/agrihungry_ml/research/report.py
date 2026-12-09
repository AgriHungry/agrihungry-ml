"""Reproduction check against the single-test-year table of ``docs/scrum115-boosting-candidate.md``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agrihungry_ml.research import core, folds, panel, runner
from agrihungry_ml.research.search import BASE_LGBM

# (n, persistence MAE/WAPE %, mean reversion MAE/WAPE %, boosting MAE/WAPE %) - boosting-candidate
# doc section 5.1 (14 regions, lag 1, test 2025-11-30..2026-11-29, common rows of six models)
EXPECTED = {
    ("apple", 1): (2699, (1045, 3.98), (1177, 4.48), (1045, 3.98)),
    ("apple", 7): (2581, (2037, 7.73), (1981, 7.52), (1980, 7.51)),
    ("apple", 14): (2436, (2316, 8.72), (2237, 8.43), (2183, 8.22)),
    ("apple", 28): (2187, (2778, 10.29), (2481, 9.19), (2531, 9.38)),
    ("onion", 1): (3319, (109, 5.65), (127, 6.54), (109, 5.65)),
    ("onion", 7): (3265, (217, 11.20), (216, 11.19), (216, 11.15)),
    ("onion", 14): (3194, (269, 13.94), (251, 12.99), (262, 13.58)),
    ("onion", 28): (3069, (303, 15.71), (278, 14.40), (282, 14.58)),
}


def reproduce(snapshot: Path, out: Path) -> int:
    """Run the legacy configuration as one fold of the new framework and compare every cell.
    This reads the full panel (including the later part of the test year), so it is a
    verification of the framework only and never feeds model selection."""
    pnl = panel.load_panel(snapshot, None)
    pp = core.PreparedPanel(pnl, exact=True)
    run = runner.Run(pp, out / "repro")
    fold = folds.legacy_fold()
    ftab, tasks = run.table(fold)
    base = run.baselines(fold)
    pred = run.tabular("repro", "base", core.Spec(), BASE_LGBM, [fold])[0]
    common = np.ones(len(tasks), bool)
    for v in base.values():
        common &= ~np.isnan(v)
    rows, ok = [], True
    for (item, h), (n, p_ref, mr_ref, b_ref) in EXPECTED.items():
        m = common & (ftab.item == pnl.item_names.index(item)) & (ftab.h == h)
        a = ftab.actual[m]

        def cell(x, a=a, m=m):
            e = np.abs(x[m] - a)
            return round(float(e.mean())), round(float(e.sum() / a.sum() * 100), 2)

        got = (int(m.sum()), cell(base["persistence"]), cell(base["mean_reversion"]), cell(pred))
        match = got == (n, p_ref, mr_ref, b_ref)
        ok &= match
        rows.append(
            {
                "item": item,
                "h": h,
                "expected": [n, p_ref, mr_ref, b_ref],
                "got": got,
                "match": match,
            }
        )
    runner.write_json(out / "repro.json", {"all_match": ok, "cells": rows})
    for r in rows:
        print(
            ("OK  " if r["match"] else "DIFF"),
            r["item"],
            r["h"],
            r["got"],
            "" if r["match"] else r["expected"],
        )
    print("reproduction:", "ALL CELLS MATCH" if ok else "MISMATCH")
    return 0 if ok else 1
