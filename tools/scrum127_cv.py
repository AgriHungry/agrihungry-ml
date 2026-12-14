"""SCRUM-127: seasonal-change feature, forecast shrinkage and interval calibration.

    uv run python tools/scrum127_cv.py samples --snapshot <frozen snapshot> --out <dir>
    uv run python tools/scrum127_cv.py folds   --snapshot ... --out ... [--folds F1,F2]
    uv run python tools/scrum127_cv.py step1   --snapshot ... --out ...

The harness of SCRUM-125: 9 folds ending 2026-05-31 (the sealed window is never loaded), the
research test tasks, operational feature and model code with the ``lgbm-price-v1`` settings.
Choices are made on F1-F6 and only confirmed on F7-F9. The rules were fixed before scoring, see
docs/scrum127-forecast-improvements.md. Outputs are git-ignored; only aggregate scores are
printed.
"""

# The helpers inside the fold loop are used only within the iteration that defines them.
# ruff: noqa: B023

from __future__ import annotations

import argparse
from datetime import timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np

from agrihungry_ml.models import boosting as bo
from agrihungry_ml.models import seasonal_change as sc
from agrihungry_ml.models import service_models as sm
from agrihungry_ml.preprocessing.region_daily import STATUS_TRADED, DailyAggregate, SeriesKey
from agrihungry_ml.research import evalr
from agrihungry_ml.research import folds as fo
from agrihungry_ml.research import panel as pn
from agrihungry_ml.research.core import PreparedPanel
from agrihungry_ml.research.runner import Run, write_json

KINDS = ("point", "q_low", "q_high")
VARIANTS = {"base": (), "seas": sc.SEASONAL_FEATURES}
SELECT = ("F1", "F2", "F3", "F4", "F5", "F6")
CONFIRM = ("F7", "F8", "F9")
N_BASE = len(bo.FEATURE_NAMES)


def load(snapshot: Path):
    panel = pn.load_panel(snapshot, max_date=fo.SEARCH_END)
    points = []
    for s in range(len(panel.region)):
        days = np.flatnonzero(~np.isnan(panel.price[s]))
        points.append([(panel.day(int(t)), float(panel.price[s, t])) for t in days])
    return panel, points


def samples(args) -> None:
    """Price and seasonal features of every observed target, cached."""
    panel, points = load(args.snapshot)
    keys, series = [], {}
    for s, pts in enumerate(points):
        item = panel.item_names[panel.item[s]]
        key = SeriesKey(item, str(panel.region[s]), "0", item, "0", "0", "u")
        keys.append(key)
        series[key] = [
            DailyAggregate(key, d, Fraction(p), STATUS_TRADED, 1, 0, 0, ()) for d, p in pts
        ]
    ctx = bo.FeatureContext.build(series)
    seasonal = sc.SeasonalChange(ctx)
    index, rows, labels = [], [], []
    for s, pts in enumerate(points):
        for h in sm.HORIZONS:
            for target, actual in pts:
                cutoff = target - timedelta(days=h + 1)
                built = bo.build_features(ctx, keys[s], cutoff, target)
                if built is None:
                    continue
                last, vec = built
                index.append((s, h, panel.idx(target)))
                rows.append(np.array(vec + seasonal.values(keys[s], cutoff, target)))
                labels.append((np.log(actual / last), last, actual))
        if s % 20 == 0:
            print("series", s + 1, "/", len(points), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "samples.npz", index=np.array(index), x=np.array(rows), y=np.array(labels)
    )
    print("samples", len(rows))


def folds(args) -> None:
    """Log-ratio predictions of every variant on every fold's test tasks."""
    panel, _ = load(args.snapshot)
    z = np.load(args.out / "samples.npz")
    index, x, y = z["index"], z["x"], z["y"]
    lookup = {tuple(r): i for i, r in enumerate(index.tolist())}
    run = Run(PreparedPanel(panel), args.out / "harness")
    config = bo.BoostingConfig(seed=sm.LGBM_SEED, **sm.LGBM_CONFIG_FIELDS)
    wanted = set(args.folds.split(","))
    for fold in (f for f in fo.search_folds() if f.name in wanted):
        table = run.table(fold)[0]
        test = np.array(
            [
                lookup[(int(s), int(h), int(t))]
                for s, h, t in zip(table.s, table.h, table.target, strict=True)
            ]
        )
        if not np.allclose(y[test, 1], table.last) or not np.allclose(y[test, 2], table.actual):
            raise AssertionError("TEST_TASKS_DIFFER_FROM_HARNESS")
        train = index[:, 2] <= panel.idx(fold.info_date)
        out: dict[str, np.ndarray] = {}
        for variant, extra in VARIANTS.items():
            for k in KINDS:
                out[f"{variant}|{k}"] = np.full(len(table.s), np.nan)
            matrix = x[:, : N_BASE + len(extra)]
            for h in sm.HORIZONS:
                model = bo.BoostingLogRatio(config, intervals=True, extra_features=extra)
                m = train & (index[:, 1] == h)
                model.fit({h: (matrix[m], y[m, 0])})
                rows = np.flatnonzero(table.h == h)
                for k in KINDS:
                    out[f"{variant}|{k}"][rows] = model.predict(h, list(matrix[test[rows]]), k)
        np.savez_compressed(args.out / f"pred_{fold.name}.npz", **out)
        print("fold", fold.name, "done", flush=True)


class Scores:
    """Fold tables and predictions of all folds."""

    def __init__(self, args) -> None:
        panel, _ = load(args.snapshot)
        run = Run(PreparedPanel(panel), args.out / "harness")
        self.folds = fo.search_folds()
        self.names = panel.item_names
        self.tables = {f.name: run.table(f)[0] for f in self.folds}
        self.preds = {f.name: dict(np.load(args.out / f"pred_{f.name}.npz")) for f in self.folds}

    def prices(self, variant: str, chosen, k: dict[int, float] | None = None) -> list[np.ndarray]:
        """Point forecasts, ``last * exp(k_h * log ratio)``."""
        out = []
        for name in chosen:
            t = self.tables[name]
            factor = np.ones(len(t.h)) if k is None else np.array([k[int(h)] for h in t.h])
            out.append(t.last * np.exp(factor * self.preds[name][f"{variant}|point"]))
        return out

    def score(self, prices: list[np.ndarray], chosen) -> dict:
        tables = [self.tables[n] for n in chosen]
        cells = evalr.cell_table(tables, prices, len(self.names), "all")
        return {
            "score": evalr.score(cells),
            "per_item": {
                name: float(np.mean([v["ratio_mean"] for (i, _), v in cells.items() if i == n]))
                for n, name in enumerate(self.names)
            },
            "per_h": {
                h: float(np.mean([v["ratio_mean"] for (_, hh), v in cells.items() if hh == h]))
                for h in fo.HORIZONS
            },
            "cells": {f"{self.names[i]}|h{h}": v["ratio_mean"] for (i, h), v in cells.items()},
        }

    def bootstrap(self, a, b, chosen, only_h: int | None = None) -> dict:
        tables = [self.tables[n] for n in chosen]
        return evalr.paired_bootstrap(tables, a, b, len(self.names), "all", 1000, only_h=only_h)


WINDOWS = {"F1-F6": SELECT, "F7-F9": CONFIRM, "F1-F9": SELECT + CONFIRM}


def step1(args) -> None:
    s = Scores(args)
    result: dict = {}
    for window, chosen in WINDOWS.items():
        base, seas = s.prices("base", chosen), s.prices("seas", chosen)
        result[window] = {
            "base": s.score(base, chosen),
            "seas": s.score(seas, chosen),
            "bootstrap": s.bootstrap(seas, base, chosen),
            "bootstrap_per_h": {h: s.bootstrap(seas, base, chosen, h) for h in fo.HORIZONS},
        }
    select, confirm = result["F1-F6"], result["F7-F9"]
    worse = {n: confirm["seas"]["per_item"][n] - confirm["base"]["per_item"][n] for n in s.names}
    checks = {
        "select_lower": select["seas"]["score"] < select["base"]["score"],
        "confirm_ratio": confirm["seas"]["score"] / confirm["base"]["score"],
        "worst_item_change": max(worse.values()),
    }
    checks["adopted"] = bool(
        checks["select_lower"]
        and checks["confirm_ratio"] <= 1.0
        and checks["worst_item_change"] <= 0.02
    )
    result["checks"] = checks
    write_json(args.out / "step1.json", result)
    for window in WINDOWS:
        r = result[window]
        print(f"== {window}  bootstrap seas/base {r['bootstrap']}")
        for v in VARIANTS:
            print(
                f"  {v:5s} {r[v]['score']:.4f} "
                + " ".join(f"h{h}={x:.4f}" for h, x in r[v]["per_h"].items())
            )
        for h, b in r["bootstrap_per_h"].items():
            print(f"    h{h} {b['score_ratio']:.4f} {[round(c, 4) for c in b['ci95']]}")
        for n in s.names:
            print(f"    {n:12s} {r['base']['per_item'][n]:.4f} {r['seas']['per_item'][n]:.4f}")
    print(checks)


def main() -> None:
    commands = {"samples": samples, "folds": folds, "step1": step1}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=list(commands))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", default="F1,F2,F3,F4,F5,F6,F7,F8,F9")
    args = parser.parse_args()
    commands[args.command](args)


if __name__ == "__main__":
    main()
