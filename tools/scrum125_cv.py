"""SCRUM-125: cross-validate lgbm-spread-v1 with the operational feature and model code.

    uv run python tools/scrum125_cv.py samples --snapshot <frozen snapshot> --out <dir>
    uv run python tools/scrum125_cv.py folds --snapshot ... --out ... --wholesale <csv> [--folds F1]
    uv run python tools/scrum125_cv.py report  --snapshot ... --out ...
    uv run python tools/scrum125_cv.py research --snapshot <2-item snapshot> --raw <kat_sale dir>

Same rolling-origin harness as SCRUM-115/121: 9 folds ending 2026-05-31 (the sealed window is
never loaded), the research test tasks and metrics; features come from
``models.boosting.build_features`` and ``models.wholesale_spread``, models from
``models.boosting.BoostingLogRatio`` with the ``lgbm-price-v1`` settings (no tuning). One model
per fold, trained on targets up to the fold's information date.

Variants: ``price``; ``all`` (every mapped item has a spread); ``two`` (onion and apple only).
``gapK`` rows forecast with the last K settlement days missing, by the service rule (the item's
last wholesale price with the current retail price up to 7 days, price-only beyond); ``oldK``
is the alternative of reusing the whole old feature (retail part included), for comparison.
Outputs are git-ignored; only aggregate scores are printed.
"""

# The helpers inside the fold loop are used only within the iteration that defines them.
# ruff: noqa: B023

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from agrihungry_ml.collection import wholesale_daily as wd
from agrihungry_ml.models import boosting as bo
from agrihungry_ml.models import service_models as sm
from agrihungry_ml.models import wholesale_spread as ws
from agrihungry_ml.preprocessing.region_daily import STATUS_TRADED, DailyAggregate, SeriesKey
from agrihungry_ml.research import evalr
from agrihungry_ml.research import folds as fo
from agrihungry_ml.research import panel as pn
from agrihungry_ml.research.core import PreparedPanel, Spec
from agrihungry_ml.research.runner import Run, write_json

TWO = ("onion", "apple")
GAPS = (1, 3, 7, 8, 14)
KINDS = ("point", "q_low", "q_high")
HISTORY_FOLDS = ("F6", "F7", "F8", "F9")  # new-item wholesale in both training and test


def load(snapshot: Path):
    panel = pn.load_panel(snapshot, max_date=fo.SEARCH_END)
    points = []
    for s in range(len(panel.region)):
        days = np.flatnonzero(~np.isnan(panel.price[s]))
        points.append([(panel.day(int(t)), float(panel.price[s, t])) for t in days])
    return panel, points


def context(panel, points):
    keys, series = [], {}
    for s, pts in enumerate(points):
        item = panel.item_names[panel.item[s]]
        key = SeriesKey(item, str(panel.region[s]), "0", item, "0", "0", "u")
        keys.append(key)
        series[key] = [DailyAggregate(key, d, p, STATUS_TRADED, 1, 0, 0, ()) for d, p in pts]
    return bo.FeatureContext.build(series), keys


def samples(args) -> None:
    """Price features of every observed target (operational build_features), cached."""
    from fractions import Fraction

    panel, points = load(args.snapshot)
    ctx, keys = context(panel, [[(d, Fraction(p)) for d, p in pts] for pts in points])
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
                rows.append(np.array(vec))
                labels.append((np.log(actual / last), last, actual))
        print("series", s + 1, "/", len(points), flush=True) if s % 20 == 0 else None
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "samples.npz",
        index=np.array(index),
        x=np.array(rows),
        y=np.array(labels),
    )
    print("samples", len(rows))


def folds(args) -> None:
    panel, points = load(args.snapshot)
    z = np.load(args.out / "samples.npz")
    index, x, y = z["index"], z["x"], z["y"]
    lookup = {tuple(r): i for i, r in enumerate(index.tolist())}
    daily = wd.read_daily_csv(args.wholesale).rows
    mapping = wd.load_mapping(sm.DEFAULT_MAPPING)
    names = [panel.item_names[panel.item[s]] for s in range(len(points))]
    mapped = {k for k in panel.item_names if k in mapping}
    variants = {"all": mapped, "two": mapped & set(TWO)}
    run = Run(PreparedPanel(panel), args.out / "harness")
    config = bo.BoostingConfig(seed=sm.LGBM_SEED, **sm.LGBM_CONFIG_FIELDS)
    items = {k: ws.build_item(daily.get(k, {}), cutoff=fo.SEARCH_END) for k in sorted(mapped)}
    trade_days = {
        k: sorted(
            d
            for d in daily.get(k, {})
            if d <= fo.SEARCH_END and np.isfinite(items[k].price[(d - items[k].start).days])
        )
        for k in items
    }
    observed = [[d for d, _ in pts] for pts in points]
    wanted = set(args.folds.split(","))
    for fold in (f for f in fo.search_folds() if f.name in wanted):
        table = run.table(fold)[0]
        test = np.array(
            [
                lookup[(int(s), int(h), int(t))]
                for s, h, t in zip(table.s, table.h, table.target, strict=True)
            ]
        )
        cut = [panel.day(int(c)) for c in table.cut]
        if not np.allclose(y[test, 1], table.last) or not np.allclose(y[test, 2], table.actual):
            raise AssertionError("TEST_TASKS_DIFFER_FROM_HARNESS")
        train = index[:, 2] <= panel.idx(fold.info_date)
        # spread of every series on every day, standardized on days up to the fold's info date
        arrays = {}
        for s, pts in enumerate(points):
            if names[s] in items and pts:
                arrays[s] = ws.series_features(
                    pts, items[names[s]], cutoff=fo.SEARCH_END, delay=0, fit_until=fold.info_date
                )

        def values(s: int, day: date | None, arrays=arrays) -> tuple[float, float]:
            if day is not None and s in arrays:
                first, spread, deviation = arrays[s]
                i = (day - first).days
                if 0 <= i < len(spread):
                    return float(spread[i]), float(deviation[i])
            return np.nan, np.nan

        stats: dict[int, tuple[float, float]] = {}

        def reference_stats(s: int, arrays=arrays, stats=stats) -> tuple[float, float]:
            if s not in stats:
                first, spread, _ = arrays[s]
                reference = spread[: max((fold.info_date - first).days + 1, 0)]
                reference = reference[np.isfinite(reference)]
                enough = len(reference) >= ws.MIN_REFERENCE_DAYS
                stats[s] = (reference.mean(), reference.std()) if enough else (np.nan, np.nan)
            return stats[s]

        out: dict[str, np.ndarray] = {}
        models: dict[tuple[str, int], bo.BoostingLogRatio] = {}
        for name in ("price", "all", "two"):
            if name == "price":
                matrix = x
            else:
                extra = np.full((len(x), 2), np.nan)
                for i in np.flatnonzero(train):
                    s, h, t = index[i]
                    if names[s] in variants[name]:
                        extra[i] = values(int(s), panel.day(int(t)) - timedelta(days=int(h) + 1))
                matrix = np.hstack([x, extra])
            for h in sm.HORIZONS:
                model = bo.BoostingLogRatio(
                    config,
                    intervals=True,
                    extra_features=() if name == "price" else ws.SPREAD_FEATURES,
                )
                m = train & (index[:, 1] == h)
                model.fit({h: (matrix[m], y[m, 0])})
                models[name, h] = model

        def predict(name: str, rows: np.ndarray, extra: np.ndarray | None, models=models):
            """{kind: predicted prices} of the test rows ``rows`` (positions in the table)."""
            result = {k: np.full(len(table.s), np.nan) for k in KINDS}
            for h in sm.HORIZONS:
                m = rows[table.h[rows] == h]
                if not len(m):
                    continue
                matrix = x[test[m]] if extra is None else np.hstack([x[test[m]], extra[m]])
                for k in KINDS:
                    ratio = np.array(models[name, h].predict(h, list(matrix), k))
                    result[k][m] = table.last[m] * np.exp(ratio)
            return result

        every = np.arange(len(table.s))
        price = predict("price", every, None)
        for k in KINDS:
            out[f"price|{k}"] = price[k]

        def served(variant: str, gap: int, old_feature: bool, price=price, cut=cut):
            """Service rule at each test cutoff with the last ``gap`` settlement days missing."""
            extra = np.full((len(table.s), 2), np.nan)
            use_price = np.zeros(len(table.s), dtype=bool)
            if gap > sm.MAX_REUSE_DAYS:  # every item is late: the whole run is price-only
                use_price[:] = True
            for i in every[~use_price]:
                s, c = int(table.s[i]), cut[i]
                key = names[s]
                if key not in variants[variant]:
                    continue
                seen = c - timedelta(days=gap)
                days = trade_days[key]
                pos = np.searchsorted(days, seen, side="right")
                if not pos:
                    continue  # no wholesale history yet: missing values (spread model)
                last_day = days[pos - 1]
                if (c - last_day).days > sm.MAX_REUSE_DAYS:
                    use_price[i] = True
                    continue
                if old_feature:  # alternative: the whole feature as it was on the last day
                    extra[i] = values(s, last_day)
                elif s in arrays:  # service rule: last wholesale price, current retail price
                    item = items[key]
                    mean, std = reference_stats(s)
                    retail_now = points[s][bisect_right(observed[s], c) - 1][1]
                    value = np.log(retail_now / item.price[(last_day - item.start).days])
                    deviation = (value - mean) / std
                    extra[i] = value, deviation
            result = predict(variant, every[~use_price], extra)
            for k in KINDS:
                result[k][use_price] = price[k][use_price]
            return result

        for variant in ("all", "two"):
            healthy = served(variant, 0, False)
            for k in KINDS:
                out[f"{variant}|{k}"] = healthy[k]
            for gap in GAPS:
                out[f"{variant}_gap{gap}|point"] = served(variant, gap, False)["point"]
                if gap <= sm.MAX_REUSE_DAYS:
                    out[f"{variant}_old{gap}|point"] = served(variant, gap, True)["point"]
        np.savez_compressed(args.out / f"pred_{fold.name}.npz", **out)
        print("fold", fold.name, "done", flush=True)


def report(args) -> None:
    panel, _ = load(args.snapshot)
    run = Run(PreparedPanel(panel), args.out / "harness")
    every = fo.search_folds()
    preds = {f.name: dict(np.load(args.out / f"pred_{f.name}.npz")) for f in every}
    names = panel.item_names
    summary: dict = {"items": list(names), "series": len(panel.region)}

    def scores(key: str, chosen, sample: str) -> dict:
        tables = [run.table(f)[0] for f in chosen]
        cells = evalr.cell_table(
            tables, [preds[f.name][f"{key}|point"] for f in chosen], len(names), sample
        )
        per_item = {
            name: float(np.mean([v["ratio_mean"] for (i, _), v in cells.items() if i == n]))
            for n, name in enumerate(names)
        }
        per_h = {
            h: float(np.mean([v["ratio_mean"] for (_, hh), v in cells.items() if hh == h]))
            for h in fo.HORIZONS
        }
        return {
            "score": evalr.score(cells),
            "per_item": per_item,
            "per_h": per_h,
            "cells": {f"{names[i]}|h{h}": v["ratio_mean"] for (i, h), v in cells.items()},
        }

    history = [f for f in every if f.name in HISTORY_FOLDS]
    keys = sorted({k.split("|")[0] for k in preds["F1"]})
    for sample in ("all", "grid"):
        summary[sample] = {k: scores(k, every, sample) for k in keys}
        summary[f"{sample}_history_folds"] = {k: scores(k, history, sample) for k in keys}
    tables = [run.table(f)[0] for f in every]
    for key in ("all", "two"):
        summary[f"bootstrap_{key}_vs_price"] = evalr.paired_bootstrap(
            tables,
            [preds[f.name][f"{key}|point"] for f in every],
            [preds[f.name]["price|point"] for f in every],
            len(names),
            "all",
            1000,
        )
    coverage: dict = {}
    for key in ("price", "all", "two"):
        hit = {k: [] for k in ("actual", "lo", "hi", "item", "h")}
        for f, t in zip(every, tables, strict=True):
            p = preds[f.name]
            point = p[f"{key}|point"]
            hit["lo"].append(np.minimum(p[f"{key}|q_low"], point))  # the service widening rule
            hit["hi"].append(np.maximum(p[f"{key}|q_high"], point))
            hit["actual"].append(t.actual)
            hit["item"].append(t.item)
            hit["h"].append(t.h)
        c = {k: np.concatenate(v) for k, v in hit.items()}
        inside = (c["actual"] >= c["lo"] - 1e-9) & (c["actual"] <= c["hi"] + 1e-9)
        coverage[key] = {
            "overall": float(inside.mean()),
            "per_item": {n: float(inside[c["item"] == i].mean()) for i, n in enumerate(names)},
            "per_h": {h: float(inside[c["h"] == h].mean()) for h in fo.HORIZONS},
            "item_h": {
                f"{n}|h{h}": float(inside[(c["item"] == i) & (c["h"] == h)].mean())
                for i, n in enumerate(names)
                for h in fo.HORIZONS
            },
        }
    summary["coverage"] = coverage
    write_json(args.out / "scrum125_cv.json", summary)
    for sample in ("all", "all_history_folds", "grid", "grid_history_folds"):
        print(f"== {sample}")
        for k in keys:
            r = summary[sample][k]
            print(
                f"  {k:12s} {r['score']:.4f} "
                + " ".join(f"h{h}={v:.3f}" for h, v in r["per_h"].items())
            )
    for sample in ("all", "all_history_folds"):
        print(f"== per item ({sample}): price / all / two")
        for n in names:
            print(
                f"  {n:12s} "
                + " ".join(
                    f"{summary[sample][k]['per_item'][n]:.4f}" for k in ("price", "all", "two")
                )
            )
    print("coverage", json.dumps({k: round(v["overall"], 3) for k, v in coverage.items()}))
    for key in ("all", "two"):
        print(key, "vs price", summary[f"bootstrap_{key}_vs_price"])


def research(args) -> None:
    """The research harness' own ``wh_spread`` (price features of the research panel), now
    computing the spread with the shared operational function."""
    from agrihungry_ml.research import external
    from agrihungry_ml.research import search as se

    panel, _ = load(args.snapshot)
    run = Run(
        PreparedPanel(panel),
        args.out / "research",
        external.provider({"data": {"wholesale_dir": str(args.raw)}}),
    )
    every = fo.search_folds()
    for name, spec in (("lgbm_l1", Spec()), ("wh_spread", Spec(extras=("wh_spread",)))):
        p = run.tabular("s125", name, spec, se.BASE_LGBM, every)
        for sample in ("all", "grid"):
            print(name, sample, round(se.summarize(run, name, p, every, sample)["score"], 4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["samples", "folds", "report", "research"])
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wholesale", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--folds", default="F1,F2,F3,F4,F5,F6,F7,F8,F9")
    args = parser.parse_args()
    {"samples": samples, "folds": folds, "report": report, "research": research}[args.command](args)


if __name__ == "__main__":
    main()
