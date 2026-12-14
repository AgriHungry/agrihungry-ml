"""SCRUM-127: forecast shrinkage and interval calibration.

    uv run python tools/scrum127_cv.py samples --snapshot <frozen snapshot> --out <dir>
    uv run python tools/scrum127_cv.py folds   --snapshot ... --out ... [--folds F1,F2]
    uv run python tools/scrum127_cv.py step2   --snapshot ... --out ...
    uv run python tools/scrum127_cv.py step3   --snapshot ... --out ...
    uv run python tools/scrum127_cv.py sealed  --snapshot ... --out <new dir>   # once

The harness of SCRUM-125: 9 folds ending 2026-05-31 (the sealed window is never loaded), the
research test tasks, operational feature and model code with the ``lgbm-price-v1`` settings.
Choices are made on F1-F6 and only confirmed on F7-F9. The rules were fixed before scoring, see
docs/scrum127-forecast-improvements.md. Step 1 (earlier-year change features, rejected) was run by
the code of commit 6225eb2; ``sealed`` scores the candidate ``lgbm-price-v2`` on the window from
2026-06-01, which no other command loads. Outputs are git-ignored; only aggregate scores are
printed.
"""

# The helpers inside the fold loop are used only within the iteration that defines them.
# ruff: noqa: B023

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np

from agrihungry_ml.models import boosting as bo
from agrihungry_ml.models import service_models as sm
from agrihungry_ml.preprocessing.region_daily import STATUS_TRADED, DailyAggregate, SeriesKey
from agrihungry_ml.research import evalr
from agrihungry_ml.research import folds as fo
from agrihungry_ml.research import panel as pn
from agrihungry_ml.research import seasonal_change as sc
from agrihungry_ml.research.core import PreparedPanel
from agrihungry_ml.research.runner import Run, write_json

KINDS = ("point", "q_low", "q_high")
SELECT = ("F1", "F2", "F3", "F4", "F5", "F6")
CONFIRM = ("F7", "F8", "F9")
GRID = (0.0, 0.5, 1.0)
# k_h of the rejected lgbm-price-v2 candidate (step 2)
CANDIDATE_SHRINK = {1: 0.0, 7: 1.0, 14: 1.0, 28: 1.0}
EVALUATED = ("F4", "F5", "F6", "F7", "F8", "F9")  # at least 3 earlier folds to calibrate on
CURRENT = "CURRENT"  # the quantile models as they are
CQR = "CQR"  # each side moved by the 0.9 quantile of how far the actual value fell outside it
POINT_ERROR = "POINT_ERROR"  # 0.1 / 0.9 quantiles of the signed point error added to the point
METHODS = (CQR, POINT_ERROR)
MIN_SAMPLES = 30  # a cell with fewer out-of-sample errors keeps the quantile models' range
NOMINAL = 0.8
SEALED_END = date(2026, 12, 10)  # last day of the SCRUM-121 history sample
# Quarter-long like F1-F9; the 10 days of December join the last one instead of weighing a third.
SEALED_FOLDS = (
    fo.Fold("S1", fo.FINAL_START, date(2026, 8, 31)),
    fo.Fold("S2", date(2026, 9, 1), SEALED_END),
)


def load(snapshot: Path, max_date: date = fo.SEARCH_END):
    panel = pn.load_panel(snapshot, max_date=max_date)
    points = []
    for s in range(len(panel.region)):
        days = np.flatnonzero(~np.isnan(panel.price[s]))
        points.append([(panel.day(int(t)), float(panel.price[s, t])) for t in days])
    return panel, points


def build_samples(panel, points, seasonal: bool):
    """``(index, x, y)`` of every observed target (operational feature code)."""
    keys, series = [], {}
    for s, pts in enumerate(points):
        item = panel.item_names[panel.item[s]]
        key = SeriesKey(item, str(panel.region[s]), "0", item, "0", "0", "u")
        keys.append(key)
        series[key] = [
            DailyAggregate(key, d, Fraction(p), STATUS_TRADED, 1, 0, 0, ()) for d, p in pts
        ]
    ctx = bo.FeatureContext.build(series)
    earlier = sc.SeasonalChange(ctx) if seasonal else None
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
                if earlier is not None:
                    vec = vec + earlier.values(keys[s], cutoff, target)
                rows.append(np.array(vec))
                labels.append((np.log(actual / last), last, actual))
        if s % 20 == 0:
            print("series", s + 1, "/", len(points), flush=True)
    return np.array(index), np.array(rows), np.array(labels)


def samples(args) -> None:
    """Price features of every observed target, cached."""
    index, x, y = build_samples(*load(args.snapshot), seasonal=False)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "samples.npz", index=index, x=x, y=y)
    print("samples", len(x))


def predict_fold(panel, run: Run, fold: fo.Fold, index, x, y, extra: tuple[str, ...] = ()):
    """Log-ratio predictions of one fold's test tasks: one model per horizon, trained on the
    targets up to the fold's information date."""
    table = run.table(fold)[0]
    lookup = {tuple(r): i for i, r in enumerate(index.tolist())}
    test = np.array(
        [
            lookup[(int(s), int(h), int(t))]
            for s, h, t in zip(table.s, table.h, table.target, strict=True)
        ]
    )
    if not np.allclose(y[test, 1], table.last) or not np.allclose(y[test, 2], table.actual):
        raise AssertionError("TEST_TASKS_DIFFER_FROM_HARNESS")
    train = index[:, 2] <= panel.idx(fold.info_date)
    matrix = x[:, : len(bo.FEATURE_NAMES) + len(extra)]
    config = bo.BoostingConfig(seed=sm.LGBM_SEED, **sm.LGBM_CONFIG_FIELDS)
    out = {k: np.full(len(table.s), np.nan) for k in KINDS}
    for h in sm.HORIZONS:
        model = bo.BoostingLogRatio(config, intervals=True, extra_features=extra)
        m = train & (index[:, 1] == h)
        model.fit({h: (matrix[m], y[m, 0])})
        rows = np.flatnonzero(table.h == h)
        for k in KINDS:
            out[k][rows] = model.predict(h, list(matrix[test[rows]]), k)
    return out


def folds(args) -> None:
    """Log-ratio predictions of lgbm-price-v1 on every fold's test tasks."""
    panel, _ = load(args.snapshot)
    z = np.load(args.out / "samples.npz")
    index, x, y = z["index"], z["x"], z["y"]
    run = Run(PreparedPanel(panel), args.out / "harness")
    wanted = set(args.folds.split(","))
    for fold in (f for f in fo.search_folds() if f.name in wanted):
        out = predict_fold(panel, run, fold, index, x, y)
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

    def prices(self, chosen, k: dict[int, float] | None = None) -> list[np.ndarray]:
        """Point forecasts, ``last * exp(k_h * log ratio)``."""
        out = []
        for name in chosen:
            t = self.tables[name]
            factor = np.ones(len(t.h)) if k is None else np.array([k[int(h)] for h in t.h])
            out.append(t.last * np.exp(factor * self.preds[name]["point"]))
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
        }

    def bootstrap(self, a, b, chosen, only_h: int | None = None) -> dict:
        tables = [self.tables[n] for n in chosen]
        return evalr.paired_bootstrap(tables, a, b, len(self.names), "all", 1000, only_h=only_h)


WINDOWS = {"F1-F6": SELECT, "F7-F9": CONFIRM, "F1-F9": SELECT + CONFIRM}


def choose_shrink(s: Scores) -> tuple[dict[int, float], dict]:
    """k per horizon on F1-F6 (ties go towards 1), kept only if F7-F9 is not worse than k = 1."""
    table: dict = {}
    for window, chosen in WINDOWS.items():
        for k in GRID:
            prices = s.prices(chosen, dict.fromkeys(fo.HORIZONS, k))
            table[f"{window}|k{k}"] = s.score(prices, chosen)
    result: dict = {"scores": table, "horizons": {}}
    picked: dict[int, float] = {}
    for h in fo.HORIZONS:
        select = {k: table[f"F1-F6|k{k}"]["per_h"][h] for k in GRID}
        best = min(GRID, key=select.get)
        tied = [best]
        boot = {}
        for k in GRID:
            if k == best:
                continue
            a = s.prices(SELECT, dict.fromkeys(fo.HORIZONS, k))
            b = s.prices(SELECT, dict.fromkeys(fo.HORIZONS, best))
            boot[k] = s.bootstrap(a, b, SELECT, h)
            if select[k] - select[best] < 0.001 and not boot[k]["distinct"]:
                tied.append(k)
        selected = max(tied)
        confirm = {k: table[f"F7-F9|k{k}"]["per_h"][h] for k in GRID}
        picked[h] = 1.0 if confirm[selected] > confirm[1.0] else selected
        result["horizons"][h] = {
            "F1-F6": select,
            "F7-F9": confirm,
            "bootstrap_vs_best": boot,
            "selected": selected,
            "kept": picked[h],
        }
    result["kept"] = picked
    return picked, result


def step2(args) -> None:
    s = Scores(args)
    picked, result = choose_shrink(s)
    write_json(args.out / "step2.json", result)
    for h, r in result["horizons"].items():
        print(
            f"h{h} F1-F6 "
            + " ".join(f"k{k}={v:.4f}" for k, v in r["F1-F6"].items())
            + " | F7-F9 "
            + " ".join(f"k{k}={v:.4f}" for k, v in r["F7-F9"].items())
            + f" | selected {r['selected']} kept {r['kept']}"
        )
        for k, b in r["bootstrap_vs_best"].items():
            print(f"    k{k} vs best: {b['score_ratio']:.4f} {[round(c, 4) for c in b['ci95']]}")
    print("kept", picked)


def offsets(
    method: str,
    point: Sequence[float],
    q_low: Sequence[float],
    q_high: Sequence[float],
    actual: Sequence[float],
) -> tuple[float, float]:
    """``(a, b)`` of one item and horizon (all arguments are log ratios)."""
    y = np.asarray(actual, dtype=float)
    if method == CQR:
        below = np.asarray(q_low, dtype=float) - y
        above = y - np.asarray(q_high, dtype=float)
        return float(np.quantile(below, 0.9)), float(np.quantile(above, 0.9))
    if method == POINT_ERROR:
        error = y - np.asarray(point, dtype=float)
        return float(np.quantile(error, 0.1)), float(np.quantile(error, 0.9))
    raise ValueError("UNKNOWN_CALIBRATION_METHOD")


def bounds(
    method: str, point: float, q_low: float, q_high: float, a: float, b: float
) -> tuple[float, float]:
    """Calibrated ``(lo, hi)`` log ratios; the range is widened to contain the point."""
    if method == CQR:
        lo, hi = q_low - a, q_high + b
    elif method == POINT_ERROR:
        lo, hi = point + a, point + b
    else:
        raise ValueError("UNKNOWN_CALIBRATION_METHOD")
    return min(lo, point), max(hi, point)


def cell_offsets(s: Scores, k: dict[int, float], chosen, method: str) -> dict:
    """``{(item index, h): (a, b, n)}`` from the out-of-sample errors of the chosen folds."""
    tables = [s.tables[n] for n in chosen]
    item = np.concatenate([t.item for t in tables])
    horizon = np.concatenate([t.h for t in tables])
    factor = np.array([k[int(h)] for h in horizon])
    point = factor * np.concatenate([s.preds[n]["point"] for n in chosen])
    low = np.concatenate([s.preds[n]["q_low"] for n in chosen])
    high = np.concatenate([s.preds[n]["q_high"] for n in chosen])
    actual = np.log(
        np.concatenate([t.actual for t in tables]) / np.concatenate([t.last for t in tables])
    )
    out = {}
    for i in range(len(s.names)):
        for h in fo.HORIZONS:
            m = (item == i) & (horizon == h)
            if m.sum() >= MIN_SAMPLES:
                a, b = offsets(method, point[m], low[m], high[m], actual[m])
                out[i, h] = (a, b, int(m.sum()))
    return out


def ranges(s: Scores, k: dict[int, float], name: str, method: str, cells: dict):
    """``(lower, upper)`` prices of one fold, widened to contain the point (the service rule)."""
    t, p = s.tables[name], s.preds[name]
    point = np.array([k[int(h)] for h in t.h]) * p["point"]
    lo = np.minimum(p["q_low"], point)
    hi = np.maximum(p["q_high"], point)
    if method != CURRENT:
        for (i, h), (a, b, _) in cells.items():
            m = np.flatnonzero((t.item == i) & (t.h == h))
            for j in m:
                lo[j], hi[j] = bounds(method, point[j], p["q_low"][j], p["q_high"][j], a, b)
    return t.last * np.exp(lo), t.last * np.exp(hi)


def coverage_report(s: Scores, chosen, lo: dict, hi: dict) -> dict:
    """Coverage, relative width and pinball loss of one method over the chosen folds."""
    tables = [s.tables[n] for n in chosen]
    cells = evalr.interval_metrics(
        tables, [lo[n] for n in chosen], [hi[n] for n in chosen], len(s.names)
    )
    inside = {n: (s.tables[n].actual >= lo[n]) & (s.tables[n].actual <= hi[n]) for n in chosen}
    every = np.concatenate([inside[n] for n in chosen])
    item = np.concatenate([t.item for t in tables])
    horizon = np.concatenate([t.h for t in tables])
    per_fold = [float(inside[n].mean()) for n in chosen]
    return {
        "coverage": float(every.mean()),
        "gap": float(np.mean([abs(c["coverage"] - NOMINAL) for c in cells.values()])),
        "rel_width": float(np.mean([c["rel_width"] for c in cells.values()])),
        "pinball": float(np.mean([c["pinball"] for c in cells.values()])),
        "fold_sd": float(np.std(per_fold, ddof=1)),
        "per_fold": dict(zip(chosen, per_fold, strict=True)),
        "per_h": {h: float(every[horizon == h].mean()) for h in fo.HORIZONS},
        "per_item": {n: float(every[item == i].mean()) for i, n in enumerate(s.names)},
        "item_h": {f"{s.names[i]}|h{h}": c["coverage"] for (i, h), c in cells.items()},
    }


def step3(args) -> None:
    s = Scores(args)
    k, _ = choose_shrink(s)
    order = [f.name for f in s.folds]
    lo: dict = {}
    hi: dict = {}
    for method in (CURRENT, *METHODS):
        lo[method], hi[method] = {}, {}
        for name in EVALUATED:
            earlier = order[: order.index(name)]
            cells = {} if method == CURRENT else cell_offsets(s, k, earlier, method)
            lo[method][name], hi[method][name] = ranges(s, k, name, method, cells)
    windows = {"F4-F6": ("F4", "F5", "F6"), "F7-F9": CONFIRM, "F4-F9": EVALUATED}
    result: dict = {
        window: {m: coverage_report(s, chosen, lo[m], hi[m]) for m in lo}
        for window, chosen in windows.items()
    }
    select = result["F4-F6"]
    best = min(r["gap"] for r in select.values())
    tied = [m for m, r in select.items() if r["gap"] - best < 0.01]
    selected = min(tied, key=lambda m: select[m]["rel_width"])
    confirm = result["F7-F9"]
    kept = CURRENT if confirm[selected]["gap"] > confirm[CURRENT]["gap"] else selected
    result["choice"] = {"selected": selected, "kept": kept, "shrink": k}
    # the current method on every fold, comparable with SCRUM-125 section 6.4
    every = {n: ranges(s, dict.fromkeys(fo.HORIZONS, 1.0), n, CURRENT, {}) for n in order}
    result["current_F1-F9"] = coverage_report(
        s, order, {n: v[0] for n, v in every.items()}, {n: v[1] for n, v in every.items()}
    )
    write_json(args.out / "step3.json", result)
    for window in windows:
        print(f"== {window}")
        for m, r in result[window].items():
            print(
                f"  {m:12s} coverage {r['coverage']:.3f} gap {r['gap']:.4f} width "
                f"{r['rel_width']:.4f} pinball {r['pinball']:.1f} fold_sd {r['fold_sd']:.4f} "
                + " ".join(f"h{h}={v:.3f}" for h, v in r["per_h"].items())
            )
    print("== per item F4-F9: " + " / ".join(result["F4-F9"]))
    for n in s.names:
        print(f"  {n:12s} " + " ".join(f"{r['per_item'][n]:.3f}" for r in result["F4-F9"].values()))
    print("current F1-F9", round(result["current_F1-F9"]["coverage"], 3))
    print(result["choice"])


def sealed(args) -> None:
    """persistence vs lgbm-price-v1 vs the lgbm-price-v2 candidate from 2026-06-01. Run once."""
    target = args.out / "sealed.json"
    if target.exists():
        raise SystemExit("SEALED_WINDOW_ALREADY_SCORED")
    panel, points = load(args.snapshot, SEALED_END)
    if panel.end != SEALED_END:
        raise SystemExit("UNEXPECTED_SAMPLE_END")
    index, x, y = build_samples(panel, points, seasonal=True)
    s = Scores.__new__(Scores)
    s.folds, s.names = list(SEALED_FOLDS), panel.item_names
    run = Run(PreparedPanel(panel), args.out / "harness")
    s.tables = {f.name: run.table(f)[0] for f in SEALED_FOLDS}
    names = [f.name for f in SEALED_FOLDS]
    preds = {}
    for model, extra in (("v1", ()), ("v2", sc.SEASONAL_FEATURES)):
        preds[model] = {
            f.name: predict_fold(panel, run, f, index, x, y, extra) for f in SEALED_FOLDS
        }
        print(model, "done", flush=True)
    shrink = {"v1": dict.fromkeys(fo.HORIZONS, 1.0), "v2": CANDIDATE_SHRINK}
    result: dict = {
        "folds": {f.name: [f.test_start.isoformat(), f.test_end.isoformat()] for f in SEALED_FOLDS},
        "tasks": {n: int(len(s.tables[n].s)) for n in names},
    }
    prices = {}
    for model in ("v1", "v2"):
        s.preds = preds[model]
        prices[model] = s.prices(names, shrink[model])
        result[model] = s.score(prices[model], names)
        result[model]["per_fold"] = {
            n: s.score([p], [n])["score"] for n, p in zip(names, prices[model], strict=True)
        }
        tables = [s.tables[n] for n in names]
        cells = evalr.cell_table(tables, prices[model], len(s.names), "all")
        result[model]["cells"] = {
            f"{s.names[i]}|h{h}": v["ratio_mean"] for (i, h), v in cells.items()
        }
        ranged = {n: ranges(s, shrink[model], n, CURRENT, {}) for n in names}
        result[model]["range"] = coverage_report(
            s, names, {n: v[0] for n, v in ranged.items()}, {n: v[1] for n, v in ranged.items()}
        )
    result["bootstrap_v2_vs_v1"] = s.bootstrap(prices["v2"], prices["v1"], names)
    result["bootstrap_per_h"] = {
        h: s.bootstrap(prices["v2"], prices["v1"], names, h) for h in fo.HORIZONS
    }
    checks = {
        "v2_below_v1": result["v2"]["score"] < result["v1"]["score"],
        "tomato_change": result["v2"]["per_item"]["tomato"] - result["v1"]["per_item"]["tomato"],
    }
    checks["adopted"] = bool(checks["v2_below_v1"] and checks["tomato_change"] <= 0.02)
    result["checks"] = checks
    write_json(target, result)
    for model in ("v1", "v2"):
        r = result[model]
        print(
            f"{model} {r['score']:.4f} "
            + " ".join(f"h{h}={v:.4f}" for h, v in r["per_h"].items())
            + " folds "
            + " ".join(f"{n}={v:.4f}" for n, v in r["per_fold"].items())
        )
        g = r["range"]
        print(
            f"   range coverage {g['coverage']:.3f} width {g['rel_width']:.4f} "
            + " ".join(f"h{h}={v:.3f}" for h, v in g["per_h"].items())
        )
    print("tasks", result["tasks"])
    print("bootstrap v2/v1", result["bootstrap_v2_vs_v1"])
    for h, b in result["bootstrap_per_h"].items():
        print(f"  h{h} {b['score_ratio']:.4f} {[round(c, 4) for c in b['ci95']]}")
    print("item: v1 v2 (score), v1 coverage")
    for n in s.names:
        print(
            f"  {n:12s} {result['v1']['per_item'][n]:.4f} {result['v2']['per_item'][n]:.4f} "
            f"{result['v1']['range']['per_item'][n]:.3f}"
        )
    print("item x h: v1 / v2")
    for n in s.names:
        print(
            f"  {n:12s} "
            + " ".join(
                f"h{h} {result['v1']['cells'].get(f'{n}|h{h}', float('nan')):.3f}/"
                f"{result['v2']['cells'].get(f'{n}|h{h}', float('nan')):.3f}"
                for h in fo.HORIZONS
            )
        )
    print(checks)


def main() -> None:
    commands = {
        "samples": samples,
        "folds": folds,
        "step2": step2,
        "step3": step3,
        "sealed": sealed,
    }
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=list(commands))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", default="F1,F2,F3,F4,F5,F6,F7,F8,F9")
    args = parser.parse_args()
    commands[args.command](args)


if __name__ == "__main__":
    main()
