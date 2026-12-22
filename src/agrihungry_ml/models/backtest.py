"""Rolling-origin chronological backtest of baseline forecasters (offline, opt-in).

Design (SCRUM-43/68 exploratory comparison, not a production model):

* targets are observed ``TRADED`` region daily aggregates only. ``MISSING`` days and days
  without source rows are never scored; they are counted.
* forecast origin (``base_date``) = target date - horizon (calendar days). Information cutoff
  = base_date - availability lag (assumption: day d usable from day d + lag).
* test cohort: targets in ``[train_end + 1, test_end]`` whose base date is also after
  ``train_end``; so every test forecast is issued after the training period closed.
* the fitted model is fit **once** and used for every test origin, so its training labels
  must be available at the *first* test origin ``test_start = train_end + 1``. Under the
  date-level availability rule a label for target day T is available at origin o iff
  ``T <= o - lag`` (inclusive). Hence the fit uses only targets
  ``T <= fit_label_cutoff = test_start - lag`` (all regions, all horizons); for ``lag > 1``
  the last ``lag - 1`` training days are neither fit labels nor test targets. Training
  features are cut off at each training task's own ``base - lag`` (< T).
* metrics are reported per item identity + unit (never pooled across price units) and per
  horizon. The primary comparison is the common cohort where every model forecasts.
* WAPE (``WAPE_V1``) = sum(|predicted - actual|) / sum(|actual|) over one sample, reported as a
  ratio rounded to 4 decimals (x100 = percent); the reported denominator is the exact,
  unrounded float sum the ratio was divided by. It is ``null`` with a reason for an empty
  sample (``EMPTY_SAMPLE``) or a zero denominator (``ZERO_DENOMINATOR``); it is never
  computed across item groups (units). Common-cohort WAPE (``wape_common``, n = common n) and
  each model's own-coverage WAPE (``wape_own``, n = that model's predictions) are separate.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models.baselines import (
    MeanReversion,
    Persistence,
    RidgeLogRatio,
    RollingObserved,
    SeasonalNaive,
    SeriesHistory,
)
from agrihungry_ml.models.validation_coverage import (
    scored_by_series,
    series_coverage,
    train_window_start,
)
from agrihungry_ml.preprocessing.region_daily import (
    RULE_VERSION,
    STATUS_MISSING,
    STATUS_TRADED,
    DailyAggregate,
    MarketId,
    SeriesKey,
    aggregate,
)

EXPERIMENT_SCHEMA = 1
EXPERIMENT_ID = "scrum68-baseline-v1"
CANDIDATE_EXPERIMENT_ID = "scrum69-selection-v1"
DEFAULT_HORIZONS = (1, 7, 14, 28)
DEFAULT_LAGS = (1, 3)  # first one is primary; others are sensitivity runs
DEFAULT_TRAIN_END = date(2025, 11, 29)
DEFAULT_TEST_END = date(2026, 11, 29)
BASELINE = "persistence"
ROWS_FILE = "market_rows.csv"
MANIFEST_FILE = "manifest.json"
WAPE_VERSION = "WAPE_V1"
WAPE_DECIMALS = 4
WAPE_EMPTY = "EMPTY_SAMPLE"
WAPE_ZERO_DENOMINATOR = "ZERO_DENOMINATOR"


class SnapshotError(ValueError):
    """Snapshot missing, unreadable or not matching its manifest checksums."""


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    rows: list[dict[str, str]]
    file_sha256: dict[str, str]
    manifest_counts: dict[str, Any]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_hashes(snapshot_dir: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(snapshot_dir.iterdir()) if p.is_file()}


def load_snapshot(snapshot_dir: Path, *, require_str_snapshot_id: bool = False) -> Snapshot:
    """Read the frozen MARKET snapshot without modifying it and verify its checksums.

    With ``require_str_snapshot_id`` the manifest's ``snapshot_id`` must already be a string
    (``INVALID_SNAPSHOT_ID`` otherwise) instead of being converted with ``str()``. Default off,
    so existing commands keep their behaviour.
    """
    manifest_path = snapshot_dir / MANIFEST_FILE
    rows_path = snapshot_dir / ROWS_FILE
    if not manifest_path.is_file() or not rows_path.is_file():
        raise SnapshotError("SNAPSHOT_FILES_MISSING")
    manifest = json.loads(manifest_path.read_bytes().decode("utf-8"))
    if require_str_snapshot_id and not isinstance(manifest.get("snapshot_id"), str):
        raise SnapshotError("INVALID_SNAPSHOT_ID")
    hashes = snapshot_hashes(snapshot_dir)
    for name, expected in manifest.get("outputs_sha256", {}).items():
        if hashes.get(name) != expected:
            raise SnapshotError(f"CHECKSUM_MISMATCH:{name}")
    if ROWS_FILE not in manifest.get("outputs_sha256", {}):
        raise SnapshotError("MANIFEST_WITHOUT_ROWS_CHECKSUM")
    text = rows_path.read_bytes().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    counts = manifest.get("counts", {})
    if counts.get("market_rows") != len(rows):
        raise SnapshotError("ROW_COUNT_MISMATCH")
    return Snapshot(
        snapshot_id=str(manifest.get("snapshot_id", "")),
        rows=rows,
        file_sha256=hashes,
        manifest_counts=counts,
    )


def item_group(key: SeriesKey) -> str:
    """Item identity + unit, without region: the unit of reporting and of fitting."""
    ident = f"{key.category_code}-{key.item_code}-{key.kind_code}"
    return f"{key.item_key}/{ident}/rank{key.rank_code}/{key.unit}"


@dataclass(frozen=True)
class Task:
    key: SeriesKey
    target: date
    horizon: int
    base: date
    cutoff: date
    actual: float
    actual_markets: tuple[MarketId, ...]


def make_tasks(
    series: dict[SeriesKey, list[DailyAggregate]],
    horizons: Sequence[int],
    lag: int,
    start: date,
    end: date,
    origin_min: date,
) -> list[Task]:
    if lag < 1 or any(h < 1 for h in horizons):
        raise ValueError("LAG_AND_HORIZON_MUST_BE_POSITIVE")
    tasks: list[Task] = []
    for key in sorted(series):
        for agg in series[key]:
            if agg.status != STATUS_TRADED or not start <= agg.obs_date <= end:
                continue
            for h in horizons:
                base = agg.obs_date - timedelta(days=h)
                if base < origin_min:
                    continue
                tasks.append(
                    Task(
                        key=key,
                        target=agg.obs_date,
                        horizon=h,
                        base=base,
                        cutoff=base - timedelta(days=lag),
                        actual=float(agg.price),  # type: ignore[arg-type]
                        actual_markets=agg.markets,
                    )
                )
    return tasks


def _mae(errors: Sequence[float]) -> float | None:
    return fmean(errors) if errors else None


def wape(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """WAPE of ``(predicted, actual)`` pairs from a single item group (one price unit).

    Returns ``n`` (pairs scored), ``sum_abs_actual_krw`` (the denominator), ``ratio``
    (rounded to ``WAPE_DECIMALS``; ``None`` when not defined) and ``null_reason``
    (``EMPTY_SAMPLE``, ``ZERO_DENOMINATOR`` or ``None``).

    ``sum_abs_actual_krw`` is the exact value the ratio was divided by: a ``float`` equal to
    ``math.fsum(abs(actual))`` (correctly rounded; exact for half-KRW medians), never rounded
    to KRW, so a positive denominator such as ``1.5`` or ``1e-9`` is never shown as ``0`` or
    ``2``. It is ``0.0`` only when the sum is exactly zero (``ZERO_DENOMINATOR``) and ``None``
    for an empty sample (``EMPTY_SAMPLE``). JSON writes it with Python's shortest round-trip
    ``repr``, so the reported value reproduces the division. The denominator is compared with
    exact zero; no epsilon, clipping or substitute value is used.
    """
    for p, a in pairs:
        if not (math.isfinite(p) and math.isfinite(a)):
            raise ValueError("WAPE_NON_FINITE_VALUE")
    n = len(pairs)
    if n == 0:
        return {"n": 0, "sum_abs_actual_krw": None, "ratio": None, "null_reason": WAPE_EMPTY}
    denom = math.fsum(abs(a) for _, a in pairs)
    if denom == 0:
        return {
            "n": n,
            "sum_abs_actual_krw": denom,
            "ratio": None,
            "null_reason": WAPE_ZERO_DENOMINATOR,
        }
    num = math.fsum(abs(p - a) for p, a in pairs)
    return {
        "n": n,
        "sum_abs_actual_krw": denom,
        "ratio": round(num / denom, WAPE_DECIMALS),
        "null_reason": None,
    }


def _round_krw(x: float | None) -> int | None:
    return None if x is None else round(x)


def _ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0:
        return None
    return round(a / b, 2)


def data_summary(series: dict[SeriesKey, list[DailyAggregate]]) -> dict[str, Any]:
    aggs = [a for v in series.values() for a in v]
    traded = [a for a in aggs if a.status == STATUS_TRADED]
    return {
        "series": len(series),
        "item_groups": len({item_group(k) for k in series}),
        "aggregates": len(aggs),
        "by_status": dict(sorted(Counter(a.status for a in aggs).items())),
        "traded_by_valid_market_count": {
            str(k): v for k, v in sorted(Counter(a.valid_market_count for a in traded).items())
        },
        "traded_with_unknown_market": sum(1 for a in traded if a.unknown_valid_count),
        "traded_only_unknown_market": sum(
            1 for a in traded if a.unknown_valid_count == a.valid_market_count
        ),
        "traded_non_integer_median": sum(1 for a in traded if a.price.denominator != 1),  # type: ignore[union-attr]
        "dash_rows_counted": sum(a.dash_count for a in aggs),
        "first_date": min(a.obs_date for a in aggs).isoformat(),
        "last_date": max(a.obs_date for a in aggs).isoformat(),
        "units_by_item_key": {
            ik: sorted({k.unit for k in series if k.item_key == ik})
            for ik in sorted({k.item_key for k in series})
        },
    }


def fit_label_cutoff(first_origin: date, lag: int) -> date:
    """Last target date whose label is available at ``first_origin`` (inclusive).

    Date-level rule: the observation of day d is usable from day ``d + lag``; intraday
    publication times are unknown and not modelled.
    """
    if lag < 1:
        raise ValueError("LAG_AND_HORIZON_MUST_BE_POSITIVE")
    return first_origin - timedelta(days=lag)


def fit_mean_reversion(
    model: MeanReversion | RidgeLogRatio,
    series: dict[SeriesKey, list[DailyAggregate]],
    histories: dict[SeriesKey, SeriesHistory],
    horizons: Sequence[int],
    lag: int,
    label_cutoff: date,
    train_start: date | None = None,
) -> list[Task]:
    """Fit ``model`` on targets ``<= label_cutoff`` only; return the training tasks used.

    Every label (any region) and every feature (cut off at ``target - h - lag``) is on or
    before ``label_cutoff``, so the fit cannot see anything unavailable at an origin
    ``>= label_cutoff + lag``.

    With ``train_start`` (the declared window start) the fit is capped to
    ``[train_start, label_cutoff]``: observations before ``train_start`` are dropped for both
    labels **and** feature histories, so older records cannot change the fitted parameters.
    Consequence (deliberate): training targets in the first weeks of the window have a shorter
    feature history (persistence <= 7 days stale, rolling >= 3 obs in 28 days) and may yield no
    sample. ``histories`` is ignored in that case (rebuilt from the capped series).
    """
    if train_start is None:
        first = min(a.obs_date for v in series.values() for a in v)
    else:
        first = train_start
        series = {k: [a for a in v if a.obs_date >= train_start] for k, v in series.items()}
        histories = {k: SeriesHistory(v) for k, v in series.items()}
    train_tasks = make_tasks(series, horizons, lag, first, label_cutoff, date.min)
    if any(t.target > label_cutoff or t.cutoff >= t.target for t in train_tasks):
        raise AssertionError("TRAIN_LABEL_AFTER_FIT_LABEL_CUTOFF")
    if train_start is not None and any(t.target < train_start for t in train_tasks):
        raise AssertionError("TRAIN_LABEL_BEFORE_TRAIN_WINDOW")
    samples: dict[tuple[str, int], list[tuple[Any, float]]] = defaultdict(list)
    for t in train_tasks:
        feats = model.features(histories[t.key].until(t.cutoff), t.target)
        if feats is not None:
            last, x = feats
            samples[(item_group(t.key), t.horizon)].append((x, math.log(t.actual / last)))
    model.fit(samples)
    return train_tasks


def run_backtest(
    series: dict[SeriesKey, list[DailyAggregate]],
    *,
    train_end: date,
    test_end: date,
    horizons: Sequence[int],
    lag: int,
    candidate: bool = False,
) -> dict[str, Any]:
    """One lag. With ``candidate`` the ridge candidate is fitted under the same cutoffs and
    scored next to the baselines, and per-combination common-cohort metrics are added."""
    histories = {k: SeriesHistory(v) for k, v in series.items()}
    persistence = Persistence()
    roll_mean = RollingObserved("mean")
    roll_median = RollingObserved("median")
    seasonal = SeasonalNaive()
    reversion = MeanReversion(persistence=persistence, rolling=roll_mean)

    test_start = train_end + timedelta(days=1)
    label_cutoff = fit_label_cutoff(test_start, lag)
    train_start = train_window_start(train_end)

    # --- fit on the declared 3-year window, labels available at the first test origin ------
    train_tasks = fit_mean_reversion(
        reversion, series, histories, horizons, lag, label_cutoff, train_start
    )

    ridge = RidgeLogRatio(persistence=persistence, rolling=roll_mean) if candidate else None
    if ridge is not None:
        fit_mean_reversion(ridge, series, histories, horizons, lag, label_cutoff, train_start)

    # --- evaluate ---------------------------------------------------------------------
    tasks = make_tasks(series, horizons, lag, test_start, test_end, test_start)
    if any(t.cutoff < label_cutoff for t in tasks):
        raise AssertionError("TEST_ORIGIN_BEFORE_FIT_LABELS_AVAILABLE")
    names = [persistence.name, roll_mean.name, roll_median.name, seasonal.name, reversion.name]
    if ridge is not None:
        names.append(ridge.name)
    preds: list[dict[str, float | None]] = []
    for t in tasks:
        view = histories[t.key].until(t.cutoff)
        group = (item_group(t.key), t.horizon)
        preds.append(
            {
                persistence.name: persistence.predict(view, t.target),
                roll_mean.name: roll_mean.predict(view, t.target),
                roll_median.name: roll_median.predict(view, t.target),
                seasonal.name: seasonal.predict(view, t.target),
                reversion.name: reversion.predict_group(view, t.target, group),
            }
        )
        if ridge is not None:
            preds[-1][ridge.name] = ridge.predict_group(view, t.target, group)

    cells: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        cells[(item_group(t.key), t.horizon)].append(i)

    results: dict[str, dict[str, Any]] = {}
    better: dict[tuple[str, int], set[str]] = {}
    common_all: set[int] = set()
    for (group, h), idx in sorted(cells.items()):
        cell: dict[str, Any] = {"targets": len(idx), "models": {}}
        for m in names:
            own = [(preds[i][m], tasks[i].actual) for i in idx if preds[i][m] is not None]
            errs = [abs(p - a) for p, a in own]  # type: ignore[operator]
            cell["models"][m] = {
                "predicted": len(errs),
                "coverage": round(len(errs) / len(idx), 2),
                "mae_own_krw": _round_krw(_mae(errs)),
                "wape_own": wape(own),  # type: ignore[arg-type]
            }
        common = [i for i in idx if all(preds[i][m] is not None for m in names)]
        common_all.update(common)
        stable = []
        for i in common:
            last = histories[tasks[i].key].until(tasks[i].cutoff).last()
            if last is not None and last[2] == tasks[i].actual_markets:
                stable.append(i)
        cell["common"] = _cohort_metrics(common, tasks, preds, names)
        better[(group, h)] = models_beating_baseline(common, tasks, preds, names)
        stable_set = set(stable)
        for label, subset in (
            ("common_stable_markets", stable),
            ("common_changed_markets", [i for i in common if i not in stable_set]),
        ):
            cell[label] = {
                "n": len(subset),
                "mae_krw": {
                    m: _round_krw(_mae([abs(preds[i][m] - tasks[i].actual) for i in subset]))  # type: ignore[operator]
                    for m in names
                },
            }
        results.setdefault(group, {})[str(h)] = cell

    fitted = {
        f"{g}|h{h}": {
            "intercept": round(p.intercept, 4),
            "slope": round(p.slope, 4),
            "n_train": p.n_train,
        }
        for (g, h), p in sorted((reversion.params or {}).items())
    }
    out = {
        "lag_days": lag,
        "test_start": test_start.isoformat(),
        "fit_label_cutoff": label_cutoff.isoformat(),
        "fit_train_window": [train_start.isoformat(), label_cutoff.isoformat()],
        "train_targets": len(train_tasks),
        "test_tasks": len(tasks),
        "leakage_checks": leakage_checks(train_tasks, tasks, label_cutoff, test_start, train_start),
        "test_window_by_horizon": validation_window_by_horizon(
            tasks, horizons, test_start, test_end
        ),
        "scored_by_series": scored_by_series(
            sorted(series), horizons, [(t.key, t.horizon) for t in tasks], common_all
        ),
        "models": names,
        "fitted_mean_reversion": fitted,
        "results": results,
        "summary_groups_better_than_persistence": _summary(results, names, horizons, better),
    }
    if ridge is not None:
        out["fitted_ridge"] = {
            f"{g}|h{h}": {
                "intercept": round(p.intercept, 4),
                "coef_standardized": [round(c, 4) for c in p.coef],
                "n_train": p.n_train,
            }
            for (g, h), p in sorted((ridge.params or {}).items())
        }
        out["results_by_series"] = _results_by_series(
            sorted(series), horizons, tasks, preds, names, common_all
        )
    return out


def _results_by_series(
    series_keys: Sequence[SeriesKey],
    horizons: Sequence[int],
    tasks: list[Task],
    preds: list[dict[str, float | None]],
    names: list[str],
    common: set[int],
) -> dict[str, Any]:
    """Per combination x horizon: availability and metrics on the same common rows."""
    cells: dict[tuple[SeriesKey, int], list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        cells[(t.key, t.horizon)].append(i)
    out: dict[str, Any] = {}
    for key in series_keys:
        for h in horizons:
            idx = cells.get((key, h), [])
            out.setdefault(key.label(), {})[str(h)] = {
                "targets": len(idx),
                "predicted": {m: sum(1 for i in idx if preds[i][m] is not None) for m in names},
                "common": _cohort_metrics([i for i in idx if i in common], tasks, preds, names),
            }
    return out


def leakage_checks(
    train_tasks: list[Task],
    tasks: list[Task],
    label_cutoff: date,
    test_start: date,
    train_start: date | None = None,
) -> dict[str, Any]:
    """Recorded (not only asserted) temporal boundaries of one run.

    ``ok`` is True iff every fit label is ``<= fit_label_cutoff`` (and ``>= train_start`` when
    given), every test information cutoff is ``>= fit_label_cutoff``, every test origin is
    ``>= test_start`` and every task's information cutoff is strictly before its target.
    """
    train_min = min((t.target for t in train_tasks), default=None)
    train_max = max((t.target for t in train_tasks), default=None)
    cut_min = min((t.cutoff for t in tasks), default=None)
    origin_min = min((t.base for t in tasks), default=None)
    before = all(t.cutoff < t.target for t in train_tasks + tasks)
    ok = (
        before
        and (train_max is None or train_max <= label_cutoff)
        and (train_min is None or train_start is None or train_min >= train_start)
        and (cut_min is None or cut_min >= label_cutoff)
        and (origin_min is None or origin_min >= test_start)
    )
    return {
        "min_fit_label_date": None if train_min is None else train_min.isoformat(),
        "max_fit_label_date": None if train_max is None else train_max.isoformat(),
        "min_test_information_cutoff": None if cut_min is None else cut_min.isoformat(),
        "min_test_origin": None if origin_min is None else origin_min.isoformat(),
        "all_information_cutoffs_before_target": before,
        "ok": ok,
    }


def validation_window_by_horizon(
    tasks: list[Task], horizons: Sequence[int], test_start: date, test_end: date
) -> dict[str, Any]:
    """Effective validation window per horizon: origins must be ``>= test_start``, so the
    earliest possible target is ``test_start + h``; scored = observed TRADED targets only."""
    out: dict[str, Any] = {}
    for h in horizons:
        ts = [t.target for t in tasks if t.horizon == h]
        out[str(h)] = {
            "possible_targets": [
                (test_start + timedelta(days=h)).isoformat(),
                test_end.isoformat(),
            ],
            "first_scored_target": min(ts).isoformat() if ts else None,
            "last_scored_target": max(ts).isoformat() if ts else None,
            "scored_targets": len(ts),
        }
    return out


def _cohort_metrics(
    idx: list[int], tasks: list[Task], preds: list[dict[str, float | None]], names: list[str]
) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(idx), "regions": len({tasks[i].key.country_code for i in idx})}
    if idx:
        out["mean_actual_krw"] = round(fmean(tasks[i].actual for i in idx))
    base_err = {i: abs(preds[i][BASELINE] - tasks[i].actual) for i in idx}  # type: ignore[operator]
    base_mae = _mae(list(base_err.values()))
    by_region: dict[str, list[int]] = defaultdict(list)
    for i in idx:
        by_region[tasks[i].key.country_code].append(i)
    models: dict[str, Any] = {}
    for m in names:
        err = {i: abs(preds[i][m] - tasks[i].actual) for i in idx}  # type: ignore[operator]
        mae = _mae(list(err.values()))
        entry: dict[str, Any] = {
            "mae_krw": _round_krw(mae),
            "rel_mae_vs_persistence": _ratio(mae, base_mae),
            "wape_common": wape([(preds[i][m], tasks[i].actual) for i in idx]),  # type: ignore[misc]
        }
        if m != BASELINE:
            entry["wins"] = sum(1 for i in idx if err[i] < base_err[i])
            entry["losses"] = sum(1 for i in idx if err[i] > base_err[i])
            entry["ties"] = sum(1 for i in idx if err[i] == base_err[i])
            entry["regions_better"] = sum(
                1
                for r in by_region.values()
                if fmean(err[i] for i in r) < fmean(base_err[i] for i in r)
            )
        models[m] = entry
    out["models"] = models
    return out


def models_beating_baseline(
    idx: list[int], tasks: list[Task], preds: list[dict[str, float | None]], names: list[str]
) -> set[str]:
    """Models whose **unrounded** common-cohort MAE is strictly below persistence's.

    The reported ``rel_mae_vs_persistence`` is rounded to 2 decimals, so it must not decide
    "better": a true ratio of 0.9951 shows as 1.00 while 0.9949 shows as 0.99.
    """
    if not idx:
        return set()
    base = fmean(abs(preds[i][BASELINE] - tasks[i].actual) for i in idx)  # type: ignore[operator]
    return {
        m
        for m in names
        if m != BASELINE and fmean(abs(preds[i][m] - tasks[i].actual) for i in idx) < base  # type: ignore[operator]
    }


def _summary(
    results: dict[str, Any],
    names: list[str],
    horizons: Sequence[int],
    better: dict[tuple[str, int], set[str]],
) -> dict[str, Any]:
    """Unit-free summary: count of item groups where a model beats persistence (common cohort).

    "Beats" compares unrounded MAEs (``better``), never the rounded reported ratio.
    """
    out: dict[str, Any] = {}
    for h in horizons:
        per_model: dict[str, str] = {}
        for m in names:
            if m == BASELINE:
                continue
            n_better = compared = 0
            for group, by_h in results.items():
                cell = by_h.get(str(h))
                if not cell or not cell["common"]["n"]:
                    continue
                compared += 1
                if m in better[(group, h)]:
                    n_better += 1
            per_model[m] = f"{n_better}/{compared}"
        out[str(h)] = per_model
    return out


def run_experiment(
    snapshot_dir: Path,
    *,
    train_end: date = DEFAULT_TRAIN_END,
    test_end: date = DEFAULT_TEST_END,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    lags: Sequence[int] = DEFAULT_LAGS,
    candidate: bool = False,
) -> dict[str, Any]:
    snap = load_snapshot(snapshot_dir)
    series = aggregate(snap.rows)
    if test_end <= train_end:
        raise ValueError("TEST_END_NOT_AFTER_TRAIN_END")
    runs = [
        run_backtest(
            series,
            train_end=train_end,
            test_end=test_end,
            horizons=horizons,
            lag=lag,
            candidate=candidate,
        )
        for lag in lags
    ]
    after = snapshot_hashes(snapshot_dir)
    if after != snap.file_sha256:
        raise SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")
    test_start = train_end + timedelta(days=1)
    test_days: dict[str, Counter[str]] = {}
    for key, aggs in series.items():
        c = test_days.setdefault(item_group(key), Counter(traded_days=0, missing_days=0))
        for a in aggs:
            if test_start <= a.obs_date <= test_end:
                c["source_days"] += 1
                c["missing_days" if a.status == STATUS_MISSING else "traded_days"] += 1
    result = {
        "experiment_schema": EXPERIMENT_SCHEMA,
        "experiment_id": EXPERIMENT_ID,
        "package_version": __version__,
        "input": {
            "snapshot_id": snap.snapshot_id,
            "file_sha256": snap.file_sha256,
            "market_rows": len(snap.rows),
            "unchanged_after_run": True,
        },
        "rules": {
            "region_rule_version": RULE_VERSION,
            "region_rule": "median of VALID market prices per region+item+variety+grade+unit+date; "
            "UNKNOWN-code markets included unmerged; DASH counted, never 0, never in median; "
            "all-DASH date -> price null, MISSING; no row for dates without source rows",
            "target": "observed TRADED region daily median (empirical, market set varies); "
            "MISSING and no-source days are not scored",
            "availability_assumption": "observation of day d usable from base date d+lag "
            "(date-level, inclusive; historical replay assumption; actual publication/revision "
            "times unknown)",
            "split": f"train period {train_window_start(train_end).isoformat()} to "
            f"{train_end.isoformat()} (3 calendar years); test targets and origins in "
            f"[{test_start.isoformat()}, {test_end.isoformat()}]; fitted model uses only "
            f"targets <= {test_start.isoformat()} - lag (labels available at the first test "
            "origin) and no observation before the train period start (labels and features), "
            "see runs[].fit_train_window; baseline forecasts read history up to each cutoff "
            "(not capped; with these windows they never reach before the train period start "
            "except a stale last value that persistence rejects)",
            "horizons_days": list(horizons),
            "primary_lag_days": lags[0],
            "models": {
                "persistence": "last observed aggregate at cutoff, abstain if older than 7 days",
                "rolling_mean_28d": "mean of observed aggregates in the 28 days ending at "
                "cutoff, >=3 obs",
                "rolling_median_28d": "median of the same window, >=3 obs",
                "seasonal_naive_52w": "observed aggregate nearest target-364d within +-3 days",
                "mean_reversion_fitted": "last*exp(a+b*log(last/rolling_mean_28d)), OLS per item "
                "group+horizon (regions pooled), fit once on targets in fit_train_window "
                "(features also from that window only), >=30 samples",
            },
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "data": data_summary(series),
        "test_period_days": {g: dict(sorted(c.items())) for g, c in sorted(test_days.items())},
        "series_coverage": series_coverage(series, train_end=train_end, test_end=test_end),
        "runs": runs,
    }
    if candidate:
        result["experiment_id"] = CANDIDATE_EXPERIMENT_ID
        result["rules"]["models"]["ridge_candidate"] = (
            "last*exp(ridge on log(last/mean28), log(last/mean of 3 latest obs in 28d), "
            "sin/cos target day of year), standardized features, penalty 1.0 fixed in advance, "
            "per item group+horizon (regions pooled), same fit window, label cutoff, >=30 "
            "samples and abstention as mean_reversion_fitted"
        )
    return result


METRIC_DEFINITIONS: dict[str, Any] = {
    "wape": {
        "version": WAPE_VERSION,
        "formula": "sum(abs(predicted - actual)) / sum(abs(actual))",
        "scope": "one item group (item identity + price unit) x horizon x lag; never pooled "
        "across item groups or units",
        "value": f"ratio (not percent), computed from unrounded predictions and actuals, then "
        f"rounded with Python round() to {WAPE_DECIMALS} decimals; percent = ratio x 100",
        "samples": {
            "wape_common": "results[group][h].common.models[m]: the common cohort where every "
            "model forecasts; n = common.n, identical for all models (comparable across models)",
            "wape_own": "results[group][h].models[m]: that model's own non-abstaining targets; "
            "n = predicted, differs per model (not comparable across models)",
        },
        "denominator": "sum_abs_actual_krw = math.fsum(abs(actual)) as a float, exactly the "
        "value the ratio is divided by; not rounded to KRW (half-KRW region medians are kept, "
        "a tiny positive sum is never shown as 0); 0.0 only for an exact zero sum, null for an "
        "empty sample; JSON uses the shortest round-trip repr",
        "null_rules": {
            WAPE_EMPTY: "n = 0: ratio null, sum_abs_actual_krw null; no performance claim",
            WAPE_ZERO_DENOMINATOR: "n > 0 and sum(abs(actual)) == 0 exactly: ratio null "
            "(no epsilon, no substitute value)",
        },
        "note": "on one sample the WAPE ratio between two models equals their MAE ratio; "
        "WAPE adds a scale-free level, not new ranking information",
    }
}


def dump_json(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


SHORT = {
    "persistence": "persist",
    "rolling_mean_28d": "mean28",
    "rolling_median_28d": "med28",
    "seasonal_naive_52w": "seas52w",
    "mean_reversion_fitted": "mrev",
    "ridge_candidate": "ridge",
}


def _fmt(subset: dict[str, Any]) -> str:
    mae = subset["mae_krw"][BASELINE]
    return f"{'—' if mae is None else mae} ({subset['n']})"


def render_markdown(result: dict[str, Any]) -> str:
    """Deterministic aggregate tables (no row-level data)."""
    lines: list[str] = [
        f"# {result['experiment_id']} — generated tables",
        "",
        f"snapshot `{result['input']['snapshot_id']}`, "
        f"rule `{result['rules']['region_rule_version']}`, package {result['package_version']}. "
        "MAE in KRW per item unit; never pooled across units.",
        "",
    ]
    if "series_coverage" in result:
        lines += _coverage_table(result)
    for run in result["runs"]:
        lag = run["lag_days"]
        names = run["models"]
        lines += [f"## availability lag {lag} day(s)", ""]
        lines += [
            f"Fitted model labels: targets <= {run['fit_label_cutoff']} "
            f"(available at the first test origin {run['test_start']}); "
            f"{run['train_targets']} training tasks.",
            "",
        ]
        if "fit_train_window" in run:
            lines += [
                f"Fit window (labels and features): {run['fit_train_window'][0]} – "
                f"{run['fit_train_window'][1]}; older observations are not used by the fit.",
                "",
            ]
        if "leakage_checks" in run:
            lc = run["leakage_checks"]
            lines += [
                f"Leakage boundaries: max fit label {lc['max_fit_label_date']}, "
                f"min test information cutoff {lc['min_test_information_cutoff']}, "
                f"min test origin {lc['min_test_origin']}, all cutoffs before target "
                f"{lc['all_information_cutoffs_before_target']} -> ok {lc['ok']}.",
                "",
                "| h | possible targets | first / last scored | scored |",
                "| --- | --- | --- | --- |",
            ]
            for h, w in run["test_window_by_horizon"].items():
                lines.append(
                    f"| {h} | {w['possible_targets'][0]} – {w['possible_targets'][1]} | "
                    f"{w['first_scored_target'] or '—'} / {w['last_scored_target'] or '—'} | "
                    f"{w['scored_targets']} |"
                )
            lines.append("")
            hs = list(run["test_window_by_horizon"])
            lines += [
                "Per combination: test targets / common scoring set n, by horizon.",
                "",
                "| combination | " + " | ".join(f"h{h}" for h in hs) + " |",
                "| --- |" + " --- |" * len(hs),
            ]
            for label, by_h in run["scored_by_series"].items():
                lines.append(
                    f"| {label} | "
                    + " | ".join(f"{by_h[h]['targets']} / {by_h[h]['common_n']}" for h in hs)
                    + " |"
                )
            lines.append("")
        if "results_by_series" in run:
            lines += _series_metrics_table(run["results_by_series"], names)
        lines += ["Groups (item units) where model MAE < persistence on the common cohort:", ""]
        lines += ["| h | " + " | ".join(SHORT[m] for m in names if m != BASELINE) + " |"]
        lines += ["| --- |" + " --- |" * (len(names) - 1)]
        for h, per in run["summary_groups_better_than_persistence"].items():
            lines += [f"| {h} | " + " | ".join(per[m] for m in names if m != BASELINE) + " |"]
        lines.append("")
        for group, by_h in run["results"].items():
            lines += [f"### {group}", ""]
            lines += [
                "| h | targets | common n (regions) | mean actual | "
                + " | ".join(f"{SHORT[m]} cov / MAE own / MAE common (rel)" for m in names)
                + " | persist MAE same / changed market set (n) |",
                "| --- | --- | --- | --- |" + " --- |" * len(names) + " --- |",
            ]
            for h, cell in by_h.items():
                com = cell["common"]
                parts = []
                for m in names:
                    own = cell["models"][m]
                    cm = com["models"][m]
                    rel = (
                        ""
                        if cm["rel_mae_vs_persistence"] is None
                        else f" ({cm['rel_mae_vs_persistence']:.2f})"
                    )
                    mae_c = "—" if cm["mae_krw"] is None else str(cm["mae_krw"])
                    mae_o = "—" if own["mae_own_krw"] is None else str(own["mae_own_krw"])
                    parts.append(f"{own['predicted']}/{cell['targets']} / {mae_o} / {mae_c}{rel}")
                mean_act = com.get("mean_actual_krw", "—")
                lines.append(
                    f"| {h} | {cell['targets']} | {com['n']} ({com['regions']}) | {mean_act} | "
                    + " | ".join(parts)
                    + f" | {_fmt(cell['common_stable_markets'])}"
                    + f" / {_fmt(cell['common_changed_markets'])} |"
                )
            lines.append("")
            lines += _wape_table(by_h, names)
    return "\n".join(lines).rstrip("\n") + "\n"


def _coverage_table(result: dict[str, Any]) -> list[str]:
    cov = result["series_coverage"]
    years = " / ".join(f"{s}–{e}" for s, e in cov["train_year_windows"])
    lines = [
        "## per-combination split coverage",
        "",
        f"Train years: {years}. Test: {cov['test_window'][0]}–{cov['test_window'][1]}. "
        "Observed TRADED days; MISSING = every market '-'. "
        f"Window presence counts: {cov['window_presence_counts']}. "
        f"Window presence is {cov['window_presence_note']}. "
        "'before window' = observations older than the train window, not used by the fit.",
        "",
        "| combination | train days by year | train / test days | test missing | "
        "test months | max gap train / test | before window | window presence |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, c in cov["combinations"].items():
        months = ",".join(str(m) for m in c["test_months_observed"]) or "—"
        support = c["window_presence"]
        if c["empty_windows"]:
            support += " (empty: " + ",".join(c["empty_windows"]) + ")"
        lines.append(
            f"| {label} | {'/'.join(str(n) for n in c['train_traded_days_by_year'])} | "
            f"{c['train_traded_days']} / {c['test_traded_days']} | {c['test_missing_days']} | "
            f"{months} | {c['train_max_gap_days'] or '—'} / {c['test_max_gap_days'] or '—'} | "
            f"{c['traded_days_before_train_window']} | {support} |"
        )
    lines.append("")
    return lines


def _series_metrics_table(by_series: dict[str, Any], names: list[str]) -> list[str]:
    lines = [
        "Per combination on the common rows: MAE KRW / WAPE % by model.",
        "",
        "| combination | h | targets | common n | " + " | ".join(SHORT[m] for m in names) + " |",
        "| --- | --- | --- | --- |" + " --- |" * len(names),
    ]
    for label, by_h in by_series.items():
        for h, cell in by_h.items():
            parts = []
            for m in names:
                entry = cell["common"]["models"][m]
                ratio = entry["wape_common"]["ratio"]
                parts.append("—" if ratio is None else f"{entry['mae_krw']} / {ratio * 100:.2f}")
            lines.append(
                f"| {label} | {h} | {cell['targets']} | {cell['common']['n']} | "
                + " | ".join(parts)
                + " |"
            )
    lines.append("")
    return lines


def _fmt_wape(w: dict[str, Any]) -> str:
    if w["ratio"] is None:
        return f"— {w['null_reason']} (n={w['n']})"
    return f"{w['ratio'] * 100:.2f}% (n={w['n']})"


def _wape_table(by_h: dict[str, Any], names: list[str]) -> list[str]:
    lines = [
        f"WAPE ({WAPE_VERSION}; percent = ratio x 100 from the ratio rounded to {WAPE_DECIMALS} "
        "decimals). Left: common cohort (same n for all models, comparable). Right: the "
        "model's own coverage (n differs per model, not comparable across models).",
        "",
        "| h | " + " | ".join(f"{SHORT[m]} WAPE common / own" for m in names) + " |",
        "| --- |" + " --- |" * len(names),
    ]
    for h, cell in by_h.items():
        parts = [
            f"{_fmt_wape(cell['common']['models'][m]['wape_common'])} / "
            f"{_fmt_wape(cell['models'][m]['wape_own'])}"
            for m in names
        ]
        lines.append(f"| {h} | " + " | ".join(parts) + " |")
    lines.append("")
    return lines
