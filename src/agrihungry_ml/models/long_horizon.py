"""Weekly long-horizon post-hoc evaluation of persistence vs seasonal naive (SCRUM-69, offline).

Design (approved direction: 3-year history / latest 1-year chronological post-hoc evaluation):

* same frozen snapshot, region rule and test targets as the SCRUM-68/69 comparison: observed
  ``TRADED`` region daily aggregates in ``[train_end + 1, test_end]``; ``MISSING`` and
  no-source days are never scored.
* horizons ``h = 7, 14, ..., 364`` (weekly) and ``365``. Origin ``base = target - h``,
  information cutoff ``base - lag``. Unlike the short-horizon backtest, the origin may lie in
  the 3-year history window: both models are **unfitted**, so no parameter is estimated from
  the evaluation year and only observations ``<= cutoff`` (strictly before the target) are read.
  History is capped to the declared window ``[train_window_start, ...]``; origins must be on or
  after the window start.
* models are reused unchanged from :mod:`baselines` (``Persistence`` 7-day staleness limit,
  ``SeasonalNaive`` nearest observation to ``target - 364`` within +-3 days). Because the
  history view stops at the cutoff, seasonal naive can only read part of its +-3 day window
  once ``h + lag > 361`` and none of it once ``h + lag > 367`` (for example h=365 with lag 3).
* metrics per item group (identity + unit, never pooled across units) and horizon on the
  common cohort where both models forecast; plus horizon bands (pooled common rows) and a fixed
  target cohort scored by both models at **every** horizon.

This is an offline experiment only: it does not change the short-horizon default, the
forecast artifact, prediction intervals or any service path.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models.baselines import Persistence, SeasonalNaive, SeriesHistory
from agrihungry_ml.models.validation_coverage import train_window_start
from agrihungry_ml.preprocessing.region_daily import (
    RULE_VERSION,
    DailyAggregate,
    SeriesKey,
    aggregate,
)

EXPERIMENT_ID = "scrum69-long-horizon-v1"
NO_TASKS = "NO_TASKS"
LONG_HORIZONS: tuple[int, ...] = (*range(7, 365, 7), 365)
HORIZON_BANDS: tuple[tuple[int, int], ...] = (
    (7, 28),
    (35, 91),
    (98, 182),
    (189, 273),
    (280, 364),
    (365, 365),
)


def _band_label(band: tuple[int, int]) -> str:
    lo, hi = band
    return f"h{lo}" if lo == hi else f"h{lo}-{hi}"


def _bands_for(horizons: Sequence[int]) -> list[tuple[int, int]]:
    """Declared bands that contain at least one requested horizon (fixed in advance)."""
    return [b for b in HORIZON_BANDS if any(b[0] <= h <= b[1] for h in horizons)]


def _pair_metrics(
    idx: list[int], tasks: list[bt.Task], preds: list[dict[str, float | None]], names: list[str]
) -> dict[str, Any]:
    """MAE / WAPE of each model on rows ``idx`` (all models predicted on every row)."""
    out: dict[str, Any] = {"n": len(idx), "regions": len({tasks[i].key.country_code for i in idx})}
    maes: dict[str, float | None] = {}
    for m in names:
        errs = [abs(preds[i][m] - tasks[i].actual) for i in idx]  # type: ignore[operator]
        maes[m] = fmean(errs) if errs else None
        out[m] = {
            "mae_krw": None if maes[m] is None else round(maes[m]),  # type: ignore[arg-type]
            "wape": bt.wape([(preds[i][m], tasks[i].actual) for i in idx]),  # type: ignore[misc]
        }
    base = maes[bt.BASELINE]
    for m in names:
        if m != bt.BASELINE:
            out[m]["rel_mae_vs_persistence"] = bt._ratio(maes[m], base)
    return out


def leakage_checks(
    tasks: list[bt.Task], lag: int, window_start: date, test_start: date, test_end: date
) -> dict[str, Any]:
    """Recorded temporal boundaries. ``ok`` iff there is at least one task, every target is in
    the test window, every cutoff equals ``target - h - lag`` and is strictly before the target,
    and every origin is on or after the history window start. With zero tasks nothing was
    checked, so ``ok`` is False with ``NO_TASKS`` rather than vacuously True."""
    exact = all(t.cutoff == t.target - timedelta(days=t.horizon + lag) for t in tasks)
    before = all(t.cutoff < t.target for t in tasks)
    in_window = all(test_start <= t.target <= test_end for t in tasks)
    origin_min = min((t.base for t in tasks), default=None)
    origins_ok = origin_min is not None and origin_min >= window_start
    checked = bool(tasks)
    return {
        "tasks_checked": len(tasks),
        "history_window_start": window_start.isoformat(),
        "min_origin": None if origin_min is None else origin_min.isoformat(),
        "cutoff_equals_target_minus_h_minus_lag": checked and exact,
        "all_information_cutoffs_before_target": checked and before,
        "all_targets_in_test_window": checked and in_window,
        "ok": checked and exact and before and in_window and origins_ok,
        "not_ok_reason": None if checked else NO_TASKS,
    }


def run_long_horizon(
    series: dict[SeriesKey, list[DailyAggregate]],
    *,
    train_end: date,
    test_end: date,
    horizons: Sequence[int],
    lag: int,
) -> dict[str, Any]:
    """One lag: weekly long-horizon common-cohort comparison of persistence and seasonal naive."""
    window_start = train_window_start(train_end)
    test_start = train_end + timedelta(days=1)
    capped = {k: [a for a in v if a.obs_date >= window_start] for k, v in series.items()}
    histories = {k: SeriesHistory(v) for k, v in capped.items()}
    persistence = Persistence()
    seasonal = SeasonalNaive()
    names = [persistence.name, seasonal.name]

    tasks = bt.make_tasks(capped, horizons, lag, test_start, test_end, window_start)
    preds: list[dict[str, float | None]] = []
    for t in tasks:
        view = histories[t.key].until(t.cutoff)
        preds.append(
            {
                persistence.name: persistence.predict(view, t.target),
                seasonal.name: seasonal.predict(view, t.target),
            }
        )
    common = {i for i, p in enumerate(preds) if all(p[m] is not None for m in names)}

    cells: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        cells[(bt.item_group(t.key), t.horizon)].append(i)
    groups = sorted({bt.item_group(k) for k in capped})

    by_horizon: dict[str, Any] = {}
    for g in groups:
        for h in horizons:
            idx = cells.get((g, h), [])
            com = [i for i in idx if i in common]
            by_horizon.setdefault(g, {})[str(h)] = {
                "targets": len(idx),
                "predicted": {m: sum(1 for i in idx if preds[i][m] is not None) for m in names},
                "common": bt._cohort_metrics(com, tasks, preds, names),
            }

    bands = _bands_for(horizons)
    by_band: dict[str, Any] = {}
    by_series_band: dict[str, Any] = {}
    for g in groups:
        for band in bands:
            idx = [
                i
                for h in horizons
                if band[0] <= h <= band[1]
                for i in cells.get((g, h), [])
                if i in common
            ]
            by_band.setdefault(g, {})[_band_label(band)] = _pair_metrics(idx, tasks, preds, names)
    series_cells: dict[tuple[SeriesKey, str], list[int]] = defaultdict(list)
    for i in sorted(common):
        t = tasks[i]
        for band in bands:
            if band[0] <= t.horizon <= band[1]:
                series_cells[(t.key, _band_label(band))].append(i)
    for key in sorted(capped):
        for band in bands:
            label = _band_label(band)
            by_series_band.setdefault(key.label(), {})[label] = _pair_metrics(
                series_cells.get((key, label), []), tasks, preds, names
            )

    # fixed target cohort: (series, target) scored by both models at every horizon
    hits: dict[tuple[SeriesKey, date], set[int]] = defaultdict(set)
    for i in common:
        hits[(tasks[i].key, tasks[i].target)].add(tasks[i].horizon)
    fixed_keys = {k for k, hs in hits.items() if len(hs) == len(horizons)}
    fixed: dict[str, Any] = {}
    for g in groups:
        entry: dict[str, Any] = {
            "targets": sum(1 for k, _ in fixed_keys if bt.item_group(k) == g),
            "regions": len({k.country_code for k, _ in fixed_keys if bt.item_group(k) == g}),
            "bands": {},
        }
        for band in bands:
            idx = [
                i
                for i in sorted(common)
                if bt.item_group(tasks[i].key) == g
                and band[0] <= tasks[i].horizon <= band[1]
                and (tasks[i].key, tasks[i].target) in fixed_keys
            ]
            entry["bands"][_band_label(band)] = _pair_metrics(idx, tasks, preds, names)
        fixed[g] = entry

    seasonal_window_truncated = sorted(h for h in horizons if h + lag > 361)
    return {
        "lag_days": lag,
        "test_window": [test_start.isoformat(), test_end.isoformat()],
        "tasks": len(tasks),
        "common_rows": len(common),
        "leakage_checks": leakage_checks(tasks, lag, window_start, test_start, test_end),
        "seasonal_naive_window_truncated_horizons": seasonal_window_truncated,
        "seasonal_naive_window_empty_horizons": sorted(h for h in horizons if h + lag > 367),
        "models": names,
        "by_horizon": by_horizon,
        "by_band": by_band,
        "by_series_band": by_series_band,
        "fixed_target_cohort": fixed,
    }


def run_experiment(
    snapshot_dir: Path,
    *,
    train_end: date = bt.DEFAULT_TRAIN_END,
    test_end: date = bt.DEFAULT_TEST_END,
    horizons: Sequence[int] = LONG_HORIZONS,
    lags: Sequence[int] = bt.DEFAULT_LAGS,
) -> dict[str, Any]:
    if test_end <= train_end:
        raise ValueError("TEST_END_NOT_AFTER_TRAIN_END")
    snap = bt.load_snapshot(snapshot_dir, require_str_snapshot_id=True)
    series = aggregate(snap.rows)
    runs = [
        run_long_horizon(series, train_end=train_end, test_end=test_end, horizons=horizons, lag=lag)
        for lag in lags
    ]
    if bt.snapshot_hashes(snapshot_dir) != snap.file_sha256:
        raise bt.SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")
    window_start = train_window_start(train_end)
    return {
        "experiment_schema": bt.EXPERIMENT_SCHEMA,
        "experiment_id": EXPERIMENT_ID,
        "package_version": __version__,
        "status": "OFFLINE_POST_HOC_EVALUATION_ONLY",
        "input": {
            "snapshot_id": snap.snapshot_id,
            "file_sha256": snap.file_sha256,
            "market_rows": len(snap.rows),
            "unchanged_after_run": True,
        },
        "rules": {
            "region_rule_version": RULE_VERSION,
            "target": "observed TRADED region daily median; MISSING and no-source days not scored",
            "availability_assumption": "observation of day d usable from base date d+lag "
            "(date-level replay assumption; publication/revision times unknown)",
            "split": f"history window {window_start.isoformat()} to {train_end.isoformat()} "
            f"(3 calendar years, observations before it dropped); test targets in "
            f"[{(train_end + timedelta(days=1)).isoformat()}, {test_end.isoformat()}]; origin = "
            "target - h, may lie in the history window (models are unfitted); cutoff = origin - "
            "lag; every forecast reads observations <= cutoff only",
            "horizons_days": list(horizons),
            "horizon_bands": [_band_label(b) for b in _bands_for(horizons)],
            "primary_lag_days": lags[0],
            "models": {
                "persistence": "last observed aggregate at cutoff, abstain if older than 7 days",
                "seasonal_naive_52w": "observed aggregate nearest target-364d within +-3 days, "
                "among observations <= cutoff only",
            },
            "cohorts": {
                "by_horizon": "per item group x h: rows where both models forecast",
                "by_band": "per item group x band: union of the by_horizon common rows of the "
                "band's horizons (overlapping targets counted once per horizon)",
                "fixed_target_cohort": "(series, target) pairs common at every horizon",
            },
        },
        "metric_definitions": bt.METRIC_DEFINITIONS,
        "data": bt.data_summary(series),
        "runs": runs,
    }


def _mae(cell: dict[str, Any], m: str) -> str:
    v = cell[m]["mae_krw"]
    return "—" if v is None else str(v)


def _wape_pct(w: dict[str, Any]) -> str:
    return "—" if w["ratio"] is None else f"{w['ratio'] * 100:.2f}"


def _dash(v: Any) -> str:
    return "—" if v is None else str(v)


def render_markdown(result: dict[str, Any]) -> str:
    """Deterministic aggregate tables (no row-level data)."""
    snap_id = result["input"]["snapshot_id"]
    rule = result["rules"]["region_rule_version"]
    lines = [
        f"# {result['experiment_id']} — generated tables",
        "",
        f"snapshot `{snap_id}`, rule `{rule}`, package {result['package_version']}. "
        "Offline post-hoc evaluation only. MAE in KRW per item unit; never pooled across units.",
        "",
    ]
    for run in result["runs"]:
        p, s = run["models"]
        lc = run["leakage_checks"]
        start, end = run["test_window"]
        lines += [
            f"## availability lag {run['lag_days']} day(s)",
            "",
            f"Test targets {start} – {end}; tasks {run['tasks']}, "
            f"common rows {run['common_rows']}. Leakage: min origin {lc['min_origin']} "
            f"(window start {lc['history_window_start']}), cutoff = target - h - lag "
            f"{lc['cutoff_equals_target_minus_h_minus_lag']}, all cutoffs before target "
            f"{lc['all_information_cutoffs_before_target']} -> ok {lc['ok']}. "
            "Seasonal naive window truncated at h "
            f"{run['seasonal_naive_window_truncated_horizons']}, "
            f"empty at h {run['seasonal_naive_window_empty_horizons']}.",
            "",
            "### horizon bands (common rows pooled over the band's horizons)",
            "",
            "| item group | band | n | regions | persist MAE / WAPE% | seas52w MAE / WAPE% | "
            "seas / persist |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for g, bands in run["by_band"].items():
            for b, c in bands.items():
                lines.append(
                    f"| {g} | {b} | {c['n']} | {c['regions']} | "
                    f"{_mae(c, p)} / {_wape_pct(c[p]['wape'])} | "
                    f"{_mae(c, s)} / {_wape_pct(c[s]['wape'])} | "
                    f"{_dash(c[s]['rel_mae_vs_persistence'])} |"
                )
        lines += [
            "",
            "### fixed target cohort (scored by both models at every horizon)",
            "",
            "| item group | targets (regions) | band | n | persist MAE | seas52w MAE |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for g, e in run["fixed_target_cohort"].items():
            for b, c in e["bands"].items():
                lines.append(
                    f"| {g} | {e['targets']} ({e['regions']}) | {b} | {c['n']} | {_mae(c, p)} | "
                    f"{_mae(c, s)} |"
                )
        lines += [""]
        for g, by_h in run["by_horizon"].items():
            lines += [
                f"### {g} by horizon",
                "",
                "| h | targets | predicted persist / seas | common n (regions) "
                "| persist MAE / WAPE% | seas52w MAE / WAPE% | seas / persist "
                "| seas wins / losses / ties |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for h, cell in by_h.items():
                com = cell["common"]
                cp, cs = com["models"][p], com["models"][s]
                pred = cell["predicted"]
                lines.append(
                    f"| {h} | {cell['targets']} | {pred[p]} / {pred[s]} | "
                    f"{com['n']} ({com['regions']}) | {_dash(cp['mae_krw'])} / "
                    f"{_wape_pct(cp['wape_common'])} | {_dash(cs['mae_krw'])} / "
                    f"{_wape_pct(cs['wape_common'])} | {_dash(cs['rel_mae_vs_persistence'])} | "
                    f"{cs['wins']} / {cs['losses']} / {cs['ties']} |"
                )
            lines.append("")
        band_labels = result["rules"]["horizon_bands"]
        lines += [
            "### per combination x band (common rows)",
            "",
            "| combination | " + " | ".join(band_labels) + " |",
            "| --- |" + " --- |" * len(band_labels),
        ]
        for label, bands in run["by_series_band"].items():
            cells = [f"{c['n']}: {_mae(c, p)} / {_mae(c, s)}" for c in bands.values()]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines += ["", "Cells: n: persistence MAE / seasonal naive MAE.", ""]
    return "\n".join(lines).rstrip("\n") + "\n"
