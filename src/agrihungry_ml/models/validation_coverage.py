"""Per-combination validation coverage for the chronological split (SCRUM-67/43, offline).

A *combination* is one series: region + item identity (category/item/kind/rank) + unit. For
each combination this reports what the calendar split actually contains, so "3-year training
and latest 1-year validation" can be judged per combination instead of assumed:

* the three training years are anniversary windows ending at ``train_end``
  (``(train_end - k years, train_end - (k-1) years]`` for k = 3, 2, 1); the validation window is
  ``[train_end + 1, test_end]``. Feb 29 anniversaries fall back to Feb 28.
* counts are observed region daily aggregates (``TRADED``) and ``MISSING`` days (every market
  ``-``). Days without source rows are neither (no calendar filling), so they appear only as
  gaps.
* ``window_presence`` only describes presence, it is **not** an eligibility or sufficiency
  verdict: ``OBSERVED_IN_EVERY_WINDOW`` when every training year and the validation window
  contain at least one TRADED day (a single day is enough), otherwise ``EMPTY_WINDOW_PRESENT``
  with the empty windows listed. A combination with one observation per year carries the
  first label. Density, seasonality (``test_months_observed``) and the longest gap are reported
  next to it; no minimum or eligibility rule is defined here (that is a team decision).
* ``traded_days_before_train_window`` counts observations older than the declared window.
  The backtest's fitted model does not use them (labels nor features, see
  ``backtest.fit_mean_reversion``); they are reported so the excluded history is visible.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from itertools import pairwise
from typing import Any

from agrihungry_ml.preprocessing.region_daily import (
    STATUS_MISSING,
    STATUS_TRADED,
    DailyAggregate,
    SeriesKey,
)

TRAIN_YEARS = 3
PRESENCE_ALL = "OBSERVED_IN_EVERY_WINDOW"
PRESENCE_GAP = "EMPTY_WINDOW_PRESENT"
PRESENCE_NOTE = (
    "descriptive only: OBSERVED_IN_EVERY_WINDOW means >= 1 TRADED day in each of the 3 train "
    "years and in the test window (one day suffices); it is not an eligibility, sufficiency or "
    "quality verdict"
)


def years_before(day: date, years: int) -> date:
    """Same calendar day ``years`` earlier; Feb 29 maps to Feb 28."""
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


def train_year_windows(train_end: date, years: int = TRAIN_YEARS) -> list[tuple[date, date]]:
    """Inclusive ``(start, end)`` anniversary windows, oldest first, the last ending at
    ``train_end``."""
    out = []
    for k in range(years, 0, -1):
        start = years_before(train_end, k) + timedelta(days=1)
        end = years_before(train_end, k - 1)
        out.append((start, end))
    return out


def train_window_start(train_end: date, years: int = TRAIN_YEARS) -> date:
    """First day of the declared training window (``years`` calendar years ending at
    ``train_end``, inclusive)."""
    return years_before(train_end, years) + timedelta(days=1)


def _max_gap(days: list[date]) -> int | None:
    """Largest step in calendar days between consecutive observed dates (None if < 2)."""
    if len(days) < 2:
        return None
    return max((b - a).days for a, b in pairwise(days))


def series_coverage(
    series: dict[SeriesKey, list[DailyAggregate]],
    *,
    train_end: date,
    test_end: date,
) -> dict[str, Any]:
    if test_end <= train_end:
        raise ValueError("TEST_END_NOT_AFTER_TRAIN_END")
    windows = train_year_windows(train_end)
    train_start = windows[0][0]
    test_start = train_end + timedelta(days=1)
    combos: dict[str, Any] = {}
    for key in sorted(series):
        aggs = series[key]
        traded = [a.obs_date for a in aggs if a.status == STATUS_TRADED]
        missing = [a.obs_date for a in aggs if a.status == STATUS_MISSING]
        per_year = [sum(1 for d in traded if s <= d <= e) for s, e in windows]
        test_traded = [d for d in traded if test_start <= d <= test_end]
        test_missing = sum(1 for d in missing if test_start <= d <= test_end)
        train_traded = [d for d in traded if train_start <= d <= train_end]
        empty = [f"train_year_{i + 1}" for i, n in enumerate(per_year) if n == 0]
        if not test_traded:
            empty.append("test")
        combos[key.label()] = {
            "region": key.country_code,
            "item_key": key.item_key,
            "unit": key.unit,
            "first_traded": traded[0].isoformat() if traded else None,
            "last_traded": traded[-1].isoformat() if traded else None,
            "traded_days_before_train_window": sum(1 for d in traded if d < train_start),
            "train_traded_days": len(train_traded),
            "train_traded_days_by_year": per_year,
            "train_missing_days": sum(1 for d in missing if train_start <= d <= train_end),
            "train_max_gap_days": _max_gap(train_traded),
            "test_traded_days": len(test_traded),
            "test_missing_days": test_missing,
            "test_months_observed": sorted({d.month for d in test_traded}),
            "test_max_gap_days": _max_gap(test_traded),
            "window_presence": PRESENCE_GAP if empty else PRESENCE_ALL,
            "empty_windows": empty,
        }
    return {
        "definition": "combination = region + item identity + unit; train years are "
        "anniversary windows ending at train_end; counts are observed TRADED / MISSING region "
        "daily aggregates (no calendar filling); traded_days_before_train_window are excluded "
        "from the fitted model",
        "window_presence_note": PRESENCE_NOTE,
        "train_year_windows": [[s.isoformat(), e.isoformat()] for s, e in windows],
        "test_window": [test_start.isoformat(), test_end.isoformat()],
        "combinations": combos,
        "window_presence_counts": {
            s: sum(1 for c in combos.values() if c["window_presence"] == s)
            for s in (PRESENCE_ALL, PRESENCE_GAP)
        },
    }


def scored_by_series(
    series_keys: Sequence[SeriesKey],
    horizons: Sequence[int],
    task_keys: Sequence[tuple[SeriesKey, int]],
    common: set[int],
) -> dict[str, dict[str, dict[str, int]]]:
    """Per combination x horizon: test targets and how many are in the common scoring set.

    ``task_keys[i]`` is ``(series key, horizon)`` of test task ``i``; ``common`` holds the task
    indices every model forecast. Every combination and horizon is present (explicit zeros).
    """
    out = {
        k.label(): {str(h): {"targets": 0, "common_n": 0} for h in horizons} for k in series_keys
    }
    for i, (key, h) in enumerate(task_keys):
        cell = out[key.label()][str(h)]
        cell["targets"] += 1
        if i in common:
            cell["common_n"] += 1
    return out
