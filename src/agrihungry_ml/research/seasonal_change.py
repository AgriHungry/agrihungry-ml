"""How the price moved over the same span in earlier years (``seas_chg``, SCRUM-127).

For information cutoff ``c`` and target day ``T`` and each past year ``y`` = 1, 2, 3 the log change
from the price near ``c - 364y`` to the price near ``T - 364y`` is taken per region of the item
("near" = the closest observation within 3 days, ties: earlier). A year's value is the median over
the regions that have both observations; ``seas_chg`` is the mean over the usable years and
``seas_years`` their number (0..3; ``seas_chg`` is missing with 0). Nothing dated after ``c`` is
read.

Offline research only: no service model uses it. It failed the adoption rules of
docs/scrum127-forecast-improvements.md (also on the sealed window).
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from statistics import fmean, median

from agrihungry_ml.models.boosting import FeatureContext, item_group_id
from agrihungry_ml.preprocessing.region_daily import SeriesKey

SEASONAL_FEATURES = ("seas_chg", "seas_years")
YEARS = (1, 2, 3)
YEAR_DAYS = 364  # 52 weeks: the same weekday
TOLERANCE_DAYS = 3


class SeasonalChange:
    """``values(key, cutoff, target)``; the result is shared by all regions of an item."""

    def __init__(self, ctx: FeatureContext) -> None:
        self._ctx = ctx
        self._cache: dict[tuple[str, date, date], tuple[float, float]] = {}

    def values(self, key: SeriesKey, cutoff: date, target: date) -> list[float]:
        """``[seas_chg, seas_years]`` in ``SEASONAL_FEATURES`` order."""
        cache_key = (item_group_id(key), cutoff, target)
        found = self._cache.get(cache_key)
        if found is None:
            found = self._cache[cache_key] = self._compute(key, cutoff, target)
        return list(found)

    def _compute(self, key: SeriesKey, cutoff: date, target: date) -> tuple[float, float]:
        views = [self._ctx.histories[k].until(cutoff) for k in (key, *self._ctx.peers[key])]
        yearly: list[float] = []
        for y in YEARS:
            shift = timedelta(days=YEAR_DAYS * y)
            start, end = cutoff - shift, target - shift
            # a later day would be information the forecast does not have
            if max(start, end) > cutoff:
                raise AssertionError("SEASONAL_WINDOW_AFTER_CUTOFF")
            changes = []
            for view in views:
                before = view.nearest(start, TOLERANCE_DAYS)
                after = view.nearest(end, TOLERANCE_DAYS)
                if before is not None and after is not None and before > 0 and after > 0:
                    changes.append(math.log(after / before))
            if changes:
                yearly.append(median(changes))
        return (fmean(yearly) if yearly else math.nan), float(len(yearly))
