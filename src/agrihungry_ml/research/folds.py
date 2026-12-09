"""Rolling-origin folds, the sealed final-check window and the forecasting task table."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from agrihungry_ml.research.panel import Panel

HORIZONS = (1, 7, 14, 28)
LAG = 1
ELIG_MAX_AGE = 7  # persistence abstains if the last observation is older (legacy rule)
ELIG_MIN_OBS28 = 3

# Search windows: 9 non-overlapping 3-month test windows, 2024-03-01 .. 2026-05-31.
SEARCH_END = date(2026, 5, 31)
# Sealed final-check window: the last 6 months of the earlier single test year
# (2025-11-30 .. 2026-11-29). Read once, only for the top candidates.
FINAL_START = date(2026, 6, 1)
FINAL_END = date(2026, 11, 29)
LEGACY_TEST = (date(2025, 11, 30), date(2026, 11, 29))  # reproduction only, never for selection


@dataclass(frozen=True)
class Fold:
    name: str
    test_start: date
    test_end: date

    @property
    def info_date(self) -> date:
        """Last day whose data may influence anything fitted for this fold."""
        return self.test_start - timedelta(days=1)


def _add_months(d: date, m: int) -> date:
    y, mo = divmod(d.month - 1 + m, 12)
    return date(d.year + y, mo + 1, 1)


def search_folds(first: date = date(2024, 3, 1), months: int = 3, n: int = 9) -> list[Fold]:
    out = []
    for i in range(n):
        s = _add_months(first, months * i)
        e = _add_months(s, months) - timedelta(days=1)
        out.append(Fold(f"F{i + 1}", s, e))
    if out[-1].test_end > SEARCH_END:
        raise ValueError("SEARCH_FOLD_REACHES_FINAL_WINDOW")
    return out


def final_fold() -> Fold:
    return Fold("FINAL", FINAL_START, FINAL_END)


def legacy_fold() -> Fold:
    return Fold("LEGACY", *LEGACY_TEST)


@dataclass
class Tasks:
    """Test (or train) tasks as parallel arrays; ``cut`` = base - lag, all day indexes."""

    s: np.ndarray
    h: np.ndarray
    target: np.ndarray
    cut: np.ndarray

    def __len__(self) -> int:
        return len(self.s)

    def take(self, m: np.ndarray) -> Tasks:
        return Tasks(self.s[m], self.h[m], self.target[m], self.cut[m])


def make_tasks(
    panel: Panel, horizons, lag: int, t_lo: date, t_hi: date, origin_min: date | None
) -> Tasks:
    """Observed targets in [t_lo, t_hi]; base = target - h must be >= origin_min."""
    lo, hi = panel.idx(t_lo), min(panel.idx(t_hi), panel.n_days - 1)
    om = None if origin_min is None else panel.idx(origin_min)
    ss, hh, tt = [], [], []
    for h in horizons:
        s, t = np.nonzero(~np.isnan(panel.price[:, max(lo, 0) : hi + 1]))
        t = t + max(lo, 0)
        keep = (t - h - lag) >= 0
        if om is not None:
            keep &= (t - h) >= om
        ss.append(s[keep])
        tt.append(t[keep])
        hh.append(np.full(keep.sum(), h))
    s, t, h = np.concatenate(ss), np.concatenate(tt), np.concatenate(hh)
    order = np.lexsort((t, h, s))
    s, t, h = s[order], t[order], h[order]
    return Tasks(s, h, t, t - h - lag)


def weekly_grid(panel: Panel, tasks: Tasks) -> np.ndarray:
    """Mask of tasks whose base day is on the fixed weekly origin grid (family stage)."""
    base = tasks.cut + LAG
    return (base % 7) == 0
