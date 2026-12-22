"""Dense daily panel of the region price series, with a hard upper date limit.

``load_panel(..., max_date)`` drops every row after ``max_date`` *before* aggregation, so the
search stage never holds the final-check window in memory (structural guarantee, see tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models.baselines import SeriesHistory
from agrihungry_ml.preprocessing.region_daily import STATUS_TRADED, SeriesKey, aggregate

REGION_GROUP = {  # administrative-region bundles (assumption, by province); see the doc
    "3111": "capital", "3112": "capital", "3138": "capital", "3145": "capital",
    "3211": "gangwon", "3214": "gangwon",
    "3311": "chungcheong", "3411": "chungcheong",
    "3511": "honam", "3613": "honam",
    "3711": "yeongnam", "3714": "yeongnam", "3814": "yeongnam",
    "3911": "jeju",
}  # fmt: skip
ITEM_NAMES = {"onion": 0, "apple": 1}


@dataclass
class Panel:
    start: date
    n_days: int
    keys: list[SeriesKey]
    price: np.ndarray  # (S, T) float, NaN where no TRADED observation
    item: np.ndarray  # (S,) item index
    region: list[str]
    item_names: list[str]
    sha256: dict[str, str]

    @property
    def end(self) -> date:
        return self.start + timedelta(days=self.n_days - 1)

    def idx(self, d: date) -> int:
        return (d - self.start).days

    def day(self, i: int) -> date:
        return self.start + timedelta(days=int(i))

    def groups(self) -> list[np.ndarray]:
        return [np.flatnonzero(self.item == i) for i in range(len(self.item_names))]

    def histories(self) -> dict[SeriesKey, SeriesHistory]:
        raise NotImplementedError  # legacy parity tests build histories from aggregates directly


def panel_from_rows(
    rows: list[dict[str, str]], max_date: date | None, sha: dict[str, str]
) -> Panel:
    if max_date is not None:
        rows = [r for r in rows if r["obs_date"] <= max_date.isoformat()]
    series = aggregate(rows)
    keys = sorted(series)
    traded = {k: [a for a in v if a.status == STATUS_TRADED] for k, v in series.items()}
    first = min(a.obs_date for v in traded.values() for a in v)
    last = max(a.obs_date for v in traded.values() for a in v)
    n = (last - first).days + 1
    price = np.full((len(keys), n), np.nan)
    for s, k in enumerate(keys):
        for a in traded[k]:
            price[s, (a.obs_date - first).days] = float(a.price)  # type: ignore[arg-type]
    names = sorted({k.item_key for k in keys})
    return Panel(
        start=first,
        n_days=n,
        keys=keys,
        price=price,
        item=np.array([names.index(k.item_key) for k in keys]),
        region=[k.country_code for k in keys],
        item_names=names,
        sha256=sha,
    )


def load_panel(snapshot_dir: Path, max_date: date | None = None) -> Panel:
    snap = bt.load_snapshot(snapshot_dir)
    return panel_from_rows(snap.rows, max_date, snap.file_sha256)
