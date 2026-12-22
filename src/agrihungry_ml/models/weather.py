"""Past-weather features for the boosting experiment (SCRUM-115, weather follow-up).

Leakage rules (the point of this module):

* ``WeatherContext.vector(region, item, cutoff)`` reads station days ``d`` with
  ``cutoff - window < d <= cutoff`` only, where ``cutoff = base date - lag`` is the same
  information cutoff the price features use (lag 1 main, 3 sensitivity). The weather of the
  target day, of the base day and of anything later is never read; the loop bounds make that
  structural and a guard raises if a day after the cutoff is ever touched.
* "Normals" (same-season mean, used for anomalies) come from a :class:`Climatology` built from
  days ``<= normals_end`` (the end of the training window) only, so tuning- and test-period
  weather never enters a statistic. The normals do contain training-window weather that is
  later than an early training sample's cutoff; they hold weather only, never a price or a
  target.

Missing stays missing: a blank temperature is ``nan`` (never 0). A blank precipitation on a day
whose temperature was observed means "no precipitation" (``0.0``) -- see
``docs/scrum115-boosting-candidate.md`` for the evidence; a blank precipitation on a day with
no observation at all stays ``nan``.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

NAN = float("nan")
WINDOWS = (7, 14, 28)
COLD_MAX_C = -5.0  # cold day: daily minimum <= -5 C
HOT_MIN_C = 33.0  # heat day: daily maximum >= 33 C
RAIN_DAY_MM = 0.1  # rain day: precipitation >= 0.1 mm
MIN_VALID_SHARE = 0.5  # a window needs at least half of its days observed, else nan
NORMALS_HALF_WIDTH = 7  # +-7 days smoothing of the day-of-year means
PER_WINDOW = (
    "ta_mean",
    "ta_min",
    "cold_days",
    "hot_days",
    "rain_sum",
    "rain_days",
    "ta_anom",
    "rain_anom",
)


def _names(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}_{base}{w}" for w in WINDOWS for base in PER_WINDOW)


WEATHER_LOCAL_NAMES = _names("wl")  # the region's own station
WEATHER_ORIGIN_NAMES = _names("wo")  # item origin stations (mean over the item's stations)
PER_SOURCE = len(WINDOWS) * len(PER_WINDOW)


@dataclass(frozen=True)
class Day:
    avg: float
    tmin: float
    tmax: float
    rain: float  # mm; nan = not observed


def _num(text: str) -> float:
    text = text.strip()
    return NAN if text == "" else float(text)


def load_daily_csv(path: Path) -> dict[str, dict[date, Day]]:
    """Read ``asos_daily.csv``; blank temperature -> nan; blank rain on an observed day -> 0."""
    out: dict[str, dict[date, Day]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            avg, tmin, tmax = _num(row["avg_ta"]), _num(row["min_ta"]), _num(row["max_ta"])
            observed = not (math.isnan(avg) and math.isnan(tmin) and math.isnan(tmax))
            rain = _num(row["sum_rn"])
            if math.isnan(rain) and observed:
                rain = 0.0
            out.setdefault(row["stn_id"], {})[date.fromisoformat(row["date"])] = Day(
                avg, tmin, tmax, rain
            )
    return out


def _doy(day: date) -> int:
    """Day of year in a 365-day calendar (29 Feb is folded onto 28 Feb)."""
    if day.month == 2 and day.day == 29:
        day = day.replace(day=28)
    return date(2001, day.month, day.day).timetuple().tm_yday - 1


def _smooth(values: list[float]) -> list[float]:
    n = len(values)
    out = []
    for i in range(n):
        vals = [
            values[(i + k) % n]
            for k in range(-NORMALS_HALF_WIDTH, NORMALS_HALF_WIDTH + 1)
            if not math.isnan(values[(i + k) % n])
        ]
        out.append(sum(vals) / len(vals) if vals else NAN)
    return out


@dataclass(frozen=True)
class Climatology:
    """Per station and day of year: mean temperature and mean precipitation, built from days
    ``<= end`` only."""

    end: date
    temp: dict[str, list[float]]
    rain: dict[str, list[float]]

    @classmethod
    def build(cls, days: dict[str, dict[date, Day]], end: date) -> Climatology:
        temp: dict[str, list[float]] = {}
        rain: dict[str, list[float]] = {}
        for stn, series in days.items():
            t_sum, t_n = [0.0] * 365, [0] * 365
            r_sum, r_n = [0.0] * 365, [0] * 365
            for day, v in series.items():
                if day > end:
                    continue
                i = _doy(day)
                if not math.isnan(v.avg):
                    t_sum[i] += v.avg
                    t_n[i] += 1
                if not math.isnan(v.rain):
                    r_sum[i] += v.rain
                    r_n[i] += 1
            temp[stn] = _smooth([s / n if n else NAN for s, n in zip(t_sum, t_n, strict=True)])
            rain[stn] = _smooth([s / n if n else NAN for s, n in zip(r_sum, r_n, strict=True)])
        return cls(end, temp, rain)


def _mean(values: Sequence[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else NAN


def station_features(
    days: dict[date, Day], normals_t: list[float], normals_r: list[float], cutoff: date
) -> list[float]:
    """The ``PER_SOURCE`` features of one station known at ``cutoff`` (days ``<= cutoff``)."""
    out: list[float] = []
    for w in WINDOWS:
        window = [cutoff - timedelta(days=k) for k in range(w)]  # cutoff, cutoff-1, ...
        if any(d > cutoff for d in window):  # pragma: no cover - structurally impossible
            raise AssertionError("WEATHER_READ_AFTER_CUTOFF")
        need = math.ceil(MIN_VALID_SHARE * w)
        got = [days.get(d) for d in window]
        obs = [(d, v) for d, v in zip(window, got, strict=True) if v is not None]
        avg = [(d, v.avg) for d, v in obs if not math.isnan(v.avg)]
        tmin = [v.tmin for _, v in obs if not math.isnan(v.tmin)]
        tmax = [v.tmax for _, v in obs if not math.isnan(v.tmax)]
        rain = [(d, v.rain) for d, v in obs if not math.isnan(v.rain)]
        ok_t, ok_min, ok_max, ok_r = (
            len(avg) >= need,
            len(tmin) >= need,
            len(tmax) >= need,
            len(rain) >= need,
        )
        mean_ta = sum(a for _, a in avg) / len(avg) if ok_t else NAN
        rain_sum = sum(r for _, r in rain) if ok_r else NAN
        out += [
            mean_ta,
            min(tmin) if ok_min else NAN,
            float(sum(1 for t in tmin if t <= COLD_MAX_C)) if ok_min else NAN,
            float(sum(1 for t in tmax if t >= HOT_MIN_C)) if ok_max else NAN,
            rain_sum,
            float(sum(1 for _, r in rain if r >= RAIN_DAY_MM)) if ok_r else NAN,
            _anomaly(mean_ta, [normals_t[_doy(d)] for d, _ in avg]) if ok_t else NAN,
            (rain_sum - sum(normals_r[_doy(d)] for d, _ in rain))
            if ok_r and not any(math.isnan(normals_r[_doy(d)]) for d, _ in rain)
            else NAN,
        ]
    return out


def _anomaly(mean_ta: float, normal_days: list[float]) -> float:
    normal = _mean(normal_days)
    return NAN if math.isnan(normal) else mean_ta - normal


@dataclass
class WeatherContext:
    """Stations, normals and the region / item -> station mapping, with a per-cutoff cache."""

    days: dict[str, dict[date, Day]]
    normals: Climatology
    region_station: dict[str, str]
    origin_stations: dict[str, tuple[str, ...]]
    _cache: dict[tuple[str, date], list[float]] = field(default_factory=dict)

    @classmethod
    def build(
        cls, days: dict[str, dict[date, Day]], config: dict, normals_end: date
    ) -> WeatherContext:
        return cls(
            days=days,
            normals=Climatology.build(days, normals_end),
            region_station={k: v["station"] for k, v in config["region_stations"].items()},
            origin_stations={k: tuple(v["stations"]) for k, v in config["origin_stations"].items()},
        )

    @classmethod
    def from_files(cls, csv_path: Path, config_path: Path, normals_end: date) -> WeatherContext:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        return cls.build(load_daily_csv(csv_path), config, normals_end)

    def station(self, stn: str, cutoff: date) -> list[float]:
        hit = self._cache.get((stn, cutoff))
        if hit is None:
            if stn not in self.days:
                hit = [NAN] * PER_SOURCE
            else:
                hit = station_features(
                    self.days[stn], self.normals.temp[stn], self.normals.rain[stn], cutoff
                )
            self._cache[(stn, cutoff)] = hit
        return hit

    def vector(self, region: str, item_key: str, cutoff: date) -> list[float]:
        """Local + origin features (``WEATHER_LOCAL_NAMES`` then ``WEATHER_ORIGIN_NAMES``)."""
        stn = self.region_station.get(region)
        local = self.station(stn, cutoff) if stn else [NAN] * PER_SOURCE
        origins = [self.station(s, cutoff) for s in self.origin_stations.get(item_key, ())]
        origin = (
            [_mean([o[i] for o in origins]) for i in range(PER_SOURCE)]
            if origins
            else [NAN] * PER_SOURCE
        )
        return [*local, *origin]
