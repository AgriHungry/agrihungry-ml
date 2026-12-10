"""External-input feature bundles. All features at cutoff ``c`` read data of days ``<= c`` only;
anything fitted (climatology normals, heavy-rain threshold, scalers) uses data at or before the
fold's information date.

Bundles (``Spec.extras``):

* ``wx_short``  - recent 7/14/28-day weather at the consumer station (the earlier experiment).
* ``wx_lagcum`` - delayed windows (29-56, 57-84, 85-112 days back) and long accumulations
  (60/90/120-day rain and growing degree days, longest dry spell, heavy-rain days, late frost)
  at the consumer station.
* ``wx_origin`` - the same delayed/accumulated features at the item's *production-area* stations.
* ``wx_growth`` - production-area summary of the latest growth phases (assumed phase dates).
* ``wh_basic`` / ``wh_spread`` / ``wh_comp`` - Seoul-Garak wholesale settlement: level/volume,
  retail-minus-wholesale spread, origin/grade composition (see ``wholesale``).
* ``wh_delay=N`` / ``wh_gap=N`` / ``wh_stale=N`` - modifiers of the wholesale bundles.
* ``rel_items`` - related-item prices (KAMIS), ``leadlag`` - cross-region lead/lag.
"""

from __future__ import annotations

import csv
import json
import warnings
from datetime import date
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from agrihungry_ml.research import features as ft
from agrihungry_ml.research.folds import Fold
from agrihungry_ml.research.panel import Panel

COLD_C, HOT_C, WET_MM, DRY_MM = -5.0, 33.0, 0.1, 1.0
GROWTH_PHASES = {  # assumption (author's agronomic knowledge, not source-verified)
    "onion": (((12, 1), (2, 28)), ((3, 1), (5, 31))),  # overwintering, bulb enlargement
    "apple": (((4, 10), (5, 10)), ((6, 1), (8, 31))),  # flowering, fruit enlargement
}


def _load_weather(csv_path: Path, panel: Panel) -> dict[str, np.ndarray]:
    """station -> (4, T): avg temp, min temp, max temp, rain (blank rain = 0 only if temp seen)."""
    out: dict[str, np.ndarray] = {}
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            d = date.fromisoformat(r["date"])
            i = panel.idx(d)
            if not 0 <= i < panel.n_days:
                continue
            a = out.setdefault(r["stn_id"], np.full((4, panel.n_days), np.nan))

            def num(x: str) -> float:
                return float(x) if x.strip() else np.nan

            a[0, i], a[1, i], a[2, i] = num(r["avg_ta"]), num(r["min_ta"]), num(r["max_ta"])
            a[3, i] = (
                num(r["sum_rn"])
                if r["sum_rn"].strip()
                else (0.0 if r["avg_ta"].strip() else np.nan)
            )
    return out


def _ws(x: np.ndarray, w: int) -> np.ndarray:
    return ft._wsum(x[None, :], w)[0]


def _wmean(x: np.ndarray, w: int) -> np.ndarray:
    m = ~np.isnan(x)
    n = _ws(m.astype(float), w)
    with np.errstate(all="ignore"):
        return np.where(n >= w / 2, _ws(np.where(m, x, 0.0), w) / n, np.nan)


def _wsum_nan(x: np.ndarray, w: int) -> np.ndarray:
    m = ~np.isnan(x)
    n = _ws(m.astype(float), w)
    return np.where(n >= w / 2, _ws(np.where(m, x, 0.0), w) * (w / np.maximum(n, 1)), np.nan)


def _normals(wx: np.ndarray, panel: Panel, info: int) -> tuple[np.ndarray, np.ndarray]:
    """Day-of-year normals (+-7 days smoothing) of mean temperature and rain from days <= info."""
    t = np.arange(panel.n_days)
    doy = np.array([panel.day(i).timetuple().tm_yday - 1 for i in t])
    ok = t <= info
    nt, nr = np.full(366, np.nan), np.full(366, np.nan)
    for d in range(366):
        near = ok & (np.minimum(np.abs(doy - d), 366 - np.abs(doy - d)) <= 7)
        v = wx[0, near]
        r = wx[3, near]
        if (~np.isnan(v)).sum() >= 5:
            nt[d] = np.nanmean(v)
            nr[d] = np.nanmean(r)
    return nt[doy], nr[doy]


def station_block(
    wx: np.ndarray, panel: Panel, info: int, prefix: str, parts: set[str]
) -> dict[str, np.ndarray]:
    """(1, T)-shaped feature arrays for one weather series (4, T)."""
    ta, tn, tx, rn = wx
    nt, nr = _normals(wx, panel, info)
    out: dict[str, np.ndarray] = {}
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cold, hot = (tn <= COLD_C).astype(float), (tx >= HOT_C).astype(float)
        cold[np.isnan(tn)], hot[np.isnan(tx)] = np.nan, np.nan
        wet = (rn >= WET_MM).astype(float)
        wet[np.isnan(rn)] = np.nan
        if "short" in parts:
            for w in (7, 14, 28):
                out[f"{prefix}ta{w}"] = _wmean(ta, w)
                out[f"{prefix}tmin{w}"] = np.where(
                    _ws((~np.isnan(tn)).astype(float), w) > 0,
                    np.nanmin(
                        sliding_window_view(np.concatenate([np.full(w - 1, np.nan), tn]), w), axis=1
                    ),
                    np.nan,
                )
                out[f"{prefix}cold{w}"] = _wsum_nan(cold, w)
                out[f"{prefix}hot{w}"] = _wsum_nan(hot, w)
                out[f"{prefix}rain{w}"] = _wsum_nan(rn, w)
                out[f"{prefix}wet{w}"] = _wsum_nan(wet, w)
                out[f"{prefix}ta_an{w}"] = _wmean(ta - nt, w)
                out[f"{prefix}rn_an{w}"] = _wsum_nan(rn - nr, w)
        if "lag" in parts:
            for k, lag in ((1, 28), (2, 56), (3, 84)):

                def sh(a, lag=lag):
                    o = np.full_like(a, np.nan)
                    o[lag:] = a[:-lag]
                    return o

                out[f"{prefix}lag{k}_ta"] = sh(_wmean(ta, 28))
                out[f"{prefix}lag{k}_rain"] = sh(_wsum_nan(rn, 28))
                out[f"{prefix}lag{k}_ta_an"] = sh(_wmean(ta - nt, 28))
                out[f"{prefix}lag{k}_cold"] = sh(_wsum_nan(cold, 28))
                out[f"{prefix}lag{k}_hot"] = sh(_wsum_nan(hot, 28))
        if "cum" in parts:
            gdd = np.maximum(ta - 5.0, 0.0)
            for w in (60, 90, 120):
                out[f"{prefix}rain_cum{w}"] = _wsum_nan(rn, w)
                out[f"{prefix}gdd{w}"] = _wsum_nan(gdd, w)
            dry = np.where(np.isnan(rn), np.nan, (rn < DRY_MM).astype(float))
            streak = np.zeros(len(dry))
            run = 0.0
            for i, v in enumerate(dry):
                run = run + 1 if v == 1.0 else 0.0
                streak[i] = run
            win = sliding_window_view(np.concatenate([np.zeros(59), streak]), 60)
            pos = np.arange(60)[None, :] + 1.0
            out[f"{prefix}dry60"] = np.max(np.minimum(win, pos), axis=1)
            train_rain = rn[: info + 1]
            wet_vals = train_rain[train_rain >= WET_MM]
            thr = np.quantile(wet_vals, 0.95) if len(wet_vals) > 50 else np.inf
            heavy = np.where(np.isnan(rn), np.nan, (rn >= thr).astype(float))
            out[f"{prefix}heavy60"] = _wsum_nan(heavy, 60)
            months = np.array([panel.day(i).month for i in range(panel.n_days)])
            years = np.array([panel.day(i).year for i in range(panel.n_days)])
            frost = ((tn <= 0.0) & np.isin(months, (3, 4, 5))).astype(float)
            ff = np.zeros(panel.n_days)
            for y in np.unique(years):
                m = years == y
                cs = np.cumsum(np.where(np.isnan(frost[m]), 0, frost[m]))
                ff[m] = cs
                # before 1 March the latest completed season (previous year) is shown
            prev_total = {
                y: ff[years == y][-1] if (years == y).any() else 0.0 for y in np.unique(years)
            }
            out[f"{prefix}late_frost"] = np.array(
                [
                    ff[i] if months[i] >= 3 else prev_total.get(years[i] - 1, np.nan)
                    for i in range(panel.n_days)
                ]
            )
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def growth_block(wx: np.ndarray, panel: Panel, item: str) -> dict[str, np.ndarray]:
    """Latest growth-phase summaries (mean temperature, rain sum, min temperature) up to each day."""
    T = panel.n_days
    ta, tn, rn = wx[0], wx[1], wx[3]
    out = {}
    for tag, ((sm, sd), (em, ed)) in zip("ab", GROWTH_PHASES[item], strict=True):
        arr = {k: np.full(T, np.nan) for k in ("ta", "rain", "tmin")}
        for i in range(T):
            d = panel.day(i)
            y = d.year
            start = date(y, sm, sd)
            if start > d:
                start = date(y - 1, sm, sd)
            end = date(start.year + (1 if (em, ed) < (sm, sd) else 0), em, ed)
            lo = panel.idx(start)
            hi = min(panel.idx(end), i)
            if lo < 0 or hi < lo:
                continue
            seg = slice(lo, hi + 1)
            if np.isfinite(ta[seg]).sum() >= 5:
                arr["ta"][i] = np.nanmean(ta[seg])
                arr["rain"][i] = np.nansum(rn[seg])
                arr["tmin"][i] = np.nanmin(tn[seg])
        for k, v in arr.items():
            out[f"gs_{tag}_{k}"] = v
    return out


class WeatherProvider:
    def __init__(self, csv_path: Path, stations_json: Path):
        self.csv_path = csv_path
        self.cfg = json.loads(stations_json.read_text(encoding="utf-8"))
        self._wx: dict[str, np.ndarray] | None = None
        self._panel_id = None

    def features(self, bundles: set[str], panel: Panel, fold: Fold) -> dict[str, np.ndarray]:
        if self._wx is None or self._panel_id != id(panel):
            self._wx, self._panel_id = _load_weather(self.csv_path, panel), id(panel)
        wx = self._wx
        info = panel.idx(fold.info_date)
        s_n = len(panel.keys)
        out: dict[str, np.ndarray] = {}
        want_local = {"short"} if "wx_short" in bundles else set()
        if "wx_lagcum" in bundles:
            want_local |= {"lag", "cum"}
        region_station = {r: v["station"] for r, v in self.cfg["region_stations"].items()}
        cache: dict[tuple[str, str], dict] = {}
        if want_local:
            for s in range(s_n):
                stn = region_station[panel.region[s]]
                key = (stn, "".join(sorted(want_local)))
                if key not in cache:
                    cache[key] = station_block(wx[stn], panel, info, "wl_", want_local)
                for k, v in cache[key].items():
                    out.setdefault(k, np.full((s_n, panel.n_days), np.nan))[s] = v
        origin_parts = set()
        if "wx_origin" in bundles:
            origin_parts |= {"lag", "cum"}
        if origin_parts or "wx_growth" in bundles:
            for i, item in enumerate(panel.item_names):
                stations = self.cfg["origin_stations"][item]["stations"]
                arr = np.nanmean(np.stack([wx[s] for s in stations]), axis=0) if stations else None
                blocks = {}
                if origin_parts:
                    blocks |= station_block(arr, panel, info, "wo_", origin_parts)
                if "wx_growth" in bundles:
                    blocks |= growth_block(arr, panel, item)
                for k, v in blocks.items():
                    a = out.setdefault(k, np.full((s_n, panel.n_days), np.nan))
                    a[panel.item == i] = v
        return out


def provider(cfg: dict):
    """Callable ``(bundles, panel, fold) -> {feature name: (S, T)}`` combining all sources."""
    data = cfg.get("data", {})
    wx = None
    if data.get("weather_csv") and Path(data["weather_csv"]).is_file():
        wx = WeatherProvider(
            Path(data["weather_csv"]),
            Path(data.get("stations_json", "config/kma_asos_stations.json")),
        )
    wh = None
    if data.get("wholesale_dir") and Path(data["wholesale_dir"]).is_dir():
        from agrihungry_ml.research import wholesale

        wh = wholesale.WholesaleProvider(Path(data["wholesale_dir"]))

    rel = None
    if data.get("related_dir") and Path(data["related_dir"]).is_dir():
        rel = RelatedItems(Path(data["related_dir"]))

    trend = None
    if data.get("naver_dir") and Path(data["naver_dir"]).is_dir():
        trend = Path(data["naver_dir"])

    def call(extras, panel: Panel, fold: Fold) -> dict[str, np.ndarray]:
        b = set(extras)
        out: dict[str, np.ndarray] = {}
        if wx is not None and b & {"wx_short", "wx_lagcum", "wx_origin", "wx_growth"}:
            out.update(wx.features(b, panel, fold))
        if wh is not None and b & {"wh_basic", "wh_spread", "wh_comp"}:
            # "wh_delay=1" etc.: later publication / outage variants (see wholesale.features)
            mods = dict(x.split("=") for x in b if x.startswith("wh_") and "=" in x)
            kw = {k.removeprefix("wh_"): int(v) for k, v in mods.items()}
            out.update(wh.features(b, panel, fold, **kw))
        if rel is not None and "rel_items" in b:
            out.update(rel.features(panel, fold))
        if trend is not None and "search_trend" in b:
            out.update(trend_features(trend, panel, fold))
        if "leadlag" in b:
            out.update(leadlag_features(panel, fold, leaders))
        return out

    leaders: dict = {}
    call.leaders = leaders  # type: ignore[attr-defined]
    return call


RELATED = {"onion": ("garlic", "greenonion"), "apple": ("pear", "mandarin")}


class RelatedItems:
    """KAMIS retail prices of substitute/complement items (3 long-history regions, national
    median of the regions). Missing seasons stay missing; usable at the same lag as the target."""

    def __init__(self, snapshot_dir: Path):
        from agrihungry_ml.models import backtest as bt

        rows = []
        for r in bt.load_snapshot(snapshot_dir).rows:
            if r["disposition"] == "QUARANTINE_UNIT_MISMATCH" and r["src_kindname"].endswith(
                "(1kg)"
            ):
                # kind name like "깐마늘(국산)(1kg)": the unit parser rejects the nested bracket;
                # the response states 1 kg, so the row is accepted with that unit (documented).
                r = {
                    **r,
                    "unit": "1kg",
                    "disposition": "NULL_PRICE" if r["price_status"] == "DASH" else "OBSERVATION",
                }
            if r["disposition"] in ("OBSERVATION", "NULL_PRICE"):
                rows.append(r)
        self.rows = rows

    def features(self, panel: Panel, fold: Fold) -> dict[str, np.ndarray]:
        from agrihungry_ml.research.panel import panel_from_rows

        rp = panel_from_rows(self.rows, panel.end, {})
        s_n, t_n = len(panel.keys), panel.n_days
        shift = (rp.start - panel.start).days  # related day r maps to target day r + shift
        nat: dict[str, np.ndarray] = {}
        for name in {n for v in RELATED.values() for n in v}:
            rows = [k for k, key in enumerate(rp.keys) if key.item_key == name]
            arr = np.full(t_n, np.nan)
            if rows:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(rp.price[rows], axis=0)
                for d in range(rp.n_days):
                    j = d + shift
                    if 0 <= j < t_n:
                        arr[j] = med[d]
            nat[name] = arr
        info = panel.idx(fold.info_date)
        st = ft.state_features(panel.price, panel.price, panel.groups())
        out: dict[str, np.ndarray] = {}
        for i, item in enumerate(panel.item_names):
            rows_i = np.flatnonzero(panel.item == i)
            for k, name in enumerate(RELATED[item], start=1):
                r_state = ft.state_features(nat[name][None, :], nat[name][None, :], [np.array([0])])
                fresh = r_state["age_days"][0] <= 14
                for tag, key in (("ret7", "ret_7d"), ("ret14", "ret_14d"), ("ret28", "ret_28d")):
                    out.setdefault(f"rel{k}_{tag}", np.full((s_n, t_n), np.nan))[rows_i] = np.where(
                        fresh, r_state[key][0], np.nan
                    )
                for s in rows_i:
                    with np.errstate(all="ignore"):
                        ratio = np.where(fresh, np.log(st["last"][s] / r_state["last"][0]), np.nan)
                    ref = ratio[: info + 1]
                    ref = ref[np.isfinite(ref)]
                    mu, sd = (ref.mean(), ref.std()) if len(ref) > 50 else (np.nan, np.nan)
                    out.setdefault(f"rel{k}_ratio", np.full((s_n, t_n), np.nan))[s] = ratio
                    out.setdefault(f"rel{k}_ratio_dev", np.full((s_n, t_n), np.nan))[s] = (
                        ratio - mu
                    ) / (sd if sd > 0 else np.nan)
        return out


def trend_features(run_dir: Path, panel: Panel, fold: Fold) -> dict[str, np.ndarray]:
    """Search-interest features. The stored relative values are renormalised with the maximum
    inside the fold's training window; ``mult*`` = recent mean over the trailing-year mean."""
    from agrihungry_ml.collection import naver_trend as nt

    info = panel.idx(fold.info_date)
    s_n, t_n = len(panel.keys), panel.n_days
    out: dict[str, np.ndarray] = {}
    for i, item in enumerate(panel.item_names):
        groups = nt.load_series(run_dir, item, panel.start, t_n)
        arr = groups.get(f"{item}_price")
        if arr is None:
            continue
        v = nt.renormalise(arr, info)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            base = _wmean(v, 365)
            sd = np.sqrt(np.maximum(_wmean(v * v, 365) - base**2, 0.0))
            feats = {f"sr_mult{w}": _wmean(v, w) / base for w in (7, 14, 28)}
            feats["sr_spike7"] = ((_wmean(v, 7) - base) > 2 * sd).astype(float)
        rows = np.flatnonzero(panel.item == i)
        for k, a in feats.items():
            out.setdefault(k, np.full((s_n, t_n), np.nan))[rows] = a
    return out


def leadlag_features(panel: Panel, fold: Fold, record: dict) -> dict[str, np.ndarray]:
    """For every series pick, from the training window only, the same-item region whose weekly
    log return best predicts this series' *next* weekly return; use that region's latest weekly
    return and its price gap as features (H5)."""
    info = panel.idx(fold.info_date)
    filled = ft.fill_forward(panel.price, limit=7)
    st = ft.state_features(panel.price, panel.price, panel.groups())
    s_n, t_n = filled.shape
    out = {k: np.full((s_n, t_n), np.nan) for k in ("lead_ret7", "lead_gap")}
    wk = np.arange(7, info + 1, 7)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ret = np.log(filled[:, wk] / filled[:, wk - 7])
        for g in panel.groups():
            for b in g:
                best, best_a = 0.0, None
                for a in g:
                    if a == b:
                        continue
                    x, y = ret[a, :-1], ret[b, 1:]
                    m = np.isfinite(x) & np.isfinite(y)
                    if m.sum() < 40:
                        continue
                    r = np.corrcoef(x[m], y[m])[0, 1]
                    if r > best:
                        best, best_a = r, a
                record[f"{fold.name}:{panel.region[b]}:{panel.item_names[panel.item[b]]}"] = (
                    None if best_a is None else [panel.region[best_a], round(float(best), 3)]
                )
                if best_a is not None:
                    out["lead_ret7"][b] = st["ret_7d"][best_a]
                    out["lead_gap"][b] = np.log(st["last"][best_a] / st["last"][b])
    return out
