"""Seoul-Garak wholesale settlement features (aT katSale/trades), per item and day.

Classification codes found from the response names (2026-12-10): onion = large class ``12``
(조미채소류) + middle class ``01`` (양파); apple = large ``06`` (과실류) + middle ``01`` (사과).
Imported onion (small class ``98`` 양파(수입)) is kept out of domestic price/volume and reported as
``import_share``. Price per kg = ``totprc / unit_tot_qty`` (all rows are kg units).

Availability: the settlement of day d is used from the same cutoff rule as the retail price
(usable when ``cutoff >= d``, i.e. from base date d + lag). Whether the settlement is published
the same night is unconfirmed; lag 1 is the conservative equivalent of the retail rule.
"""

from __future__ import annotations

import json
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from agrihungry_ml.collection.kat_sale import MARKET_SEOUL_GARAK, parse
from agrihungry_ml.research import features as ft
from agrihungry_ml.research.folds import Fold
from agrihungry_ml.research.panel import Panel

START = date(2019, 9, 1)
ITEM_TAGS = {"onion": "onion", "apple": "apple"}
FIELDS = ("vol", "value", "top_vol", "top_value", "import_vol", "hhi", "shift_cur", "n_origin")


def parse_days(raw_dir: Path, item: str, end: date) -> dict[str, np.ndarray]:
    """Daily aggregates (NaN on days without a stored page) from the stored raw pages."""
    n = (end - START).days + 1
    arr = {k: np.full(n, np.nan) for k in FIELDS}
    prov: dict[int, dict[str, float]] = {}
    for p in sorted((raw_dir / "raw" / MARKET_SEOUL_GARAK).glob(f"*_{item}_p*.json")):
        day = date.fromisoformat(p.name[:10])
        i = (day - START).days
        if not 0 <= i < n:
            continue
        rows = parse(p.read_text(encoding="utf-8"))[1]
        vol = val = top_vol = top_val = imp = 0.0
        shares: dict[str, float] = prov.setdefault(i, {})
        for r in rows:
            q, tp = float(r["unit_tot_qty"]), float(r["totprc"])
            if item == "onion" and r["gds_sclsf_cd"] == "98":
                imp += q
                continue
            vol += q
            val += tp
            if r["grd_nm"] == "특":
                top_vol += q
                top_val += tp
            region = r["plor_nm"].split()[0] if r["plor_nm"] else "?"
            shares[region] = shares.get(region, 0.0) + q
        arr["vol"][i] = vol
        arr["value"][i] = val
        arr["top_vol"][i] = top_vol
        arr["top_value"][i] = top_val
        arr["import_vol"][i] = imp
        tot = sum(shares.values())
        if tot > 0:
            arr["hhi"][i] = sum((v / tot) ** 2 for v in shares.values())
            arr["n_origin"][i] = len(shares)
    arr["_origins"] = prov  # type: ignore[assignment]
    return arr


def _ws(x, w):
    return ft._wsum(x[None, :], w)[0]


class WholesaleProvider:
    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir
        self._cache: dict[tuple, dict] = {}

    def _daily(self, item: str, end: date) -> dict:
        key = (item, end)
        if key not in self._cache:
            self._cache[key] = parse_days(self.raw_dir, item, end)
        return self._cache[key]

    def features(self, bundles: set[str], panel: Panel, fold: Fold) -> dict[str, np.ndarray]:
        off = (panel.start - START).days
        s_n = len(panel.keys)
        out: dict[str, np.ndarray] = {}
        info = panel.idx(fold.info_date)
        st = ft.state_features(panel.price, panel.price, panel.groups())
        for i, item in enumerate(panel.item_names):
            d = self._daily(item, panel.end)
            vol, val, topv, topval = d["vol"], d["value"], d["top_vol"], d["top_value"]
            ok = ~np.isnan(vol)
            v0, w0 = np.where(ok, vol, 0.0), np.where(ok, val, 0.0)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                vwap = {w: _ws(w0, w) / _ws(v0, w) for w in (7, 14, 28)}
                f: dict[str, np.ndarray] = {}
                n7 = _ws(ok.astype(float), 7)
                prev7 = np.full_like(vwap[7], np.nan)
                prev7[7:] = vwap[7][:-7]
                f["wh_p7"] = np.log(vwap[7])
                f["wh_chg7"] = np.log(vwap[7] / prev7)
                f["wh_chg14_28"] = np.log(vwap[14] / vwap[28])
                f["wh_chg7_28"] = np.log(vwap[7] / vwap[28])
                f["wh_vol7"] = np.log(_ws(v0, 7) / np.maximum(n7, 1))
                f["wh_vol_dev"] = np.log(
                    (_ws(v0, 7) / np.maximum(n7, 1))
                    / (_ws(v0, 28) / np.maximum(_ws(ok.astype(float), 28), 1))
                )
                comp = {}
                tv, tval = np.where(ok, np.nan_to_num(topv), 0.0), np.nan_to_num(topval)
                comp["wh_top_share14"] = _ws(tv, 14) / _ws(v0, 14)
                comp["wh_top_price_ratio14"] = np.log(
                    (_ws(tval, 14) / np.maximum(_ws(tv, 14), 1)) / vwap[14]
                )
                hh = np.where(np.isnan(d["hhi"]), 0.0, d["hhi"])
                okh = (~np.isnan(d["hhi"])).astype(float)
                comp["wh_hhi14"] = _ws(hh, 14) / np.maximum(_ws(okh, 14), 1)
                imp = np.nan_to_num(d["import_vol"])
                comp["wh_import_share14"] = _ws(imp, 14) / np.maximum(_ws(imp, 14) + _ws(v0, 14), 1)
                comp["wh_origin_shift"] = _origin_shift(d["_origins"], len(vol))
                # train-only normal of log volume by day of year -> deviation
                doy = np.array(
                    [(START + timedelta(days=k)).timetuple().tm_yday - 1 for k in range(len(vol))]
                )
                lv = np.log(_ws(v0, 14) / np.maximum(_ws(ok.astype(float), 14), 1))
                trn = (np.arange(len(vol)) <= info + off) & np.isfinite(lv)
                prof = np.full(366, np.nan)
                for dd in range(366):
                    near = trn & (np.minimum(np.abs(doy - dd), 366 - np.abs(doy - dd)) <= 10)
                    if near.sum() >= 5:
                        prof[dd] = lv[near].mean()
                comp["wh_vol_clim_dev"] = lv - prof[doy]
            rows = np.flatnonzero(panel.item == i)
            for name, arr in {**f, **comp}.items():
                bundle = "wh_comp" if name in comp else "wh_basic"
                if bundle not in bundles:
                    continue
                a = out.setdefault(name, np.full((s_n, panel.n_days), np.nan))
                a[rows] = arr[off : off + panel.n_days]
            if "wh_spread" in bundles:
                wp7 = vwap[7][off : off + panel.n_days]
                for s in rows:
                    spread = np.log(st["last"][s] / wp7)
                    trn = np.arange(panel.n_days) <= info
                    ref = spread[trn & np.isfinite(spread)]
                    mu, sd = (ref.mean(), ref.std()) if len(ref) > 50 else (np.nan, np.nan)
                    out.setdefault("wh_spread", np.full((s_n, panel.n_days), np.nan))[s] = spread
                    out.setdefault("wh_spread_dev", np.full((s_n, panel.n_days), np.nan))[s] = (
                        spread - mu
                    ) / (sd if sd > 0 else np.nan)
        return out


def _origin_shift(shares_by_day: dict[int, dict[str, float]], n: int) -> np.ndarray:
    """L1 distance between the province volume shares of the last 14 days and the 28 days before."""
    out = np.full(n, np.nan)
    days = sorted(shares_by_day)
    for i in range(41, n):
        cur: dict[str, float] = {}
        old: dict[str, float] = {}
        for k in days:
            if i - 13 <= k <= i:
                for r, v in shares_by_day[k].items():
                    cur[r] = cur.get(r, 0) + v
            elif i - 41 <= k < i - 13:
                for r, v in shares_by_day[k].items():
                    old[r] = old.get(r, 0) + v
        tc, to = sum(cur.values()), sum(old.values())
        if tc > 0 and to > 0:
            out[i] = sum(abs(cur.get(r, 0) / tc - old.get(r, 0) / to) for r in set(cur) | set(old))
    return out


def cross_correlation(raw_dir: Path, panel: Panel, upto: date) -> dict:
    """Lag at which weekly wholesale price changes best explain later retail changes (train
    folds only; reported in the document). Returns ``{item: {lag_days: corr}}``."""
    prov = WholesaleProvider(raw_dir)
    res = {}
    off = (panel.start - START).days
    for i, item in enumerate(panel.item_names):
        d = prov._daily(item, panel.end)
        ok = ~np.isnan(d["vol"])
        v0, w0 = np.where(ok, d["vol"], 0.0), np.where(ok, d["value"], 0.0)
        with np.errstate(all="ignore"):
            wp = _ws(w0, 7) / _ws(v0, 7)
        retail = np.nanmedian(panel.price[panel.item == i], axis=0)
        n = min(len(retail), len(wp) - off, panel.idx(upto) + 1)
        wpr = wp[off : off + n]
        rr = retail[:n]
        res[item] = {}
        for lag in range(0, 57, 7):
            a = np.log(wpr[7 : n - lag] / wpr[: n - 7 - lag])  # wholesale 7d change at t
            b = np.log(rr[7 + lag : n] / rr[lag : n - 7])  # retail 7d change at t + lag
            m = np.isfinite(a) & np.isfinite(b)
            res[item][lag] = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 50 else None
    return json.loads(json.dumps(res))
