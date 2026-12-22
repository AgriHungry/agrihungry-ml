"""Vectorised, cutoff-bounded state features over a dense panel.

Every ``state[name][s, c]`` is a function of ``Q[s', :c+1]`` only (own series and peers), which
the leakage tests verify by perturbing everything after ``c``. The first 17 price features
mirror ``models.boosting.build_features`` (parity test), the rest are research extensions.
"""

from __future__ import annotations

import math
import warnings
from datetime import date, timedelta

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from agrihungry_ml.research.panel import REGION_GROUP, Panel

NAN = np.nan
LEGACY_STATE = [
    "age_days",
    "dev_mean7",
    "dev_mean28",
    "dev_mean91",
    "dev_last3",
    "ret_prev_obs",
    "ret_7d",
    "ret_14d",
    "ret_28d",
    "vol28",
    "range28",
    "n_obs28",
]
CROSS = ["cross_level", "cross_dev28", "cross_n"]


def last_index(mask: np.ndarray) -> np.ndarray:
    """(S,T): index of the last True at or before each column, -1 if none."""
    idx = np.where(mask, np.arange(mask.shape[1])[None, :], -1)
    return np.maximum.accumulate(idx, axis=1)


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """out[:, c] = a[:, c - k] (NaN where out of range); k may be negative."""
    out = np.full_like(a, np.nan)
    if k >= 0:
        out[:, k:] = a[:, : a.shape[1] - k] if k else a
    else:
        out[:, :k] = a[:, -k:]
    return out


def _wsum(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    hi = cs[:, 1:]
    t = x.shape[1]
    if w > t:
        lo = np.zeros_like(hi)
    else:
        lo = np.concatenate([np.zeros((x.shape[0], w - 1)), cs[:, : t - w + 1]], axis=1)
    return hi - lo


def _nearest(q: np.ndarray, k: int, tol: int = 3) -> np.ndarray:
    """Observation nearest to c-k within +-tol (ties: earlier date), like ``nearest``."""
    out = np.full_like(q, np.nan)
    order = [0]
    for d in range(1, tol + 1):
        order += [-d, d]
    for off in order:
        cand = _shift(q, k - off)  # value at day (c-k+off)
        out = np.where(np.isnan(out), cand, out)
    return out


def state_features(
    q: np.ndarray, raw: np.ndarray, groups: list[np.ndarray], exact: bool = False
) -> dict:
    """Legacy-parity state features. ``q`` feeds the price statistics, ``raw`` gives the
    age/eligibility (so fills and smoothing never change what counts as a stale series)."""
    s_n, t_n = q.shape
    mq = ~np.isnan(q)
    li = last_index(mq)
    cols = np.arange(t_n)[None, :]
    safe = np.maximum(li, 0)
    last = np.where(li >= 0, np.take_along_axis(q, safe, axis=1), np.nan)
    ri = last_index(~np.isnan(raw))
    age = np.where(ri >= 0, cols - ri, np.nan)
    qz = np.where(mq, q, 0.0)
    lg = np.where(mq, np.log(np.where(mq, q, 1.0)), 0.0)
    st: dict[str, np.ndarray] = {"last": last, "age_days": age}
    cnt = {w: _wsum(mq.astype(float), w) for w in (7, 28, 91)}
    sm = {w: _wsum(qz, w) for w in (7, 28, 91)}
    with np.errstate(all="ignore"):
        mean = {w: np.where(cnt[w] > 0, sm[w] / cnt[w], np.nan) for w in cnt}
        st["dev_mean7"] = np.log(last / mean[7])
        st["dev_mean28"] = np.log(last / mean[28])
        st["dev_mean91"] = np.where(cnt[91] >= 3, np.log(last / mean[91]), np.nan)
        # three latest observations inside the 28-day window
        i1 = li
        i2 = np.where(i1 >= 1, np.take_along_axis(li, np.maximum(i1 - 1, 0), axis=1), -1)
        i2 = np.where(i1 >= 1, i2, -1)
        i3 = np.where(i2 >= 1, np.take_along_axis(li, np.maximum(i2 - 1, 0), axis=1), -1)
        lo28 = cols - 27
        v = [np.where((i >= 0) & (i >= lo28), np.take_along_axis(q, np.maximum(i, 0), axis=1), np.nan)
             for i in (i1, i2, i3)]  # fmt: skip
        st["dev_last3"] = np.log(last / np.nanmean(np.stack(v), axis=0))
        prev = np.where(
            (i2 >= 0) & (i2 >= cols - 90), np.take_along_axis(q, np.maximum(i2, 0), axis=1), np.nan
        )
        st["ret_prev_obs"] = np.where(cnt[91] >= 2, np.log(last / prev), np.nan)
        for k in (7, 14, 28):
            st[f"ret_{k}d"] = np.log(last / _nearest(q, k))
        # 28-day population std / range of log prices
        n28 = cnt[28]
        lgn = np.where(mq, lg, np.nan)
        pad = np.concatenate([np.full((s_n, 27), np.nan), lgn], axis=1)
        win = sliding_window_view(pad, 28, axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            st["range28"] = np.nanmax(win, axis=2) - np.nanmin(win, axis=2)
            sd = np.nanstd(win, axis=2)  # population std over observed days
        st["vol28"] = np.where(n28 >= 2, sd, np.nan)
        st["n_obs28"] = n28
        # cross features at the same cutoff: persistence-style last of the other regions
        lp = np.where((age <= 7) & (li >= 0), last, np.nan)
        dp = np.where(~np.isnan(lp) & (cnt[28] >= 3), np.log(lp / mean[28]), np.nan)
        for name in CROSS:
            st[name] = np.full((s_n, t_n), np.nan)
        for g in groups:
            lg_ = lp[g]
            dg_ = dp[g]
            tot_l, cnt_l = np.nansum(lg_, axis=0), np.sum(~np.isnan(lg_), axis=0)
            tot_d, cnt_d = np.nansum(dg_, axis=0), np.sum(~np.isnan(dg_), axis=0)
            for j, s in enumerate(g):
                own_l = np.nan_to_num(lg_[j])
                own_d = np.nan_to_num(dg_[j])
                n_l = cnt_l - (~np.isnan(lg_[j]))
                n_d = cnt_d - (~np.isnan(dg_[j]))
                st["cross_level"][s] = np.where(
                    n_l > 0, np.log(last[s] / ((tot_l - own_l) / n_l)), np.nan
                )
                st["cross_dev28"][s] = np.where(n_d > 0, (tot_d - own_d) / n_d, np.nan)
                st["cross_n"][s] = n_l
    st["_lp"] = lp
    st["_cnt28"] = cnt[28]
    if exact:
        _exact_legacy(st, q, groups, dp, lp)
    return st


def _exact_legacy(st: dict, q: np.ndarray, groups: list[np.ndarray], dp, lp) -> None:
    """Recompute vol28 and cross_dev28 with the same Python arithmetic as the legacy builder
    (statistics.pstdev / fmean), so the legacy configuration reproduces bit for bit."""
    from statistics import fmean, pstdev

    s_n, t_n = q.shape
    for s in range(s_n):
        for c in range(t_n):
            w = q[s, max(c - 27, 0) : c + 1]
            logs = [math.log(v) for v in w[~np.isnan(w)]]
            if len(logs) >= 2:
                st["vol28"][s, c] = pstdev(logs)
    mean28 = None
    for g in groups:
        for s in g:
            for c in range(t_n):
                devs = []
                for p in g:
                    if p == s or np.isnan(lp[p, c]):
                        continue
                    w = q[p, max(c - 27, 0) : c + 1]
                    w = w[~np.isnan(w)]
                    if len(w) >= 3:
                        devs.append(math.log(float(lp[p, c]) / fmean(w.tolist())))
                if devs:
                    st["cross_dev28"][s, c] = fmean(devs)
    del mean28


def eligible_state(raw: np.ndarray) -> np.ndarray:
    """(S,T) bool: the legacy abstention rule (last obs <= 7 days old and >= 3 obs in 28 days)."""
    m = ~np.isnan(raw)
    li = last_index(m)
    age = np.arange(raw.shape[1])[None, :] - li
    return (li >= 0) & (age <= 7) & (_wsum(m.astype(float), 28) >= 3)


# --- calendar -------------------------------------------------------------------------------
# Lunar-calendar holidays (solar dates). Source: Korean public-holiday calendar (KASI
# "월력요항"); cross-checked in tests/test_research.py against the korean_lunar_calendar
# algorithm when that package is installed.
SEOLLAL = [date(2019, 2, 5), date(2020, 1, 25), date(2021, 2, 12), date(2022, 2, 1),
           date(2023, 1, 22), date(2024, 2, 10), date(2025, 1, 29), date(2026, 2, 17),
           date(2027, 2, 7), date(2028, 1, 27)]  # fmt: skip
CHUSEOK = [date(2019, 9, 13), date(2020, 10, 1), date(2021, 9, 21), date(2022, 9, 10),
           date(2023, 9, 29), date(2024, 9, 17), date(2025, 10, 6), date(2026, 9, 25),
           date(2027, 9, 15), date(2028, 10, 3)]  # fmt: skip
# Crop-calendar assumptions (domain knowledge of the author, NOT source-verified):
#   onion: new-crop harvest starts ~25 May; stored onion ships Aug-Mar; shortage Apr-24 May.
#   apple (Fuji): harvest Oct 15-Nov 30 (earlier cultivars from Sep); stored Dec-May; Jun-Aug off.
HARVEST_START = {"onion": (5, 25), "apple": (9, 1)}
GIMJANG = ((11, 10), (12, 15))


def _near(d: date, table: list[date], clip: int = 60) -> float:
    best = min(((h - d).days for h in table), key=abs)
    return float(max(-clip, min(clip, best)))


def calendar_values(target: date, item: str) -> dict[str, float]:
    ang = 2 * math.pi * target.timetuple().tm_yday / 365.25
    since = stage = math.nan  # no assumed crop calendar for other items (SCRUM-121)
    if item in HARVEST_START:
        mo, dd = HARVEST_START[item]
        hs = date(target.year, mo, dd)
        if hs > target:
            hs = date(target.year - 1, mo, dd)
        since = (target - hs).days
        if item == "onion":
            stage = 0 if since < 68 else (1 if (target.month < 4 or target.month >= 8) else 2)
        else:
            stage = 0 if since < 91 else (1 if since < 273 else 2)
    md = (target.month, target.day)
    return {
        "target_doy_sin": math.sin(ang),
        "target_doy_cos": math.cos(ang),
        "target_dow": float(target.weekday()),
        "month": float(target.month),
        "weekofyear": float(target.isocalendar()[1]),
        "d_seollal": _near(target, SEOLLAL),
        "d_chuseok": _near(target, CHUSEOK),
        "gimjang": float(GIMJANG[0] <= md <= GIMJANG[1]),
        "days_since_harvest": float(since),
        "crop_stage": float(stage),
    }


def calendar_table(panel: Panel) -> dict[str, np.ndarray]:
    """(n_items, T) arrays of calendar values by *target* day index (known in advance)."""
    out: dict[str, np.ndarray] = {}
    for i, item in enumerate(panel.item_names):
        for t in range(panel.n_days + 60):
            vals = calendar_values(panel.day(t), item)
            for k, v in vals.items():
                out.setdefault(k, np.full((len(panel.item_names), panel.n_days + 60), np.nan))[
                    i, t
                ] = v
    return out


def region_group_ids(panel: Panel) -> np.ndarray:
    names = sorted(set(REGION_GROUP.values()))
    return np.array([names.index(REGION_GROUP[r]) for r in panel.region])


def extended_cross(q: np.ndarray, st: dict, panel: Panel) -> dict[str, np.ndarray]:
    """National median level, region-bundle level/deviation, peers' mean 7-day return."""
    lp = st["_lp"]
    last = st["last"]
    s_n, t_n = q.shape
    out = {
        k: np.full((s_n, t_n), np.nan) for k in ("nat_level", "grp_level", "grp_dev", "cross_ret7")
    }
    gid = region_group_ids(panel)
    dev = np.where(
        ~np.isnan(lp), np.log(lp / np.where(st["_cnt28"] >= 3, _mean28(q), np.nan)), np.nan
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for g in panel.groups():
            for s in g:
                peers = [p for p in g if p != s]
                grp = [p for p in peers if gid[p] == gid[s]]
                out["nat_level"][s] = np.log(last[s] / np.nanmedian(lp[peers], axis=0))
                if grp:
                    out["grp_level"][s] = np.log(last[s] / np.nanmean(lp[grp], axis=0))
                    out["grp_dev"][s] = np.nanmean(dev[grp], axis=0)
                out["cross_ret7"][s] = np.nanmean(st["ret_7d"][peers], axis=0)
    return out


def _mean28(q: np.ndarray) -> np.ndarray:
    m = ~np.isnan(q)
    with np.errstate(all="ignore"):
        return _wsum(np.where(m, q, 0.0), 28) / _wsum(m.astype(float), 28)


def smooth_median(q: np.ndarray, k: int = 3) -> np.ndarray:
    """Trailing median of the last ``k`` *observations* (causal), NaN stays NaN."""
    out = np.full_like(q, np.nan)
    for s in range(q.shape[0]):
        pos = np.flatnonzero(~np.isnan(q[s]))
        vals = q[s, pos]
        for j, p in enumerate(pos):
            out[s, p] = np.median(vals[max(0, j - k + 1) : j + 1])
    return out


def smooth_ewma(q: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    out = np.full_like(q, np.nan)
    for s in range(q.shape[0]):
        cur = np.nan
        for t in range(q.shape[1]):
            v = q[s, t]
            if np.isnan(v):
                continue
            cur = v if np.isnan(cur) else alpha * v + (1 - alpha) * cur
            out[s, t] = cur
    return out


def hampel(
    q: np.ndarray, k: int = 7, nsig: float = 3.0, floor: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Trailing Hampel filter on log prices over the last ``k`` observations (causal).
    Returns (cleaned, flagged). ``floor`` is a minimum MAD (log units) to keep flat spells."""
    out = q.copy()
    flag = np.zeros(q.shape, dtype=bool)
    for s in range(q.shape[0]):
        pos = np.flatnonzero(~np.isnan(q[s]))
        lv = np.log(q[s, pos])
        for j, p in enumerate(pos):
            if j < 3:
                continue
            w = lv[max(0, j - k) : j]  # strictly earlier observations
            med = np.median(w)
            mad = max(1.4826 * np.median(np.abs(w - med)), floor)
            if abs(lv[j] - med) > nsig * mad:
                flag[s, p] = True
                out[s, p] = math.exp(med)
    return out, flag


def fill_forward(q: np.ndarray, limit: int = 7, calendar: np.ndarray | None = None) -> np.ndarray:
    """Carry the last value forward at most ``limit`` days. With ``calendar`` (bool (T,))
    only open days are kept (business-day reindex): closed days stay NaN."""
    li = last_index(~np.isnan(q))
    cols = np.arange(q.shape[1])[None, :]
    out = np.where(
        (li >= 0) & (cols - li <= limit), np.take_along_axis(q, np.maximum(li, 0), axis=1), np.nan
    )
    if calendar is not None:
        out = np.where(calendar[None, :], out, np.nan)
    return out


def open_days(raw: np.ndarray, share: float = 0.5) -> np.ndarray:
    """A day is a market day if at least ``share`` of the series observed it (a property of that
    day alone, so it never carries information about later days)."""
    return (~np.isnan(raw)).mean(axis=0) >= share


def clim_deviation(panel: Panel, q: np.ndarray, info_idx: int) -> dict[str, np.ndarray]:
    """Deviation of the current level from the same-season normal. The normal comes from
    observations at or before ``info_idx`` only (fold parameter) plus last year's price."""
    s_n, t_n = q.shape
    lg = np.log(q)
    doy = np.array([panel.day(t).timetuple().tm_yday - 1 for t in range(t_n)])
    out_clim = np.full((s_n, t_n), np.nan)
    out_ly = np.log(np.where(np.isnan(q), np.nan, q) / _nearest(q, 364))
    vol_reg = np.full((s_n, t_n), np.nan)
    for s in range(s_n):
        tr = np.arange(t_n) <= info_idx
        ok = tr & ~np.isnan(lg[s])
        if ok.sum() < 200:
            continue
        # per-series level removal by yearly centred mean, then doy profile of the residual
        yr = np.array([panel.day(t).year for t in range(t_n)])
        prof = np.full(366, np.nan)
        res = lg[s].copy()
        for y in np.unique(yr[ok]):
            m = ok & (yr == y)
            res[m] -= np.mean(lg[s, m])
        for d in range(366):
            near = ok & (np.minimum(np.abs(doy - d), 366 - np.abs(doy - d)) <= 7)
            if near.sum() >= 5:
                prof[d] = np.mean(res[near])
        # current deviation: 91-day mean level vs profile-implied level
        with np.errstate(all="ignore"):
            ref = np.nanmean(np.where(ok[None, :], lg[s][None, :], np.nan))
        out_clim[s] = lg[s] - ref - prof[doy]
    st = state_features(q, q, [])
    sig = st["vol28"]
    for s in range(s_n):
        ok = (np.arange(t_n) <= info_idx) & ~np.isnan(sig[s])
        if ok.sum() >= 50:
            vol_reg[s] = sig[s] / np.mean(sig[s][ok])
    return {"dev_clim": out_clim, "dev_ly": out_ly, "vol_regime": vol_reg}


__all__ = ["state_features", "eligible_state", "calendar_table", "timedelta"]
