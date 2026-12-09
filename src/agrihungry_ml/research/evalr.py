"""Metrics over rolling-origin folds: per-fold ratios, wins, WAPE, bootstrap, intervals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agrihungry_ml.research.folds import HORIZONS

NOMINAL = 0.8
BIG_MOVE = 0.10
HOLD_BAND = 0.01  # |change vs last| <= 1 % counts as "unchanged" for direction hits


@dataclass
class FoldTable:
    """Eligible test tasks of one fold (common sample) with the raw reference quantities."""

    name: str
    s: np.ndarray
    h: np.ndarray
    target: np.ndarray
    cut: np.ndarray
    actual: np.ndarray
    last: np.ndarray  # persistence prediction (raw last observation)
    item: np.ndarray
    region: np.ndarray  # region index
    grid: np.ndarray  # weekly-grid origin mask

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{k: v for k, v in self.__dict__.items() if k != "name"})

    @classmethod
    def load(cls, name: str, path: Path) -> FoldTable:
        with np.load(path) as z:
            return cls(name, **{k: z[k] for k in z.files})


def _cell_mask(ft: FoldTable, item: int, h: int, sample: str) -> np.ndarray:
    m = (ft.item == item) & (ft.h == h)
    return m & ft.grid if sample == "grid" else m


def cell_table(
    tables: list[FoldTable], preds: list[np.ndarray], n_items: int, sample: str = "all"
) -> dict:
    """Per (item, h): fold ratios (model MAE / persistence MAE), mean, sd, fold wins, region wins,
    pooled MAE and WAPE_V1 (sum |err| / sum |actual|), pooled over the folds."""
    out: dict = {}
    for item in range(n_items):
        for h in HORIZONS:
            ratios, em, ep, act, reg_m, reg_p = [], [], [], [], [], []
            for t, p in zip(tables, preds, strict=True):
                m = _cell_mask(t, item, h, sample)
                if m.sum() < 5:
                    continue
                a, last, pr = t.actual[m], t.last[m], p[m]
                e_m, e_p = np.abs(pr - a), np.abs(last - a)
                ratios.append(e_m.mean() / e_p.mean() if e_p.mean() > 0 else np.nan)
                em.append(e_m)
                ep.append(e_p)
                act.append(a)
                reg_m.append((t.region[m], e_m))
                reg_p.append(e_p)
            if not ratios:
                continue
            em_all, ep_all, a_all = np.concatenate(em), np.concatenate(ep), np.concatenate(act)
            rg = np.concatenate([r for r, _ in reg_m])
            wins = 0
            regs = sorted(set(rg.tolist()))
            e_cat_m = np.concatenate([e for _, e in reg_m])
            for r in regs:
                wins += int(e_cat_m[rg == r].mean() < ep_all[rg == r].mean())
            r = np.array(ratios)
            out[(item, h)] = {
                "ratio_mean": float(np.nanmean(r)),
                "ratio_sd": float(np.nanstd(r, ddof=1)) if len(r) > 1 else float("nan"),
                "fold_ratios": r.tolist(),
                "fold_wins": int((r < 1).sum()),
                "n_folds": len(r),
                "region_wins": wins,
                "n_regions": len(regs),
                "mae": float(em_all.mean()),
                "mae_persistence": float(ep_all.mean()),
                "wape": float(em_all.sum() / a_all.sum()),
                "wape_persistence": float(ep_all.sum() / a_all.sum()),
                "n": int(len(a_all)),
            }
    return out


def score(cells: dict) -> float:
    """Selection score: mean over (item, h) cells of the fold-mean MAE ratio (lower is better)."""
    v = [c["ratio_mean"] for c in cells.values()]
    return float(np.mean(v)) if v else float("nan")


def week_ids(tables: list[FoldTable], day0: int = 0) -> list[np.ndarray]:
    return [(t.target + day0) // 7 for t in tables]


def paired_bootstrap(
    tables: list[FoldTable],
    pred_a: list[np.ndarray],
    pred_b: list[np.ndarray] | None,
    n_items: int,
    sample: str = "all",
    n_boot: int = 1000,
    seed: int = 0,
    only_h: int | None = None,
) -> dict:
    """Block bootstrap over target weeks. Reports the selection score of A (or A - B when B is
    given) with a 95 % interval. Resampling whole weeks keeps the within-week dependence between
    series and horizons; folds are pooled, so this also reflects fold-to-fold variation."""
    rng = np.random.default_rng(seed)
    use_pers = pred_b is None
    wk = np.concatenate([w for w in week_ids(tables)])
    uniq = np.unique(wk)
    rows = []  # per task: cell index, week, err_a, err_b
    for ti, t in enumerate(tables):
        for item in range(n_items):
            for hi, h in enumerate(HORIZONS):
                if only_h is not None and h != only_h:
                    continue
                m = _cell_mask(t, item, h, sample)
                if not m.any():
                    continue
                e_a = np.abs(pred_a[ti][m] - t.actual[m])
                e_b = np.abs((t.last[m] if use_pers else pred_b[ti][m]) - t.actual[m])  # type: ignore[index]
                rows.append(
                    (np.full(m.sum(), item * len(HORIZONS) + hi), ((t.target[m]) // 7), e_a, e_b)
                )
    cell = np.concatenate([r[0] for r in rows])
    week = np.concatenate([r[1] for r in rows])
    ea = np.concatenate([r[2] for r in rows])
    eb = np.concatenate([r[3] for r in rows])
    ncell = n_items * len(HORIZONS)
    wpos = np.searchsorted(uniq, week)
    # sums per (week, cell)
    sa = np.zeros((len(uniq), ncell))
    sb = np.zeros((len(uniq), ncell))
    cn = np.zeros((len(uniq), ncell))
    np.add.at(sa, (wpos, cell), ea)
    np.add.at(sb, (wpos, cell), eb)
    np.add.at(cn, (wpos, cell), 1)

    def stat(w: np.ndarray) -> float:
        a, b = (w @ sa), (w @ sb)
        ok = b > 0
        return float(np.mean(a[ok] / b[ok]))

    point = stat(np.ones(len(uniq)))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
        boots[i] = stat(w)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "score_ratio": point,
        "ci95": [float(lo), float(hi)],
        "distinct": bool(lo > 1 or hi < 1),
        "n_weeks": int(len(uniq)),
    }


def direction_metrics(
    tables: list[FoldTable], preds: list[np.ndarray], sample: str = "all"
) -> dict:
    """Direction hit rate (up/down/hold, band +-1 %) and +-10 % large-move precision/recall."""
    out = {}
    for h in HORIZONS:
        hit = n = tp = fp = fn = 0
        for t, p in zip(tables, preds, strict=True):
            m = (t.h == h) & (t.grid if sample == "grid" else True)
            ca = t.actual[m] / t.last[m] - 1
            cp = p[m] / t.last[m] - 1
            da = np.where(ca > HOLD_BAND, 1, np.where(ca < -HOLD_BAND, -1, 0))
            dp = np.where(cp > HOLD_BAND, 1, np.where(cp < -HOLD_BAND, -1, 0))
            hit += int((da == dp).sum())
            n += int(m.sum())
            ba, bp = np.abs(ca) >= BIG_MOVE, np.abs(cp) >= BIG_MOVE
            tp += int((ba & bp).sum())
            fp += int((~ba & bp).sum())
            fn += int((ba & ~bp).sum())
        out[h] = {
            "direction_acc": hit / n if n else float("nan"),
            "big_precision": tp / (tp + fp) if tp + fp else float("nan"),
            "big_recall": tp / (tp + fn) if tp + fn else float("nan"),
            "big_events": tp + fn,
            "n": n,
        }
    return out


def interval_metrics(
    tables: list[FoldTable],
    lo: list[np.ndarray],
    hi: list[np.ndarray],
    n_items: int,
    sample: str = "all",
) -> dict:
    """Coverage of the nominal 80 % interval, mean relative width and mean pinball loss
    (quantiles 0.1 and 0.9) per (item, h); pooled over folds. NaN rows are skipped."""
    out = {}
    for item in range(n_items):
        for h in HORIZONS:
            cov, wid, pin, n = [], [], [], 0
            for t, l_, u_ in zip(tables, lo, hi, strict=True):
                m = _cell_mask(t, item, h, sample) & ~np.isnan(l_) & ~np.isnan(u_)
                if not m.any():
                    continue
                a = t.actual[m]
                lw, up = np.minimum(l_[m], u_[m]), np.maximum(l_[m], u_[m])
                cov.append(((a >= lw) & (a <= up)).astype(float))
                wid.append((up - lw) / a)
                pin.append(
                    0.5
                    * (
                        np.maximum(0.1 * (a - lw), (0.1 - 1) * (a - lw))
                        + np.maximum(0.9 * (a - up), (0.9 - 1) * (a - up))
                    )
                )
                n += m.sum()
            if n:
                out[(item, h)] = {
                    "coverage": float(np.concatenate(cov).mean()),
                    "rel_width": float(np.concatenate(wid).mean()),
                    "pinball": float(np.concatenate(pin).mean()),
                    "n": int(n),
                }
    return out
