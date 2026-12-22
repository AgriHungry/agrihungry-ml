"""Follow-up 3: candidate registry, combinations (ensembles, per-horizon switch to persistence,
stacking), the overall ranking and the second reading of the sealed window.

Combination weights or switches of fold ``k`` come from folds before ``k`` only; for the sealed
window they come from the nine search folds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agrihungry_ml.research import evalr
from agrihungry_ml.research.core import Spec
from agrihungry_ml.research.folds import HORIZONS, Fold, final_fold
from agrihungry_ml.research.runner import Run, write_json
from agrihungry_ml.research.search import BASE_LGBM
from agrihungry_ml.research.trees import VARIANTS, WH_ALL


@dataclass(frozen=True)
class Candidate:
    group: str  # family shown in the ranking
    inputs: str  # "price" | "price+wholesale"
    recipe: tuple  # see ``Predictor._compute``


P, W = "price", "price+wholesale"
CAT = {"kind": "cat", "objective": "l1"}
XGB = {"kind": "xgb", "objective": "l1"}


def registry() -> dict[str, Candidate]:
    c: dict[str, Candidate] = {}

    def add(name, group, inputs, *recipe):
        c[name] = Candidate(group, inputs, recipe)

    add("persistence", "baseline", P, "persistence")
    add("lgbm_l1", "tree", P, "cache", "family/lgbm_l1", ("tab", Spec(), BASE_LGBM))
    add("cat_l1", "tree", P, "cache", "family/cat_l1", ("tab", Spec(), CAT))
    add("xgb_l1", "tree", P, "cache", "family/xgb_l1", ("tab", Spec(), XGB))
    add("lgbm_optuna15", "tree-tuned", P, "cache", "family/lgbm_optuna", None)
    for study, inputs in (("lgbm", P), ("xgb", P), ("lgbm", W), ("xgb", W)):
        tag = f"{study}_{'price' if inputs == P else 'wh'}"
        for v in VARIANTS:
            add(f"{tag}_{v}", "tree-tuned", inputs, "cache", f"trees/{tag}_{v}", ("study", tag, v))
    for tag, inputs in (("price", P), ("wh", W)):
        for r in ("positive", "top8", "top14"):
            add(
                f"select_{tag}_{r}", "tree-select", inputs, "cache", f"trees/select_{tag}_{r}", None
            )
        for n in ("huber", "huber_mono", "bag5"):
            add(f"{n}_{tag}", "tree-variant", inputs, "cache", f"trees/{n}_{tag}", None)
    for ln, learner in (("lgbm", BASE_LGBM), ("cat", CAT), ("xgb", XGB)):
        add(f"wh_all_{ln}", "tree", W, "cache", f"whdeep/all_{ln}", ("tab", WH_ALL, learner))
        add(
            f"wh_spread_{ln}", "tree", W, "cache", f"whdeep/spread_{ln}",
            ("tab", Spec(extras=("wh_spread",)), learner),
        )  # fmt: skip
    add("ens3_price", "ensemble", P, "median", ("lgbm_l1", "cat_l1", "xgb_l1"))
    add("ens3_wh", "ensemble", W, "median", ("wh_all_lgbm", "wh_all_cat", "wh_all_xgb"))
    add("ens3_wh_spread", "ensemble", W, "median",
        ("wh_spread_lgbm", "wh_spread_cat", "wh_spread_xgb"))  # fmt: skip
    # CatBoost was not tuned: the "tuned" ensembles use its default setting
    add("ens3_price_tuned", "ensemble", P, "median",
        ("lgbm_price_top5", "cat_l1", "xgb_price_top5"))  # fmt: skip
    add("ens3_wh_tuned", "ensemble", W, "median", ("lgbm_wh_top5", "wh_all_cat", "xgb_wh_top5"))
    add("ens_wh_all5", "ensemble", W, "mean",
        ("wh_all_lgbm", "wh_all_cat", "wh_all_xgb", "lgbm_wh_top5", "xgb_wh_top5"))  # fmt: skip
    # deep
    for name, cell, wh in (("ratio_gru", "gru", False), ("ratio_lstm", "lstm", False),
                           ("ratio_gru_wh", "gru", True)):  # fmt: skip
        add(name, "deep", W if wh else P, "seeds", f"deep/{name}", ("ratio", cell, wh))
    for kind in ("lstm", "gru", "nhits", "tft", "patchtst", "tide", "dlinear"):
        add(f"nf_{kind}", "deep", P, "seeds", f"deep/nf_{kind}", ("nf", kind))
    # the untuned networks of the first search (run1 cache), kept as reference rows
    for kind in ("nhits", "lstm"):
        add(f"run1_nn_{kind}", "deep-earlier", P, "seeds", f"family/nn_{kind}", None)
    # remaining rows of the first search (run1 caches), so one table holds everything
    for n in ("rolling_mean_28d", "rolling_median_28d", "seasonal_naive_52w", "mean_reversion"):
        add(n, "baseline", P, "baseline", n)
    for n in ("lgbm_l2", "lgbm_huber", "lgbm_q50", "lgbm_l1_per_item", "lgbm_l1_300t", "xgb_l2"):
        add(n, "tree", P, "cache", f"family/{n}", None)
    for n in ("ridge_std", "enet_std"):
        add(n, "linear", P, "cache", f"family/{n}", None)
    add("stat_mstl", "stat", P, "cache", "family/stat_mstl", None)
    for n, inputs in (
        ("wx_short", "price+weather"), ("wx_lagcum", "price+weather"),
        ("wx_origin", "price+weather"), ("wx_growth", "price+weather"),
        ("wx_lag_origin_growth", "price+weather"), ("rel_items", "price+related"),
        ("search_trend", "price+search"), ("wh_basic", W), ("wh_comp", W),
        ("H1_crop_calendar", P), ("H2_normal_level", P), ("H5_leadlag", P),
        ("H6_twostage_hard", P), ("H6_twostage_soft", P),
    ):  # fmt: skip
        add(f"input_{n}", "lgbm-input", inputs, "cache", f"external/{n}", None)
    # statistical
    for m in ("ets", "theta", "arima"):
        add(f"stat_{m}", "stat", P, "cache", f"family/stat_{m}", ("stat", m))
    for m in ("ets_w182", "ets_raw", "theta_w182", "theta_raw", "arima_w365"):
        add(f"stat_{m}", "stat", P, "cache", f"statx/{m}", ("statx", m))
    # mixes
    add("mix_ens3_theta", "mix", P, "mean", ("ens3_price", "stat_theta"))
    add("mix_ens3_ets182", "mix", P, "mean", ("ens3_price", "stat_ets_w182"))
    add("mix_ens3wh_theta", "mix", W, "mean", ("ens3_wh", "stat_theta"))
    add("mix_ens3_gru", "mix", P, "mean", ("ens3_price", "ratio_gru"))
    add("mix_ens3wh_gruwh", "mix", W, "mean", ("ens3_wh", "ratio_gru_wh"))
    # per-horizon switch between a model and persistence
    for base, inputs in (("ens3_price", P), ("ens3_wh", W), ("ens3_wh_tuned", W)):
        for rule in ("h1", "h1h7", "past_h", "past_item_h"):
            add(f"{base}|{rule}", "switch", inputs, "switch", base, rule)
    # stacking (non-negative weights on log ratios, absolute loss, per horizon)
    price_pool = ("ens3_price", "lgbm_price_top5", "stat_theta", "nf_nhits", "ratio_gru")
    wh_pool = ("ens3_wh", "ens3_wh_tuned", "ratio_gru_wh", "ens3_price", "ratio_gru")
    add("stack_price", "stack", P, "stack", price_pool)
    add("stack_wh", "stack", W, "stack", wh_pool)
    add("avg_stackpool_price", "ensemble", P, "mean", price_pool)
    add("avg_stackpool_wh", "ensemble", W, "mean", wh_pool)
    return c


def lad_weights(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """argmin_w>=0 sum |y - z w| (linear programme)."""
    from scipy import sparse
    from scipy.optimize import linprog

    n, k = z.shape
    eye = sparse.identity(n, format="csc")
    a_eq = sparse.hstack([sparse.csc_matrix(z), eye, -eye], format="csc")
    cost = np.concatenate([np.zeros(k), np.ones(2 * n)])
    res = linprog(cost, A_eq=a_eq, b_eq=y, bounds=(0, None), method="highs")
    if not res.success:  # pragma: no cover
        return np.full(k, 1.0 / k)
    return res.x[:k]


def switch_choice(
    tables, preds, upto: int, h: np.ndarray, item: np.ndarray, rule: str
) -> np.ndarray:
    """Boolean per task: use the model (True) or persistence. ``upto`` = number of earlier folds
    available. With no history: persistence at h1, model otherwise."""
    if rule == "h1":
        return h != 1
    if rule == "h1h7":
        return (h != 1) & (h != 7)
    use = h != 1
    if upto == 0:
        return use
    items = [None] if rule == "past_h" else sorted(set(item.tolist()))
    for hz in HORIZONS:
        for it in items:
            em = ep = 0.0
            for t, p in zip(tables[:upto], preds[:upto], strict=True):
                m = (t.h == hz) & t.grid
                if it is not None:
                    m &= t.item == it
                em += float(np.abs(p[m] - t.actual[m]).sum())
                ep += float(np.abs(t.last[m] - t.actual[m]).sum())
            if ep <= 0:
                continue
            sel = h == hz
            if it is not None:
                sel &= item == it
            use[sel] = em < ep
    return use


class Predictor:
    """Predictions of every candidate on a list of folds (search folds, or the sealed window with
    the search folds as history)."""

    def __init__(self, run: Run, folds: list[Fold], cfg: dict, history: Predictor | None = None):
        self.run, self.folds, self.cfg, self.history = run, folds, cfg, history
        self.reg = registry()
        self.memo: dict[str, list[np.ndarray]] = {}
        self.info: dict[str, dict] = {}

    def table(self, i: int):
        return self.run.table(self.folds[i])[0]

    def available(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except FileNotFoundError:
            return False

    def get(self, name: str) -> list[np.ndarray]:
        if name not in self.memo:
            self.memo[name] = self._clean(self._compute(name))
        return self.memo[name]

    def _clean(self, preds: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for i, p in enumerate(preds):
            last = self.table(i).last
            p = np.where(np.isfinite(p) & (p > 0), p, last)
            out.append(np.clip(p, last / 5.0, last * 5.0))
        return out

    def _load(self, rel: str, fold: Fold) -> np.ndarray:
        path = self.run.out / rel / f"{fold.name}.npz"
        if not path.is_file():
            raise FileNotFoundError(str(path))
        with np.load(path) as z:
            return z["pred"]

    def seed_preds(self, name: str) -> list[list[np.ndarray]]:
        """Per seed, per fold (cleaned)."""
        _, rel, recipe = self.reg[name].recipe
        seeds = self.cfg.get("deep", {}).get("seeds", [1, 2, 3])
        if self.history is not None:
            return self._final_seeds(name, recipe, seeds)
        return [self._clean([self._load(f"{rel}_s{s}", f) for f in self.folds]) for s in seeds]

    def _final_seeds(self, name: str, recipe: tuple, seeds: list[int]) -> list[list[np.ndarray]]:
        from agrihungry_ml.research import deep

        run, fold = self.run, self.folds[0]
        ftab, tasks = run.table(fold)
        dcfg = self.cfg.get("deep", {})
        if recipe[0] == "ratio":
            import torch

            _, cell, use_wh = recipe
            wh = (
                deep.wholesale_arrays(run.pp, Path(self.cfg["data"]["wholesale_dir"]))
                if use_wh
                else None
            )
            data = deep._Data(
                deep.ratio_arrays(run.pp, wh),
                run.pp,
                "cuda" if torch.cuda.is_available() else "cpu",
            )
            preds, info = deep.ratio_fold(
                run.pp, data, fold, tasks, cell, seeds,
                int(dcfg.get("ratio_configs", 16)), int(dcfg.get("ratio_epochs", 30)),
            )  # fmt: skip
            self.info[name] = info["best"]
            return [self._clean([preds[s]]) for s in seeds]
        kind = recipe[1]
        path = self.history.run.out / "deep" / f"nf_select_{kind}.json"
        best = json.loads(path.read_text(encoding="utf-8"))["best"]["cfg"]
        return [
            self._clean([deep.nf_predict(run.pp, fold, tasks, ftab.grid, best, s)]) for s in seeds
        ]

    def _compute(self, name: str) -> list[np.ndarray]:
        kind, *rest = self.reg[name].recipe
        n = len(self.folds)
        if kind == "persistence":
            return [self.table(i).last for i in range(n)]
        if kind == "baseline":
            return [self.run.baselines(f)[rest[0]] for f in self.folds]
        if kind == "cache":
            rel, recipe = rest
            if self.history is None:
                return [self._load(rel, f) for f in self.folds]
            return self._final_single(name, recipe)
        if kind == "seeds":
            per_seed = self.seed_preds(name)
            return [np.mean([s[i] for s in per_seed], axis=0) for i in range(n)]
        if kind in ("mean", "median"):
            members = [self.get(m) for m in rest[0]]
            fn = np.mean if kind == "mean" else np.median
            return [fn([m[i] for m in members], axis=0) for i in range(n)]
        if kind == "switch":
            base, rule = rest
            preds = self.get(base)
            past_t, past_p, offset = self._past(base)
            out = []
            for i in range(n):
                t = self.table(i)
                use = switch_choice(past_t, past_p, offset + i, t.h, t.item, rule)
                out.append(np.where(use, preds[i], t.last))
            return out
        if kind == "stack":
            return self._stack(name, rest[0])
        raise KeyError(kind)

    def _past(self, name: str):
        """(tables, predictions, number of folds before the first one of this predictor)."""
        if self.history is None:
            return [self.table(i) for i in range(len(self.folds))], self.get(name), 0
        h = self.history
        return [h.table(i) for i in range(len(h.folds))], h.get(name), len(h.folds)

    def _stack(self, name: str, members: tuple[str, ...]) -> list[np.ndarray]:
        member_now = [self.get(m) for m in members]
        past = [self._past(m) for m in members]
        tables, offset = past[0][0], past[0][2]
        out, weights = [], []
        for i in range(len(self.folds)):
            t = self.table(i)
            pred = np.mean([m[i] for m in member_now], axis=0)
            used = {}
            upto = offset + i
            for h in HORIZONS:
                if upto == 0:
                    continue
                z, y = [], []
                for j in range(upto):
                    m = (tables[j].h == h) & tables[j].grid
                    z.append(
                        np.stack([np.log(p[1][j][m] / tables[j].last[m]) for p in past], axis=1)
                    )
                    y.append(np.log(tables[j].actual[m] / tables[j].last[m]))
                w = lad_weights(np.concatenate(z), np.concatenate(y))
                sel = t.h == h
                zt = np.stack([np.log(mn[i][sel] / t.last[sel]) for mn in member_now], axis=1)
                pred[sel] = t.last[sel] * np.exp(zt @ w)
                used[str(h)] = dict(zip(members, np.round(w, 3).tolist(), strict=True))
            out.append(pred)
            weights.append(used)
        self.info[name] = {"weights_by_fold": weights}
        return out

    def _final_single(self, name: str, recipe) -> list[np.ndarray]:
        from agrihungry_ml.research import seqmodels, statx, trees

        run, fold = self.run, self.folds[0]
        ftab, tasks = run.table(fold)
        if recipe is None:
            raise KeyError(f"{name} cannot be scored on the sealed window")
        if recipe[0] == "tab":
            return run.tabular("followup", name, recipe[1], recipe[2], [fold])
        if recipe[0] == "study":
            _, study, variant = recipe
            trees.apply_fold(run, study, fold)
            return [np.load(run.path("trees", f"{study}_{variant}", fold))["pred"]]
        if recipe[0] == "stat":
            m = recipe[1]
            return [seqmodels.stats_predictions(run.pp, fold, tasks, ftab.grid, [m])[m]]
        if recipe[0] == "statx":
            return [statx.predict(run.pp, fold, tasks, ftab.grid, recipe[1])]
        raise KeyError(recipe[0])


def _summ(tables, preds, ref, n_items, names, boot, sample) -> dict:
    cells = evalr.cell_table(tables, preds, n_items, sample)
    out = {
        "score": evalr.score(cells),
        "vs_persistence": evalr.paired_bootstrap(tables, preds, None, n_items, sample, boot),
        "cells": {f"{names[i]}|h{h}": v for (i, h), v in cells.items()},
        "direction": evalr.direction_metrics(tables, preds, sample),
        "by_h": {
            h: float(np.mean([v["ratio_mean"] for (i, hh), v in cells.items() if hh == h]))
            for h in HORIZONS
        },
    }
    if ref is not None:
        out["vs_lgbm_l1"] = evalr.paired_bootstrap(tables, preds, ref, n_items, sample, boot)
    return out


def stage_combine(run: Run, folds: list[Fold], cfg: dict, boot: int) -> dict:
    pr = Predictor(run, folds, cfg)
    tables = [run.table(f)[0] for f in folds]
    names = run.pp.panel.item_names
    ref = pr.get("lgbm_l1")
    res: dict = {}
    for name, cand in pr.reg.items():
        if not pr.available(name):
            print(f"combine: {name} not available", flush=True)
            continue
        preds = pr.get(name)
        r = {"group": cand.group, "inputs": cand.inputs}
        r |= _summ(
            tables, preds, None if name == "lgbm_l1" else ref, len(names), names, boot, "grid"
        )
        # tabular candidates (and their combinations) also predict every task, not only the grid
        if (
            cand.group not in ("deep", "deep-earlier", "stat", "mix", "stack")
            and "stackpool" not in name
        ):
            r["score_all_tasks"] = evalr.score(evalr.cell_table(tables, preds, len(names), "all"))
        if cand.recipe[0] == "seeds":
            seeds = pr.seed_preds(name)
            sc = [evalr.score(evalr.cell_table(tables, s, len(names), "grid")) for s in seeds]
            r["seed_scores"] = sc
        if name in pr.info:
            r["info"] = pr.info[name]
        res[name] = r
        print(f"combine {name}: {r['score']:.4f}", flush=True)
    write_json(run.out / "followup_summary.json", res)
    return res


def stage_final(search_run: Run, final_run: Run, folds: list[Fold], cfg: dict, boot: int) -> dict:
    """Second reading of the sealed window: only the candidates named in ``[final] candidates``
    (at most five), fixed in the config before this call. Refuses to run twice."""
    out_path = final_run.out / "final_followup.json"
    if out_path.is_file():
        raise SystemExit("FINAL_ALREADY_SCORED: the sealed window is read once for this follow-up")
    cands = cfg["final"]["candidates"]
    if not 0 < len(cands) <= 5:
        raise SystemExit("FINAL_NEEDS_1_TO_5_CANDIDATES")
    history = Predictor(search_run, folds, cfg)
    fold = final_fold()
    pr = Predictor(final_run, [fold], cfg, history=history)
    tables = [final_run.table(fold)[0]]
    names = final_run.pp.panel.item_names
    preds = {n: pr.get(n) for n in cands}  # all predictions first, then score them together
    res: dict = {}
    for name in ["persistence", *cands]:
        p = pr.get(name) if name == "persistence" else preds[name]
        res[name] = _summ(tables, p, None, len(names), names, boot, "grid")
        res[name]["score_all_tasks"] = (
            None
            if pr.reg[name].group in ("deep", "stat", "stack", "mix")
            else evalr.score(evalr.cell_table(tables, p, len(names), "all"))
        )
        if name in pr.info:
            res[name]["info"] = pr.info[name]
    write_json(out_path, res)
    for name, r in res.items():
        print(f"final {name}: {r['score']:.4f}", flush=True)
    return res
