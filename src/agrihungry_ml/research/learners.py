"""Tabular learners (trees, linear) behind one ``fit_predict(learner, FoldData)`` call."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np

from agrihungry_ml.research.core import IDS, FoldData

SEED = 115
MIN_TRAIN = 100
THREADS = int(os.environ.get("AGRI_THREADS", "4"))


def _lgb_params(cfg: dict[str, Any]) -> dict[str, Any]:
    obj = {"l1": "regression_l1", "l2": "regression", "huber": "huber", "quantile": "quantile"}[
        cfg.get("objective", "l1")
    ]
    p: dict[str, Any] = {
        "objective": obj,
        "learning_rate": cfg.get("lr", 0.05),
        "num_leaves": cfg.get("leaves", 7),
        "min_child_samples": cfg.get("min_child", 50),
        "feature_fraction": cfg.get("colsample", 0.8),
        "bagging_fraction": cfg.get("bagging", 0.8),
        "bagging_freq": 1,
        "lambda_l2": cfg.get("l2", 1.0),
        "seed": cfg.get("seed", SEED),
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": THREADS,
        "verbosity": -1,
    }
    if obj == "quantile":
        p["alpha"] = cfg.get("alpha", 0.5)
    if obj == "huber":
        p["alpha"] = cfg.get("huber_alpha", 0.05)  # in label units (log ratio ~ 5 %)
    return p


def _fit_lgbm(cfg, names, x, y, w, xt):
    import lightgbm as lgb

    cat = [names.index(c) for c in IDS if c in names]
    ds = lgb.Dataset(
        x, label=y, weight=w, feature_name=names, categorical_feature=cat, free_raw_data=False
    )
    params = _lgb_params(cfg)
    if cfg.get("monotone"):  # {feature name: -1 / +1}; not supported with the L1 objective
        params["monotone_constraints"] = [cfg["monotone"].get(n, 0) for n in names]
    m = lgb.train(params, ds, num_boost_round=cfg.get("trees", 100))
    return m.predict(xt)


def _fit_xgb(cfg, names, x, y, w, xt):
    import xgboost as xgb

    obj = {"l1": "reg:absoluteerror", "l2": "reg:squarederror", "huber": "reg:pseudohubererror"}[
        cfg.get("objective", "l1")
    ]
    m = xgb.XGBRegressor(
        objective=obj, n_estimators=cfg.get("trees", 150), max_depth=cfg.get("depth", 3),
        learning_rate=cfg.get("lr", 0.05), subsample=cfg.get("bagging", 0.8),
        colsample_bytree=cfg.get("colsample", 0.8),
        min_child_weight=cfg.get("min_child", 20), reg_lambda=cfg.get("l2", 1.0), tree_method="hist",
        n_jobs=THREADS, random_state=cfg.get("seed", SEED), verbosity=0,
    )  # fmt: skip
    m.fit(x, y, sample_weight=w)
    return m.predict(xt)


def _fit_cat(cfg, names, x, y, w, xt):
    import pandas as pd
    from catboost import CatBoostRegressor, Pool

    cat = [c for c in IDS if c in names]

    def frame(a):
        d = pd.DataFrame(a, columns=names)
        for c in cat:
            d[c] = d[c].astype(int)
        return d

    m = CatBoostRegressor(
        loss_function={"l1": "MAE", "l2": "RMSE", "huber": "Huber:delta=0.05"}[cfg.get("objective", "l1")],
        iterations=cfg.get("trees", 200), depth=cfg.get("depth", 4), learning_rate=cfg.get("lr", 0.05),
        random_seed=cfg.get("seed", SEED), thread_count=THREADS, verbose=0, allow_writing_files=False,
    )  # fmt: skip
    m.fit(Pool(frame(x), y, weight=w, cat_features=cat))
    return m.predict(Pool(frame(xt), cat_features=cat))


def _onehot(names, x):
    ids = [names.index(c) for c in IDS if c in names]
    keep = [i for i in range(x.shape[1]) if i not in ids]
    blocks = [np.nan_to_num(x[:, keep])]
    for i in ids:
        v = x[:, i].astype(int)
        blocks.append(np.eye(int(v.max()) + 1 if len(v) else 1)[v][:, :])
    return blocks


def _fit_linear(kind):
    def fit(cfg, names, x, y, w, xt):
        from sklearn.linear_model import ElasticNet, Ridge

        n_item = 16  # item (<=2) and region (<=14) one-hot width upper bound

        def enc(a):
            keep = [i for i, n in enumerate(names) if n not in IDS]
            out = [np.nan_to_num(a[:, keep])]
            for c in IDS:
                if c in names:
                    oh = np.zeros((len(a), n_item))
                    oh[np.arange(len(a)), a[:, names.index(c)].astype(int)] = 1.0
                    out.append(oh)
            return np.concatenate(out, axis=1)

        m = (
            Ridge(alpha=cfg.get("alpha", 100.0))
            if kind == "ridge"
            else ElasticNet(
                alpha=cfg.get("alpha", 1e-3), l1_ratio=cfg.get("l1_ratio", 0.5), max_iter=5000
            )
        )
        m.fit(enc(x), y, sample_weight=w) if kind == "ridge" else m.fit(enc(x), y)
        return m.predict(enc(xt))

    return fit


def _fit_twostage(cfg, names, x, y, w, xt):
    """(a) P(price changes within the horizon) by a binary LightGBM, (b) size of the change by an
    L1 LightGBM fitted on the changed rows only. ``mode='hard'``: predict the conditional size
    when P >= 0.5 else no change; ``mode='soft'``: P * size."""
    import lightgbm as lgb

    cat = [names.index(c) for c in IDS if c in names]
    changed = y != 0.0
    if changed.sum() < 50 or changed.all():
        return np.zeros(len(xt))
    base = _lgb_params({**cfg, "objective": "l1"})
    clf = lgb.train(
        {**base, "objective": "binary"},
        lgb.Dataset(x, label=changed.astype(float), feature_name=names, categorical_feature=cat),
        num_boost_round=cfg.get("trees", 100),
    )
    reg = lgb.train(
        base,
        lgb.Dataset(x[changed], label=y[changed], feature_name=names, categorical_feature=cat),
        num_boost_round=cfg.get("trees", 100),
    )
    prob, size = clf.predict(xt), reg.predict(xt)
    return np.where(prob >= 0.5, size, 0.0) if cfg.get("mode", "hard") == "hard" else prob * size


FITTERS: dict[str, Callable] = {
    "twostage": _fit_twostage,
    "lgbm": _fit_lgbm,
    "xgb": _fit_xgb,
    "cat": _fit_cat,
    "ridge": _fit_linear("ridge"),
    "enet": _fit_linear("enet"),
}


def fit_predict(cfg: dict[str, Any], fd: FoldData) -> np.ndarray:
    """Label-space predictions for every test task (NaN where a group had too little data)."""
    fit = FITTERS[cfg["kind"]]
    unit = cfg.get("unit", fd.spec.unit)
    names = list(fd.names)
    x_tr, x_te = fd.x_tr, fd.x_te
    if unit == "joint":
        x_tr = np.column_stack([x_tr, fd.h_tr])
        x_te = np.column_stack([x_te, fd.h_te])
        names = [*names, "horizon"]
    out = np.full(len(x_te), np.nan)
    hs = [None] if unit == "joint" else sorted(set(fd.h_te.tolist()))
    items = sorted(set(fd.item_te.tolist())) if unit == "per_item" else [None]
    for h in hs:
        for it in items:
            mt = np.ones(len(x_tr), bool) if h is None else fd.h_tr == h
            me = np.ones(len(x_te), bool) if h is None else fd.h_te == h
            if it is not None:
                mt &= fd.item_tr == it
                me &= fd.item_te == it
            if mt.sum() < MIN_TRAIN or not me.any():
                continue
            w = None if fd.w_tr is None else fd.w_tr[mt]
            out[me] = fit(cfg, names, x_tr[mt], fd.y_tr[mt], w, x_te[me])
    return out
