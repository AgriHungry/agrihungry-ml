"""Statistical (statsforecast) and deep (neuralforecast, GPU) forecasters on the daily panel.

Irregular spacing: prices are observed on trading days only. Both families are fed a regular
*daily* series built by carrying the last observation forward (causal, gaps only in the *input*
history; evaluation actuals are always real observations), modelled on the log scale. Forecasts
are made from each weekly-grid cutoff and read at step ``target - cutoff`` (= h + lag).
"""

from __future__ import annotations

import warnings
from datetime import timedelta

import numpy as np

from agrihungry_ml.research import features as ft
from agrihungry_ml.research.core import PreparedPanel
from agrihungry_ml.research.folds import Fold, Tasks

STEPS = 29  # h_max + lag
WARM = 730


def _frame(pp: PreparedPanel, cut: int, window: int):
    import pandas as pd

    p = pp.panel
    filled = ft.fill_forward(pp.raw[:, : cut + 1], limit=10_000)
    parts = []
    for s in range(filled.shape[0]):
        lo = max(0, cut + 1 - window)
        y = filled[s, lo:]
        ok = ~np.isnan(y)
        if ok.sum() < 60:
            continue
        first = int(np.argmax(ok))
        y = y[first:]
        ds = pd.date_range(p.day(lo + first), periods=len(y), freq="D")
        parts.append(pd.DataFrame({"unique_id": str(s), "ds": ds, "y": np.log(y)}))
    return pd.concat(parts, ignore_index=True)


STAT_MODELS = ("ets", "arima", "theta", "mstl")


def stats_predictions(
    pp: PreparedPanel, fold: Fold, tasks: Tasks, grid: np.ndarray, models=STAT_MODELS
) -> dict:
    """Price forecasts per model for the grid tasks (NaN elsewhere)."""
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS, AutoTheta

    out = {m: np.full(len(tasks), np.nan) for m in models}
    cuts = np.unique(tasks.cut[grid])
    for c in cuts:
        idx = np.flatnonzero(grid & (tasks.cut == c))
        for m in models:
            if m == "mstl":
                from statsforecast.models import MSTL

                mod = MSTL(
                    season_length=[7, 365], trend_forecaster=AutoETS(model="ZZN", season_length=1)
                )
                df = _frame(pp, int(c), 1100)
            else:
                mod = {
                    "ets": AutoETS(model="ZZN", season_length=1),
                    "arima": AutoARIMA(
                        season_length=1,
                        max_p=3,
                        max_q=3,
                        max_d=2,
                        stepwise=True,
                        approximation=True,
                    ),
                    "theta": AutoTheta(season_length=1),
                }[m]
                df = _frame(pp, int(c), WARM)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sf = StatsForecast(models=[mod], freq="D", n_jobs=1)
                fc = sf.forecast(df=df, h=STEPS)
            col = [x for x in fc.columns if x not in ("unique_id", "ds")][0]
            fc["step"] = fc.groupby("unique_id").cumcount() + 1
            look = {
                (u, st): v for u, st, v in zip(fc["unique_id"], fc["step"], fc[col], strict=True)
            }
            for i in idx:
                v = look.get((str(tasks.s[i]), int(tasks.target[i] - c)))
                if v is not None and np.isfinite(v):
                    out[m][i] = float(np.exp(v))
    return out


def nn_predictions(
    pp: PreparedPanel,
    fold: Fold,
    tasks: Tasks,
    grid: np.ndarray,
    kind: str,
    seed: int,
    max_steps: int = 400,
) -> np.ndarray:
    """Global N-HiTS / LSTM trained once per fold on the history up to the fold's information
    date (all series together, per-series standard scaling inside the model), then queried at
    every weekly-grid cutoff of the fold with the truncated history."""
    import logging

    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MAE
    from neuralforecast.models import LSTM, NHITS

    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    p = pp.panel
    info = p.idx(fold.info_date)
    common = {
        "h": STEPS, "input_size": 84, "max_steps": max_steps, "learning_rate": 1e-3, "batch_size": 32,
        "scaler_type": "standard", "loss": MAE(), "random_seed": seed, "start_padding_enabled": True,
        "enable_progress_bar": False, "enable_checkpointing": False, "logger": False,
        "enable_model_summary": False, "accelerator": "gpu" if torch.cuda.is_available() else "cpu", "devices": 1,
    }  # fmt: skip
    if kind == "nhits":
        mod = NHITS(**common)
    else:
        mod = LSTM(
            encoder_n_layers=2,
            encoder_hidden_size=64,
            decoder_layers=2,
            decoder_hidden_size=64,
            **common,
        )
    train = _frame(pp, info, 100000)
    nf = NeuralForecast(models=[mod], freq="D")
    nf.fit(df=train)
    out = np.full(len(tasks), np.nan)
    for c in np.unique(tasks.cut[grid]):
        df = _frame(pp, int(c), 400)
        fc = nf.predict(df=df)
        col = [x for x in fc.columns if x not in ("unique_id", "ds")][0]
        fc["step"] = fc.groupby("unique_id").cumcount() + 1
        look = {(u, st): v for u, st, v in zip(fc["unique_id"], fc["step"], fc[col], strict=True)}
        for i in np.flatnonzero(grid & (tasks.cut == c)):
            v = look.get((str(tasks.s[i]), int(tasks.target[i] - c)))
            if v is not None and np.isfinite(v):
                out[i] = float(np.exp(v))
    return out


__all__ = ["stats_predictions", "nn_predictions", "timedelta"]
