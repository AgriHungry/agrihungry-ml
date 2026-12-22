"""Follow-up 3: a few more settings of the statistical models (window length, no log)."""

from __future__ import annotations

import warnings

import numpy as np

from agrihungry_ml.research.core import PreparedPanel
from agrihungry_ml.research.folds import Fold, Tasks
from agrihungry_ml.research.runner import Run
from agrihungry_ml.research.seqmodels import STEPS, _frame

# name -> (model, window in days, log scale). The earlier run used (model, 730, log).
VARIANTS: dict[str, tuple[str, int, bool]] = {
    "ets_w182": ("ets", 182, True),
    "ets_raw": ("ets", 730, False),
    "theta_w182": ("theta", 182, True),
    "theta_raw": ("theta", 730, False),
    "arima_w365": ("arima", 365, True),
}


def predict(pp: PreparedPanel, fold: Fold, tasks: Tasks, grid: np.ndarray, name: str) -> np.ndarray:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS, AutoTheta

    kind, window, log = VARIANTS[name]
    out = np.full(len(tasks), np.nan)
    for c in np.unique(tasks.cut[grid]):
        model = {
            "ets": lambda: AutoETS(model="ZZN", season_length=1),
            "theta": lambda: AutoTheta(season_length=1),
            "arima": lambda: AutoARIMA(
                season_length=1, max_p=3, max_q=3, max_d=2, stepwise=True, approximation=True
            ),
        }[kind]()
        df = _frame(pp, int(c), window)
        if not log:
            df = df.assign(y=np.exp(df["y"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = StatsForecast(models=[model], freq="D", n_jobs=1).forecast(df=df, h=STEPS)
        col = [x for x in fc.columns if x not in ("unique_id", "ds")][0]
        fc["step"] = fc.groupby("unique_id").cumcount() + 1
        look = dict(zip(zip(fc["unique_id"], fc["step"]), fc[col]))
        for i in np.flatnonzero(grid & (tasks.cut == c)):
            v = look.get((str(tasks.s[i]), int(tasks.target[i] - c)))
            if v is not None and np.isfinite(v):
                out[i] = float(np.exp(v)) if log else float(v)
    return out


def stage(run: Run, folds: list[Fold], names: list[str]) -> None:
    for name in names or list(VARIANTS):
        for f in folds:
            path = run.path("statx", name, f)
            if path.exists():
                continue
            ftab, tasks = run.table(f)
            np.savez_compressed(path, pred=predict(run.pp, f, tasks, ftab.grid, name))
            print(f"statx {name} {f.name}", flush=True)
