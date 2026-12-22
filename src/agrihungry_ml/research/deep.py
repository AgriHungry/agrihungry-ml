"""Follow-up 3: tuned deep forecasters (GPU, optional ``research`` group).

Two groups:

* ``ratio_*`` - a small LSTM/GRU written here. It reads a window that ends at the cutoff and
  predicts ``log(price at target / last observed price)`` for the four horizons at once (the same
  label as the tree models); the loss is masked to real observations. Tuned **per fold** on the
  last six months of the training window, then refitted on the whole window.
* ``nf_*`` - neuralforecast models. The configuration is chosen once, on two validation windows
  that end before the first search fold (so it precedes every fold), then retrained per fold.

Nothing after a fold's information date is used for fitting or for choosing a configuration.
"""

from __future__ import annotations

import json
import logging
import math
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from agrihungry_ml.research import evalr
from agrihungry_ml.research import features as ft
from agrihungry_ml.research.core import PreparedPanel, test_tasks
from agrihungry_ml.research.folds import HORIZONS, LAG, Fold, Tasks, _add_months
from agrihungry_ml.research.runner import Run, write_json

STEPS = 29  # h_max + lag
INNER_MONTHS = 6
# Validation windows for the neuralforecast configuration search: both end before fold F1.
PRE_FOLDS = (
    Fold("V1", date(2023, 9, 1), date(2023, 11, 30)),
    Fold("V2", date(2023, 12, 1), date(2024, 2, 29)),
)


GPU_MEMORY_FRACTION = 0.6  # of the card; the rest stays free for the desktop


def release_memory() -> None:
    """Return cached CUDA blocks between trainings. On Windows the cache of many differently
    shaped trainings otherwise grows into committed host memory until the machine runs out."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def limit_gpu_memory() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)


# --- direct log-ratio recurrent network ----------------------------------------------------------
def ratio_arrays(pp: PreparedPanel, wholesale: dict | None = None) -> dict[str, np.ndarray]:
    """Daily (S, T) inputs; column ``t`` uses data of days ``<= t`` only."""
    p = pp.panel
    raw = pp.raw
    filled = ft.fill_forward(raw, limit=10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nat = np.stack(
            [np.nanmedian(filled[p.item == i], axis=0) for i in range(len(p.item_names))]
        )
    doy = np.array([p.day(t).timetuple().tm_yday for t in range(p.n_days + STEPS + 1)])
    ang = 2 * math.pi * doy / 365.25
    out = {
        "log": np.log(filled),
        "obs": (~np.isnan(raw)).astype(float),
        "nat": np.log(nat[p.item]),
        "sin": np.sin(ang),
        "cos": np.cos(ang),
    }
    if wholesale is not None:
        out["wh"] = wholesale["vwap"]  # (S, T) log wholesale price, NaN before the first day
        out["whv"] = wholesale["vol"]  # (S, T) log volume relative to its trailing 28 days
    return out


def wholesale_arrays(pp: PreparedPanel, raw_dir: Path) -> dict[str, np.ndarray]:
    """Causal daily wholesale series on the panel's day index (trailing 7-day volume-weighted
    price in logs, and the 7-day / 28-day volume ratio)."""
    from agrihungry_ml.research import wholesale as wh

    p = pp.panel
    off = (p.start - wh.START).days
    price = np.full((len(p.keys), p.n_days), np.nan)
    vol = np.zeros((len(p.keys), p.n_days))
    for i, item in enumerate(p.item_names):
        d = wh.parse_days(raw_dir, item, p.end)
        ok = ~np.isnan(d["vol"])
        v0, w0 = np.where(ok, d["vol"], 0.0), np.where(ok, d["value"], 0.0)
        with np.errstate(all="ignore"):
            lp = np.log(wh._ws(w0, 7) / wh._ws(v0, 7))
            n7 = np.maximum(wh._ws(ok.astype(float), 7), 1)
            n28 = np.maximum(wh._ws(ok.astype(float), 28), 1)
            lv = np.log((wh._ws(v0, 7) / n7) / (wh._ws(v0, 28) / n28))
        sel = p.item == i
        price[sel] = lp[off : off + p.n_days]
        vol[sel] = np.nan_to_num(lv[off : off + p.n_days], neginf=0.0, posinf=0.0)
    return {"vwap": price, "vol": vol}


def ratio_samples(pp: PreparedPanel, fold: Fold) -> dict[str, np.ndarray]:
    """Training origins (series, cutoff) with log-ratio labels per horizon. A label is used only
    if its target day is at or before the fold's last label day (same rule as the trees)."""
    p = pp.panel
    raw = pp.raw
    label_cut = p.idx(fold.test_start) - LAG
    s, c = np.nonzero(pp.elig[:, : min(label_cut, p.n_days)])
    anchor = raw[s, pp.ri[s, c]]
    y = np.full((len(s), len(HORIZONS)), np.nan)
    tgt = np.zeros((len(s), len(HORIZONS)), dtype=np.int64)
    for j, h in enumerate(HORIZONS):
        t = c + h + LAG
        tgt[:, j] = t
        ok = (t <= label_cut) & (t < p.n_days)
        y[ok, j] = np.log(raw[s[ok], t[ok]] / anchor[ok])
    keep = (~np.isnan(y)).any(axis=1)
    return {"s": s[keep], "c": c[keep], "y": y[keep], "tgt": tgt[keep], "label_cut": label_cut}


class _Data:
    def __init__(self, arrays: dict, pp: PreparedPanel, device):
        import torch

        self.torch = torch
        self.device = device
        if str(device) == "cpu":
            # the oneDNN recurrent backward pass crashes with an access violation on Windows
            torch.backends.mkldnn.enabled = False
        p = pp.panel

        def t(a, dtype=torch.float32):
            return torch.as_tensor(np.nan_to_num(a), dtype=dtype, device=device)

        self.log = t(arrays["log"])
        self.obs = t(arrays["obs"])
        self.nat = t(arrays["nat"])
        self.sin, self.cos = t(arrays["sin"]), t(arrays["cos"])
        self.has_wh = "wh" in arrays
        if self.has_wh:
            self.wh = torch.as_tensor(arrays["wh"], dtype=torch.float32, device=device)
            self.whv = t(arrays["whv"])
        # raw last observation (anchor) per (s, c)
        li = np.maximum(pp.ri, 0)
        self.anchor = t(np.log(np.nan_to_num(np.take_along_axis(pp.raw, li, axis=1), nan=1.0)))
        vol = ft.state_features(pp.raw, pp.raw, pp.groups)
        self.stat = t(np.stack([vol["dev_mean28"], vol["dev_mean91"], vol["vol28"]], axis=2) * 10)
        regions = sorted(set(p.region))
        self.item = torch.as_tensor(p.item, dtype=torch.long, device=device)
        self.region = torch.as_tensor([regions.index(r) for r in p.region], device=device)

    def batch(self, s, c, length: int):
        torch = self.torch
        idx = c[:, None] - torch.arange(length - 1, -1, -1, device=self.device)[None, :]
        valid = (idx >= 0).float()
        idx = idx.clamp(min=0)
        row = s[:, None]
        anchor = self.anchor[s, c][:, None]
        lg = self.log[row, idx]
        ch = [
            (lg - anchor) * 10 * valid * (lg != 0),
            self.obs[row, idx] * valid,
            (self.nat[row, idx] - self.nat[s, c][:, None]) * 10 * valid,
            self.sin[idx],
            self.cos[idx],
        ]
        static = [self.stat[s, c]]
        if self.has_wh:
            w = self.wh[row, idx]
            now = self.wh[s, c][:, None]
            ch.append(torch.nan_to_num((w - now) * 10) * valid)
            ch.append(self.whv[row, idx] * valid)
            spread = torch.nan_to_num(anchor - now)  # log retail - log wholesale
            static.append(spread / 2)
        h = torch.as_tensor(HORIZONS, device=self.device)
        tgt = c[:, None] + h[None, :] + LAG
        static += [self.sin[tgt], self.cos[tgt]]
        return torch.stack(ch, dim=2), torch.cat(static, dim=1), self.item[s], self.region[s]


def _net(torch, cfg: dict, n_ch: int, n_static: int):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            hid = cfg["hidden"]
            rnn = nn.LSTM if cfg["cell"] == "lstm" else nn.GRU
            self.rnn = rnn(
                n_ch,
                hid,
                num_layers=cfg["layers"],
                batch_first=True,
                dropout=cfg["dropout"] if cfg["layers"] > 1 else 0.0,
            )
            self.item = nn.Embedding(2, 4)
            self.region = nn.Embedding(14, 8)
            self.head = nn.Sequential(
                nn.Linear(hid + n_static + 12, hid),
                nn.GELU(),
                nn.Dropout(cfg["dropout"]),
                nn.Linear(hid, len(HORIZONS)),
            )
            nn.init.zeros_(self.head[-1].weight)  # start at persistence
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, x, static, item, region):
            out, _ = self.rnn(x)
            z = torch.cat([out[:, -1], static, self.item(item), self.region(region)], dim=1)
            return self.head(z) / 10  # network works in units of 10 % log change

    return Net()


def train_ratio(
    data: _Data,
    smp: dict,
    cfg: dict,
    seed: int,
    train_rows: np.ndarray,
    epochs: int,
    val=None,
    patience: int = 6,
):
    """Train on ``train_rows``; with ``val = (rows, label_mask)`` keep the best epoch.
    Returns (model, best_epoch, best_val)."""
    import torch

    torch.manual_seed(seed)
    dev = data.device
    s = torch.as_tensor(smp["s"], device=dev)
    c = torch.as_tensor(smp["c"], device=dev)
    y = torch.as_tensor(np.nan_to_num(smp["y"]), dtype=torch.float32, device=dev)
    m = torch.as_tensor(smp["mask"], dtype=torch.float32, device=dev)
    x0, st0, _, _ = data.batch(s[:2], c[:2], cfg["length"])
    net = _net(torch, cfg, x0.shape[2], st0.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    rows = torch.as_tensor(np.flatnonzero(train_rows), device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bs = cfg["batch"]

    def loss_fn(pred, target, mask):
        e = pred - target
        if cfg["loss"] == "huber":
            d = 0.05
            l_ = torch.where(e.abs() < d, 0.5 * e * e / d, e.abs() - 0.5 * d)
        else:
            l_ = e.abs()
        return (l_ * mask).sum() / mask.sum().clamp(min=1)

    best, best_ep, best_state, bad = np.inf, epochs, None, 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = rows[torch.randperm(len(rows), generator=gen).to(dev)]
        for i in range(0, len(perm), bs):
            b = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            pred = net(*data.batch(s[b], c[b], cfg["length"]))
            loss_fn(pred, y[b], m[b]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if val is None:
            continue
        v_rows, v_mask = val
        vr = np.flatnonzero(v_rows)
        pred = predict_ratio(net, data, smp["s"][vr], smp["c"][vr], cfg["length"])
        vm = v_mask[vr]
        yy = np.nan_to_num(smp["y"][vr])
        score = float(
            np.mean(
                [
                    np.abs(pred[:, j] - yy[:, j])[vm[:, j] > 0].mean()
                    / np.abs(yy[:, j])[vm[:, j] > 0].mean()
                    for j in range(len(HORIZONS))
                    if vm[:, j].sum() > 0
                ]
            )
        )
        if score < best - 1e-4:
            best, best_ep, bad = score, ep, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best_ep, best


def predict_ratio(net, data: _Data, s: np.ndarray, c: np.ndarray, length: int) -> np.ndarray:
    import torch

    net.eval()
    st = torch.as_tensor(s, device=data.device)
    ct = torch.as_tensor(c, device=data.device)
    out = []
    with torch.no_grad():
        for i in range(0, len(st), 1024):
            out.append(net(*data.batch(st[i : i + 1024], ct[i : i + 1024], length)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(HORIZONS)))


def ratio_configs(n: int, seed: int = 115) -> list[dict]:
    rng = np.random.default_rng(seed)
    first = {"cell": "gru", "length": 56, "hidden": 48, "layers": 1, "dropout": 0.1,
             "lr": 2e-3, "wd": 1e-2, "batch": 512, "loss": "mae"}  # fmt: skip
    out = [first]
    for _ in range(n - 1):
        out.append(
            {
                "length": int(rng.choice([28, 56, 112, 182])),
                "hidden": int(rng.choice([24, 48, 96])),
                "layers": int(rng.choice([1, 2])),
                "dropout": float(rng.choice([0.0, 0.1, 0.3])),
                "lr": float(rng.choice([5e-4, 1e-3, 2e-3, 5e-3])),
                "wd": float(rng.choice([1e-4, 1e-2, 1e-1])),
                "batch": int(rng.choice([256, 512, 1024])),
                "loss": str(rng.choice(["mae", "huber"])),
            }
        )
    return out


def ratio_fold(
    pp: PreparedPanel,
    data: _Data,
    fold: Fold,
    tasks: Tasks,
    cell: str,
    seeds: list[int],
    n_configs: int,
    max_epochs: int,
) -> tuple[dict[int, np.ndarray], dict]:
    """Tune on the inner window (targets in the last six months before the fold), refit on all
    training rows for the chosen number of epochs, predict every test task."""
    p = pp.panel
    smp = ratio_samples(pp, fold)
    inner_start = p.idx(_add_months(fold.test_start, -INNER_MONTHS))
    full_mask = (~np.isnan(smp["y"])).astype(np.float32)
    fit_mask = full_mask * (smp["tgt"] < inner_start)
    val_mask = full_mask * (smp["c"][:, None] >= inner_start - LAG)
    fit_rows = fit_mask.sum(axis=1) > 0
    val_rows = val_mask.sum(axis=1) > 0
    trials = []
    for k, cfg in enumerate(ratio_configs(n_configs)):
        cfg = {**cfg, "cell": cell}
        smp["mask"] = fit_mask
        _, ep, score = train_ratio(
            data, smp, cfg, 7000 + k, fit_rows, max_epochs, val=(val_rows, val_mask)
        )
        trials.append({"cfg": cfg, "epochs": ep, "inner_score": score})
        release_memory()
    best = min(trials, key=lambda t: t["inner_score"])
    smp["mask"] = full_mask
    preds: dict[int, np.ndarray] = {}
    rows = full_mask.sum(axis=1) > 0
    pairs = np.stack([tasks.s, tasks.cut], axis=1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    hcol = np.array([HORIZONS.index(int(h)) for h in tasks.h])
    last = pp.raw[tasks.s, pp.ri[tasks.s, tasks.cut]]
    for seed in seeds:
        net, _, _ = train_ratio(data, smp, best["cfg"], seed, rows, best["epochs"])
        out = predict_ratio(net, data, uniq[:, 0], uniq[:, 1], best["cfg"]["length"])
        price = last * np.exp(out[inv.ravel(), hcol])
        del net
        release_memory()
        preds[seed] = np.clip(price, last / 5, last * 5)
    return preds, {"best": best, "trials": trials}


def stage_ratio(run: Run, folds: list[Fold], cfg: dict, wholesale_dir: Path | None) -> None:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    limit_gpu_memory()
    pp = run.pp
    seeds = cfg.get("seeds", [1, 2, 3])
    variants = [("ratio_gru", "gru", False), ("ratio_lstm", "lstm", False)]
    if wholesale_dir is not None:
        variants.append(("ratio_gru_wh", "gru", True))
    for name, cell, use_wh in variants:
        arrays = ratio_arrays(pp, wholesale_arrays(pp, wholesale_dir) if use_wh else None)
        data = _Data(arrays, pp, dev)
        for f in folds:
            paths = {s: run.path("deep", f"{name}_s{s}", f) for s in seeds}
            if all(p.exists() for p in paths.values()):
                continue
            t0 = time.perf_counter()
            _, tasks = run.table(f)
            preds, info = ratio_fold(
                pp, data, f, tasks, cell, seeds,
                int(cfg.get("ratio_configs", 16)), int(cfg.get("ratio_epochs", 30)),
            )  # fmt: skip
            info["seconds"] = round(time.perf_counter() - t0, 1)
            write_json(run.path("deep", name, f).with_suffix(".json"), info)
            for s, v in preds.items():
                np.savez_compressed(paths[s], pred=v)
            print(
                f"{name} {f.name} inner {info['best']['inner_score']:.4f} "
                f"ep {info['best']['epochs']} {info['seconds']}s",
                flush=True,
            )


# --- neuralforecast models ------------------------------------------------------------------------
CALENDAR = ("doy_sin", "doy_cos", "dow_sin", "dow_cos", "d_seollal", "d_chuseok")


def _calendar_frame(pp: PreparedPanel, n_days: int) -> np.ndarray:
    p = pp.panel
    out = np.zeros((n_days, len(CALENDAR)), dtype=np.float32)
    for t in range(n_days):
        d = p.day(t)
        v = ft.calendar_values(d, "onion")
        out[t] = (
            v["target_doy_sin"],
            v["target_doy_cos"],
            math.sin(2 * math.pi * d.weekday() / 7),
            math.cos(2 * math.pi * d.weekday() / 7),
            v["d_seollal"] / 60,
            v["d_chuseok"] / 60,
        )
    return out


def nf_frame(
    pp: PreparedPanel,
    series: list[tuple[str, int, int]],
    window: int,
    cal: np.ndarray | None,
):
    """Long frame for ``(unique_id, series, cutoff)`` triples: log of the carried-forward price,
    days ``<= cutoff`` only, plus (optionally) calendar columns."""
    import pandas as pd

    p = pp.panel
    filled = ft.fill_forward(pp.raw, limit=10_000)  # causal carry-forward
    base = np.datetime64(p.start.isoformat())
    parts = []
    for uid, s, cut in series:
        lo = max(0, cut + 1 - window)
        y = filled[s, lo : cut + 1]
        ok = ~np.isnan(y)
        if ok.sum() < 60:
            continue
        first = int(np.argmax(ok))
        days = np.arange(lo + first, cut + 1)
        d = {"unique_id": uid, "ds": (base + days).astype("datetime64[ns]"), "y": np.log(y[first:])}
        if cal is not None:
            for j, c in enumerate(CALENDAR):
                d[c] = cal[days, j]
        parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True)


def _nf_model(cfg: dict, seed: int):
    import torch
    from neuralforecast import models as M
    from neuralforecast.losses.pytorch import MAE, HuberLoss

    kind = cfg["kind"]
    loss = HuberLoss(delta=0.5) if cfg.get("loss") == "huber" else MAE()
    common = {
        "h": STEPS,
        "input_size": cfg["input_size"],
        "max_steps": cfg["max_steps"],
        "learning_rate": cfg["lr"],
        "batch_size": cfg.get("batch", 28),
        "scaler_type": cfg["scaler"],
        "loss": loss,
        "random_seed": seed,
        "start_padding_enabled": True,
        "enable_progress_bar": False,
        "enable_checkpointing": False,
        "logger": False,
        "enable_model_summary": False,
        "accelerator": "gpu" if torch.cuda.is_available() and not cfg.get("cpu") else "cpu",
        "devices": 1,
        "windows_batch_size": cfg.get("windows", 256),
        "inference_windows_batch_size": 256,  # keeps one process well under the host memory limit
    }
    if cfg.get("early_stop"):
        common |= {"early_stop_patience_steps": 4, "val_check_steps": 50}
    exog = list(CALENDAR) if cfg.get("exog") else None
    if exog:
        common["futr_exog_list"] = exog
    if kind in ("lstm", "gru"):
        cls = M.LSTM if kind == "lstm" else M.GRU
        extra = {
            "encoder_n_layers": cfg.get("layers", 2),
            "encoder_hidden_size": cfg.get("hidden", 64),
            "decoder_layers": 2,
            "decoder_hidden_size": cfg.get("hidden", 64),
            "recurrent": cfg.get("recurrent", False),
        }
        if cfg.get("h_train"):
            extra["h_train"] = cfg["h_train"]
    elif kind == "nhits":
        cls = M.NHITS
        extra = {"mlp_units": 3 * [[cfg.get("hidden", 512)] * 2]}
        if cfg.get("pool"):
            extra["n_pool_kernel_size"] = cfg["pool"]
            extra["n_freq_downsample"] = cfg["downsample"]
    elif kind == "tft":
        cls = M.TFT
        extra = {"hidden_size": cfg.get("hidden", 32), "dropout": cfg.get("dropout", 0.1)}
    elif kind == "patchtst":
        cls = M.PatchTST
        extra = {
            "hidden_size": cfg.get("hidden", 32),
            "linear_hidden_size": cfg.get("hidden", 32) * 2,
            "n_heads": 4,
            "patch_len": cfg.get("patch", 14),
            "stride": cfg.get("patch", 14) // 2,
            "dropout": cfg.get("dropout", 0.2),
        }
    elif kind == "tide":
        cls = M.TiDE
        extra = {"hidden_size": cfg.get("hidden", 128), "dropout": cfg.get("dropout", 0.3)}
    elif kind == "dlinear":
        cls = M.DLinear
        extra = {}
    else:
        raise ValueError(f"unknown neuralforecast kind {kind}")
    return cls(**common, **extra)


def nf_predict(
    pp: PreparedPanel, fold: Fold, tasks: Tasks, grid: np.ndarray, cfg: dict, seed: int
) -> np.ndarray:
    """Train on history up to the fold's information date, predict every weekly-grid cutoff of
    the fold from the history truncated at that cutoff (one predict call, one pseudo-series per
    (series, cutoff))."""
    from neuralforecast import NeuralForecast

    for name in ("pytorch_lightning", "lightning.pytorch", "lightning.fabric"):
        logging.getLogger(name).setLevel(logging.ERROR)
    p = pp.panel
    info = p.idx(fold.info_date)
    n_s = len(p.keys)
    cal = _calendar_frame(pp, p.n_days + STEPS + 1) if cfg.get("exog") else None
    cuts = np.unique(tasks.cut[grid])
    out = np.full(len(tasks), np.nan)
    groups = (
        [np.flatnonzero(p.item == i) for i in range(len(p.item_names))]
        if cfg.get("per_item")
        else [np.arange(n_s)]
    )
    val = 84 if cfg.get("early_stop") else 0
    window = max(400, cfg["input_size"] + 1)
    for g in groups:
        train = nf_frame(pp, [(str(s), int(s), info) for s in g], 100_000, cal)
        if val:  # early stopping holds out the last days: very short series cannot spare them
            size = train.groupby("unique_id")["ds"].transform("size")
            train = train[size >= val + STEPS + 60]
        nf = NeuralForecast(models=[_nf_model(cfg, seed)], freq="D")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nf.fit(df=train, val_size=val)
            series = [(f"{s}@{c}", int(s), int(c)) for c in cuts for s in g]
            hist = nf_frame(pp, series, window, cal)
            futr = None
            if cal is not None:
                futr = _future_frame(pp, hist, cal)
            fc = nf.predict(df=hist, futr_df=futr)
        if "unique_id" not in fc.columns:
            fc = fc.reset_index()
        col = [x for x in fc.columns if x not in ("unique_id", "ds", "index")][0]
        fc["step"] = fc.groupby("unique_id").cumcount() + 1
        look = dict(zip(zip(fc["unique_id"], fc["step"]), fc[col]))
        del nf
        release_memory()
        sel = grid & np.isin(tasks.s, g)
        for i in np.flatnonzero(sel):
            v = look.get((f"{tasks.s[i]}@{tasks.cut[i]}", int(tasks.target[i] - tasks.cut[i])))
            if v is not None and np.isfinite(v):
                out[i] = float(np.exp(v))
    return out


def _future_frame(pp: PreparedPanel, hist, cal: np.ndarray):
    import pandas as pd

    last = hist.groupby("unique_id", sort=False)["ds"].max()
    base = np.datetime64(pp.panel.start.isoformat())
    cut = ((last.to_numpy().astype("datetime64[D]") - base).astype(int))[:, None]
    days = (cut + np.arange(1, STEPS + 1)[None, :]).ravel()
    d = {
        "unique_id": np.repeat(last.index.to_numpy(), STEPS),
        "ds": (base + days).astype("datetime64[ns]"),
    }
    for j, c in enumerate(CALENDAR):
        d[c] = cal[days, j]
    return pd.DataFrame(d)


def _c(kind, **kw) -> dict:
    base = {"kind": kind, "input_size": 84, "max_steps": 400, "lr": 1e-3, "scaler": "robust",
            "loss": "mae"}  # fmt: skip
    return {**base, **kw}


# The configurations tried (hand-picked, one or two factors changed from the first of each list).
NF_SPACE: dict[str, list[dict]] = {
    # Note: with ``recurrent=False`` and input_size >= h this neuralforecast version decodes
    # forecast step k from the hidden state at position input_size - h + k, i.e. step 1 does not
    # see the last 28 days. The first entry keeps the old setting for reference.
    "lstm": [
        _c("lstm", hidden=64),
        _c("lstm", hidden=64, input_size=28, max_steps=800),
        _c("lstm", hidden=64, input_size=28, max_steps=800, scaler="standard", loss="huber"),
        _c("lstm", hidden=64, input_size=28, max_steps=800, exog=True),
        _c("lstm", hidden=64, recurrent=True),
        _c("lstm", hidden=64, recurrent=True, max_steps=1200, scaler="standard"),
        _c("lstm", hidden=64, recurrent=True, max_steps=800, input_size=28, exog=True),
        _c("lstm", hidden=64, recurrent=True, max_steps=800, h_train=29),
        _c("lstm", hidden=64, input_size=28, max_steps=1500, early_stop=True),
        _c("lstm", hidden=64, input_size=28, max_steps=800, per_item=True),
    ],
    "gru": [
        _c("gru", hidden=64),
        _c("gru", hidden=64, input_size=28, max_steps=800),
        _c("gru", hidden=64, input_size=28, max_steps=800, scaler="standard", loss="huber"),
        _c("gru", hidden=64, input_size=28, max_steps=800, exog=True),
        _c("gru", hidden=64, recurrent=True),
        _c("gru", hidden=64, recurrent=True, max_steps=1200, scaler="standard"),
        _c("gru", hidden=64, recurrent=True, max_steps=800, input_size=28, exog=True),
        _c("gru", hidden=64, recurrent=True, max_steps=800, h_train=29),
        _c("gru", hidden=64, input_size=28, max_steps=1500, early_stop=True),
        _c("gru", hidden=64, input_size=28, max_steps=800, per_item=True),
    ],
    "nhits": [
        _c("nhits", scaler="identity"),
        _c("nhits", scaler="standard"),
        _c("nhits", scaler="robust"),
        _c("nhits", scaler="robust", input_size=28),
        _c("nhits", scaler="robust", input_size=182),
        _c("nhits", scaler="robust", max_steps=1500, early_stop=True),
        _c("nhits", scaler="robust", max_steps=150),
        _c("nhits", scaler="robust", lr=2e-4),
        _c("nhits", scaler="robust", loss="huber"),
        _c("nhits", scaler="robust", exog=True),
        _c("nhits", scaler="robust", per_item=True),
        _c("nhits", scaler="robust", hidden=64, max_steps=300),
    ],
    "tft": [
        _c("tft", hidden=32, input_size=56, max_steps=300),
        _c("tft", hidden=32, input_size=56, max_steps=300, exog=True),
        _c("tft", hidden=64, input_size=84, max_steps=300, exog=True),
        _c("tft", hidden=32, input_size=56, max_steps=1000, exog=True, early_stop=True),
        _c("tft", hidden=32, input_size=56, max_steps=300, scaler="standard", loss="huber"),
    ],
    "patchtst": [
        _c("patchtst", scaler="identity"),
        _c("patchtst", scaler="robust"),
        _c("patchtst", scaler="robust", input_size=182),
        _c("patchtst", scaler="robust", max_steps=150),
        _c("patchtst", scaler="robust", lr=2e-4, loss="huber"),
        _c("patchtst", scaler="standard"),
    ],
    "tide": [
        _c("tide", scaler="robust"),
        _c("tide", scaler="robust", exog=True),
        _c("tide", scaler="robust", max_steps=150),
        _c("tide", scaler="robust", hidden=32, input_size=28),
        _c("tide", scaler="identity"),
        _c("tide", scaler="standard"),
    ],
    "dlinear": [
        _c("dlinear", scaler="identity"),
        _c("dlinear", scaler="robust"),
        _c("dlinear", scaler="robust", input_size=28),
        _c("dlinear", scaler="robust", input_size=182, loss="huber"),
        _c("dlinear", scaler="standard"),
        _c("dlinear", scaler="standard", max_steps=1500, input_size=28),
    ],
}


def _score_grid(run: Run, fold: Fold, pred: np.ndarray) -> float:
    ftab, _ = run.table(fold)
    p = np.where(np.isnan(pred), ftab.last, np.clip(pred, ftab.last / 5, ftab.last * 5))
    cells = evalr.cell_table([ftab], [p], len(run.pp.panel.item_names), "grid")
    return evalr.score(cells)


def nf_select(run: Run, kind: str) -> dict:
    """Pick one configuration per model kind on the two pre-fold windows (seed 7)."""
    out = run.out / "deep" / f"nf_select_{kind}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"trials": []}
    space = NF_SPACE[kind]
    for k in range(len(done["trials"]), len(space)):
        scores, secs = [], []
        t0 = time.perf_counter()
        for f in PRE_FOLDS:
            ftab, tasks = run.table(f)
            pred = nf_predict(run.pp, f, tasks, ftab.grid, space[k], 7)
            scores.append(_score_grid(run, f, pred))
            secs.append(time.perf_counter() - t0)
        done["trials"].append(
            {
                "cfg": space[k],
                "scores": scores,
                "score": float(np.mean(scores)),
                "seconds": round(time.perf_counter() - t0, 1),
            }  # fmt: skip
        )
        write_json(out, done)
        print(f"nf_select {kind}#{k} {np.mean(scores):.4f} {secs[-1]:.0f}s", flush=True)
    done["best"] = min(done["trials"], key=lambda t: t["score"])
    write_json(out, done)
    return done["best"]


def stage_nf(run: Run, folds: list[Fold], cfg: dict, kinds: list[str]) -> None:
    seeds = cfg.get("seeds", [1, 2, 3])
    limit_gpu_memory()
    for kind in kinds:
        best = nf_select(run, kind)["cfg"]
        for seed in seeds:
            for f in folds:
                path = run.path("deep", f"nf_{kind}_s{seed}", f)
                if path.exists():
                    continue
                ftab, tasks = run.table(f)
                t0 = time.perf_counter()
                pred = nf_predict(run.pp, f, tasks, ftab.grid, best, seed)
                secs = time.perf_counter() - t0
                np.savez_compressed(path, pred=pred, seconds=secs)
                print(
                    f"nf {kind} s{seed} {f.name} {_score_grid(run, f, pred):.4f} {secs:.0f}s",
                    flush=True,
                )


__all__ = ["stage_ratio", "stage_nf", "test_tasks", "timedelta"]
