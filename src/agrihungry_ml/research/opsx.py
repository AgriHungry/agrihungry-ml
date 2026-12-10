"""Follow-up 3: cost of one daily batch per candidate (features + fit + predict for one origin
day, all series and horizons), one subprocess each, 2 CPU threads. Tuned settings are taken
from the last search fold: a daily batch would not tune."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from agrihungry_ml.research.folds import Fold, search_folds
from agrihungry_ml.research.runner import Run, write_json


def _fit(run: Run, fold: Fold, name: str, cfg: dict, done: set[str]) -> None:
    """Do the work a daily batch needs for ``name`` (members shared by combinations once)."""
    from agrihungry_ml.research import combine, trees
    from agrihungry_ml.research.learners import fit_predict

    if name in done:
        return
    done.add(name)
    cand = combine.registry()[name]
    kind, *rest = cand.recipe
    ftab, tasks = run.table(fold)
    one = np.zeros(len(tasks), bool)
    one[np.flatnonzero(ftab.grid & (tasks.cut == np.unique(tasks.cut[ftab.grid])[0]))] = True
    last_fold = search_folds()[-1]
    if kind == "persistence":
        return
    if kind in ("mean", "median", "stack"):
        for member in rest[0]:
            _fit(run, fold, member, cfg, done)
    elif kind == "switch":
        _fit(run, fold, rest[0], cfg, done)
    elif kind == "cache":
        recipe = rest[1]
        if recipe[0] == "tab":
            fit_predict(recipe[2], run.fold_data(recipe[1], fold))
        elif recipe[0] == "study":
            _, study, variant = recipe
            spec, learner_kind, _, _ = trees.STUDIES[study]
            path = run.out / "trees" / study / f"{last_fold.name}.json"
            trials = json.loads(path.read_text(encoding="utf-8"))["trials"]
            order = np.argsort([t["score"] for t in trials])
            fd = run.fold_data(spec, fold)
            for i in order[: 5 if variant == "top5" else 1]:
                fit_predict(trees.learner_of(learner_kind, trials[int(i)]["params"]), fd)
        elif recipe[0] == "stat":
            from agrihungry_ml.research import seqmodels

            seqmodels.stats_predictions(run.pp, fold, tasks, one, [recipe[1]])
        elif recipe[0] == "statx":
            from agrihungry_ml.research import statx

            statx.predict(run.pp, fold, tasks, one, recipe[1])
    elif kind == "seeds":
        _fit_deep(run, fold, name, rest, cfg, one)
    else:
        raise KeyError(kind)


def _fit_deep(run: Run, fold: Fold, name: str, rest, cfg: dict, one: np.ndarray) -> None:
    import torch

    from agrihungry_ml.research import deep

    torch.set_num_threads(2)
    torch.backends.mkldnn.enabled = False
    ftab, tasks = run.table(fold)
    seeds = cfg.get("deep", {}).get("seeds", [1, 2, 3])
    rel, recipe = rest
    last_fold = search_folds()[-1]
    if recipe[0] == "ratio":
        _, _, use_wh = recipe
        info = json.loads(
            (run.out / f"{rel}" / f"{last_fold.name}.json").read_text(encoding="utf-8")
        )["best"]
        wh = deep.wholesale_arrays(run.pp, Path(cfg["data"]["wholesale_dir"])) if use_wh else None
        data = deep._Data(deep.ratio_arrays(run.pp, wh), run.pp, "cpu")
        smp = deep.ratio_samples(run.pp, fold)
        smp["mask"] = (~np.isnan(smp["y"])).astype(np.float32)
        sel = np.flatnonzero(one)
        for seed in seeds:
            net, _, _ = deep.train_ratio(
                data, smp, info["cfg"], seed, smp["mask"].sum(axis=1) > 0, info["epochs"]
            )
            deep.predict_ratio(net, data, tasks.s[sel], tasks.cut[sel], info["cfg"]["length"])
        return
    path = run.out / "deep" / f"nf_select_{recipe[1]}.json"
    best = json.loads(path.read_text(encoding="utf-8"))["best"]["cfg"]
    for seed in seeds:
        deep.nf_predict(run.pp, fold, tasks, one, {**best, "cpu": True}, seed)


def ops_one(run: Run, name: str, cfg: dict) -> dict:
    from agrihungry_ml.models.boosting_compare import peak_memory_mb

    last = search_folds()[-1]
    fold = Fold("OPS", last.test_start, last.test_end)
    run.table(fold)
    t0 = time.perf_counter()
    done: set[str] = set()
    _fit(run, fold, name, cfg, done)
    return {
        "candidate": name,
        "seconds": round(time.perf_counter() - t0, 1),
        "peak_memory_mib": peak_memory_mb(),
        "members_fitted": sorted(done - {name}),
    }


def drive(config: Path, out: Path, names: list[str]) -> None:
    env = {**os.environ, "AGRI_THREADS": "2", "OMP_NUM_THREADS": "2",
           "PYTHONWARNINGS": "ignore", "PYTHONUTF8": "1"}  # fmt: skip
    path = out / "ops_followup.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    have = {r["candidate"] for r in results if "error" not in r}
    results = [r for r in results if "error" not in r]
    for name in names:
        if name in have:
            continue
        cmd = [sys.executable, "-m", "agrihungry_ml", "model-search", "--config", str(config),
               "--stage", "ops-followup-one", "--parts", name]  # fmt: skip
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)  # noqa: S603
        line = next((x for x in proc.stdout.splitlines() if x.startswith("OPS_JSON ")), None)
        results.append(
            json.loads(line[9:]) if line else {"candidate": name, "error": proc.stderr[-300:]}
        )
        print(results[-1], flush=True)
        write_json(path, results)
