"""Follow-up 3 stages of the model search (deep models, bigger tree search, wholesale depth,
statistical variants, combinations, second reading of the sealed window)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from agrihungry_ml.research import core, external, folds, panel, runner


def make_run(cfg: dict, out: Path, sealed: bool = False) -> runner.Run:
    # Search stages: the panel physically ends at SEARCH_END (sealed window never loaded).
    pnl = panel.load_panel(Path(cfg["data"]["snapshot_dir"]), None if sealed else folds.SEARCH_END)
    return runner.Run(
        core.PreparedPanel(pnl), out / ("final" if sealed else "search"), external.provider(cfg)
    )


def run_stage(args: argparse.Namespace, cfg: dict, out: Path) -> int:
    t0 = time.perf_counter()
    stage = args.stage
    parts = args.parts.split(",") if args.parts else []
    F = folds.search_folds()
    boot = int(cfg["run"].get("bootstrap", 1000))
    if stage == "deep":
        from agrihungry_ml.research import deep

        run = make_run(cfg, out)
        todo = parts or ["ratio", *deep.NF_SPACE]
        if "ratio" in todo:
            wdir = Path(cfg["data"]["wholesale_dir"])
            deep.stage_ratio(run, F, cfg.get("deep", {}), wdir if wdir.is_dir() else None)
        deep.stage_nf(run, F, cfg.get("deep", {}), [p for p in todo if p != "ratio"])
    elif stage == "trees":
        from agrihungry_ml.research import trees

        run = make_run(cfg, out)
        # parts: study names and/or "select", "variants"; fold names restrict the folds
        sel = [f for f in F if f.name in parts] or F
        names = [p for p in parts if p in trees.STUDIES]
        if not parts:
            names = list(trees.STUDIES)
        trees.stage_tune(run, sel, names)
        if not parts or "select" in parts:
            trees.stage_select(run, sel)
        if not parts or "variants" in parts:
            trees.stage_variants(run, sel)
    elif stage == "wh-deep":
        from agrihungry_ml.research import whdeep

        run = make_run(cfg, out)
        for part in parts or list(whdeep.PARTS):
            whdeep.PARTS[part](run, F)
    elif stage == "stats-extra":
        from agrihungry_ml.research import statx

        statx.stage(make_run(cfg, out), F, parts)
    elif stage == "combine":
        from agrihungry_ml.research import combine, whdeep

        run = make_run(cfg, out)
        combine.stage_combine(run, F, cfg, boot)
        whdeep.report(run, F, boot)
    elif stage == "final-followup":
        from agrihungry_ml.research import combine

        combine.stage_final(make_run(cfg, out), make_run(cfg, out, sealed=True), F, cfg, boot)
    elif stage == "ops-followup":
        from agrihungry_ml.research import opsx

        opsx.drive(args.config, out / "search", parts or list(cfg["ops"]["candidates"]))
    elif stage == "ops-followup-one":
        import json

        from agrihungry_ml.research import opsx

        print("OPS_JSON " + json.dumps(opsx.ops_one(make_run(cfg, out), parts[0], cfg)))
    else:
        raise SystemExit(f"stage {stage} is not implemented")
    print(f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    return 0
