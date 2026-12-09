"""``agrihungry-ml model-search``: run the stages of the SCRUM-115 model search."""

from __future__ import annotations

import argparse
import sys
import time
import tomllib
from pathlib import Path

STAGES = (
    "baselines",
    "preproc",
    "family",
    "ensembles",
    "intervals",
    "external",
    "final",
    "repro",
    "all",
)


def add_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "model-search",
        help="Rolling-origin comparison of techniques and preprocessing (SCRUM-115, research).",
        description=(
            "Run stages of the model search from a TOML config. Stages cache per-fold results "
            "under run.out_dir, so an interrupted run resumes. `all` runs every search stage "
            "(never the sealed final window); `final` reads the sealed window once for the "
            "named candidates; `repro` reproduces the single-test-year baseline cells. "
            "Requires `uv sync --group research`. Exit status: 0 done, 2 usage, 6 missing dependency."
        ),
    )
    p.add_argument("--config", type=Path, default=Path("config/model_search.toml"))
    p.add_argument("--stage", choices=STAGES, default="all")
    p.add_argument(
        "--parts", default=None, help="family stage only: comma list of tab,stats,nn,optuna,summary"
    )
    p.add_argument("--out-dir", type=Path, default=None, help="override run.out_dir")
    p.add_argument(
        "--env-file", type=Path, default=None, help="collect-* stages: key file (never printed)"
    )


def run(args: argparse.Namespace) -> int:
    try:
        from agrihungry_ml.research import core, folds, panel, runner, search
    except ImportError as exc:  # pragma: no cover
        print(f"error: OPTIONAL_DEPENDENCY_MISSING: {exc}", file=sys.stderr)
        return 6
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    out = args.out_dir or Path(cfg["run"]["out_dir"])
    snap = Path(cfg["data"]["snapshot_dir"])
    boot = int(cfg["run"].get("bootstrap", 500))
    fam = dict(cfg.get("family", {}))
    if args.parts:
        fam["parts"] = args.parts.split(",")
    t0 = time.perf_counter()
    stage = args.stage
    if stage.startswith("collect-"):
        return _collect(stage, cfg, args.env_file)
    if stage == "repro":
        from agrihungry_ml.research import report

        return report.reproduce(snap, out)
    # Search stages: the panel physically ends at SEARCH_END (sealed window never loaded).
    sealed = stage == "final"
    pnl = panel.load_panel(snap, None if sealed else folds.SEARCH_END)
    pp = core.PreparedPanel(pnl)
    from agrihungry_ml.research import external

    provider = external.provider(cfg)
    run_ = runner.Run(pp, out / ("final" if sealed else "search"), provider)
    F = folds.search_folds()
    todo = (
        ["baselines", "preproc", "family", "ensembles", "intervals", "external"]
        if stage == "all"
        else [stage]
    )
    fam_res = None
    for st in todo:
        print(f"== stage {st}", flush=True)
        if st == "baselines":
            search.stage_baselines(run_, F)
        elif st == "preproc":
            search.stage_preproc(run_, F, boot)
        elif st == "family":
            fam_res = search.stage_family(run_, F, fam, boot)
        elif st in ("ensembles", "intervals", "external"):
            import json

            fpath = run_.out / "family.json"
            fam_json = json.loads(fpath.read_text(encoding="utf-8")) if fpath.is_file() else {}
            if st == "ensembles":
                search.stage_ensembles(run_, F, fam_res or fam_json, int(fam.get("top_k", 3)), boot)
            elif st == "intervals":
                search.stage_intervals(run_, F, fam_res or fam_json, boot)
            else:
                search.stage_external(run_, F, cfg, boot)
        elif st == "final":
            search.stage_final(run_, cfg, boot)
    print(f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


def _collect(stage: str, cfg: dict, env_file: Path | None) -> int:
    """Network stages (public-data portal / NAVER API HUB). Caps are enforced in the modules."""
    from datetime import date

    from agrihungry_ml.collection import kat_sale, kma_asos, naver_trend

    start, end = date(2019, 9, 1), date(2026, 11, 29)
    try:
        if stage == "collect-wholesale":
            key = kma_asos.load_key(env_file)
            run_dir = Path(cfg["data"]["wholesale_dir"])
            days = [
                d for d in kat_sale.daterange(start, end) if d.weekday() != 6
            ]  # Sundays: 0 rows in samples
            for tag, flt in (
                ("onion", {"gds_lclsf_cd": "12", "gds_mclsf_cd": "01"}),
                ("apple", {"gds_lclsf_cd": "06", "gds_mclsf_cd": "01"}),
            ):
                rep = kat_sale.collect_days(
                    run_dir, key, days, kat_sale.MARKET_SEOUL_GARAK, tag, flt, rows=1000, workers=4
                )
                print(f"{tag}: requests={rep.requests} skipped={rep.skipped} stopped={rep.stopped}")
                if rep.stopped:
                    return 5
        else:
            kid, secret = naver_trend.load_keys(env_file)
            n = naver_trend.collect(Path(cfg["data"]["naver_dir"]), kid, secret, start, end)
            print(f"requests sent: {n}")
    except (kma_asos.KmaError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    return 0
