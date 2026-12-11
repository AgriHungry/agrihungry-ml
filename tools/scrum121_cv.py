"""SCRUM-121: combine the history snapshots and cross-validate the 12 service items.

    uv run python tools/scrum121_cv.py combine --out data/processed/frozen/scrum121_cv_v1 \
        --kept <snapshot with onion/apple> --new <history snapshot> [--new <...>]
    uv run python tools/scrum121_cv.py cv --snapshot data/processed/frozen/scrum121_cv_v1

``combine`` concatenates MARKET rows from 2022-11-30, drops excluded service combinations and
treats a price of 0 as missing. It also writes the region-daily CSV ``service-forecast`` reads.
``cv`` runs the SCRUM-115 harness: price-only LightGBM L1 (the lgbm-price-v1 settings) against
persistence over the 9 search folds. The sealed final window is never loaded (SEARCH_END).
Outputs are git-ignored; only aggregate scores are printed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from agrihungry_ml.collection import kamis_catalog as kcat
from agrihungry_ml.preprocessing.region_daily import STATUS_TRADED, aggregate

CATALOG = Path("config/kamis_service_catalog.json")
START = "2022-11-30"
KEPT = ("onion", "apple")
GANGNEUNG = "3214"


def combine(args: argparse.Namespace) -> None:
    catalog = kcat.load_catalog(CATALOG)
    served = {(i.key, r.country_code) for i, r in catalog.service_combinations()}
    rows: list[dict[str, str]] = []
    header: list[str] = []
    sources = [(args.kept, set(KEPT))] + [(p, None) for p in args.new]
    for snapshot, only in sources:
        with (snapshot / "market_rows.csv").open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            header = header or list(reader.fieldnames or [])
            if list(reader.fieldnames or []) != header:
                raise SystemExit("HEADER_MISMATCH")
            for row in reader:
                if only is not None and row["item_key"] not in only:
                    continue
                if row["obs_date"] < START:
                    continue
                if (row["item_key"], row["request_country_code"]) not in served:
                    continue
                if row["price_status"] == "VALID" and float(row["price_krw"]) <= 0:
                    print("price 0 treated as missing:", row["item_key"], row["obs_date"])
                    row.update(price_status="DASH", price_krw="", disposition="NULL_PRICE")
                rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "market_rows.csv"
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "snapshot_id": args.out.name,
        "derived_from": [p.name for p, _ in sources],
        "counts": {"market_rows": len(rows)},
        "outputs_sha256": {"market_rows.csv": hashlib.sha256(target.read_bytes()).hexdigest()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    series = aggregate(rows)
    daily = 0
    with (args.out / "price_history.csv").open("w", encoding="utf-8", newline="") as fh:
        writer2 = csv.writer(fh, lineterminator="\n")
        writer2.writerow(["source_region_code", "product_code", "price_date", "price"])
        for key in sorted(series):
            for a in series[key]:
                if a.status == STATUS_TRADED and a.price is not None:
                    price = f"{float(a.price):.4f}".rstrip("0").rstrip(".")
                    writer2.writerow([key.country_code, key.item_code, a.obs_date, price])
                    daily += 1
    print(f"market_rows={len(rows)} series={len(series)} region_daily_rows={daily}")


def cv(args: argparse.Namespace) -> None:
    import numpy as np

    from agrihungry_ml.research import folds as fo
    from agrihungry_ml.research import panel as pn
    from agrihungry_ml.research import search as se
    from agrihungry_ml.research.core import PreparedPanel, Spec
    from agrihungry_ml.research.runner import Run, write_json

    panel = pn.load_panel(args.snapshot, max_date=fo.SEARCH_END)
    run = Run(PreparedPanel(panel), args.out)
    folds = fo.search_folds()
    for fold in folds:  # one fold per call keeps the progress visible and resumable
        run.tabular("s121", "lgbm_l1", Spec(), se.BASE_LGBM, [fold])
        print("fold", fold.name, "done", flush=True)
    preds = run.tabular("s121", "lgbm_l1", Spec(), se.BASE_LGBM, folds)
    result = se.summarize(run, "lgbm_l1", preds, folds)
    tables = [run.table(f)[0] for f in folds]
    regions = sorted(set(panel.region))
    gangneung = regions.index(next(r for r in regions if GANGNEUNG in str(r)))
    items = {}
    for index, name in enumerate(panel.item_names):
        by_h = {
            h: result["cells"][f"{name}|h{h}"]["ratio_mean"]
            for h in fo.HORIZONS
            if f"{name}|h{h}" in result["cells"]
        }
        err = last_err = 0.0
        tasks = 0
        for t, p in zip(tables, preds, strict=True):
            m = (t.item == index) & (t.region == gangneung)
            err += float(np.abs(p[m] - t.actual[m]).sum())
            last_err += float(np.abs(t.last[m] - t.actual[m]).sum())
            tasks += int(m.sum())
        observed = {
            str(r): int((~np.isnan(panel.price[s])).sum())
            for s, r in enumerate(panel.region)
            if panel.item[s] == index
        }
        counts = sorted(observed.values())
        items[name] = {
            "h": by_h,
            "score": float(np.mean(list(by_h.values()))),
            "gangneung_pooled_mae_ratio": err / last_err if last_err else None,
            "gangneung_tasks": tasks,
            "gangneung_observed_days": next(v for k, v in observed.items() if GANGNEUNG in k),
            "median_region_observed_days": counts[len(counts) // 2],
        }
    summary = {
        "overall_score": result["score"],
        "vs_persistence": result["vs_persistence"],
        "items": items,
        "panel_series": len(panel.region),
        "max_date": fo.SEARCH_END.isoformat(),
    }
    write_json(args.out / "scrum121_cv.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("combine")
    c.add_argument("--kept", type=Path, required=True)
    c.add_argument("--new", type=Path, action="append", required=True)
    c.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("cv")
    v.add_argument("--snapshot", type=Path, required=True)
    v.add_argument("--out", type=Path, default=Path("reports/scrum121/cv"))
    args = parser.parse_args()
    (combine if args.command == "combine" else cv)(args)


if __name__ == "__main__":
    main()
