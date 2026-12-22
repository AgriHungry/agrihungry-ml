"""SCRUM-121 item survey: which candidate items are retail-surveyed all year, per region.

``collect`` (sends requests) uses the normal collector (serial, paced, checkpointed, stops on
source 200/900) but with ONE request per item x region for the whole survey period (at most 365
days, the official limit) instead of the collector's calendar-year fragments, so that a 1-year
survey of ~20 candidates in 14 regions stays within a few hundred requests. Rows carry ``yyyy``,
so a request that crosses a year boundary is still unambiguous.

``coverage`` (offline) reads the completed artifacts and writes aggregates only (observed day
counts, ratios, longest gaps, response names). No price value is written.

``select`` (offline) applies the selection rule to those artifacts and prints the service items,
their excluded regions and the items per region.

Run from the repository root, see ``docs/scrum121-item-expansion.md``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import fields
from datetime import date, timedelta
from pathlib import Path

from agrihungry_ml.collection import kamis_catalog as cat
from agrihungry_ml.collection import kamis_collector as kc
from agrihungry_ml.collection import kamis_probe as kp
from agrihungry_ml.config import load_config

CATALOG = Path("config/kamis_candidate_catalog.json")
ROOT = Path("data/raw/scrum121_survey")
START, END = date(2025, 12, 1), date(2026, 11, 30)
REQUEST_CAP = 400  # all survey invocations together, retries included
BASE_ITEM = "onion"  # its observed days per region are the denominator
MIN_RATIO = 0.8
MAX_GAP_DAYS = 21
MIN_REGIONS = 12
KEPT = ("onion", "apple")  # existing service items: every region, no exclusion rule
TOTAL_ITEMS = 12
MIN_ITEMS_PER_REGION = 10
FRUIT_CATEGORY = "400"
# Coordinator decision (2026-12-11): 강릉 had a survey gap that ended on 2026-07-19, so its
# combinations are judged with the same thresholds on the window after the survey resumed.
REGION_WINDOW_START = {"3214": date(2026, 7, 20)}
_KINDNAME = re.compile(r"^(?P<kind>.+)\((?P<unit>[^()]+)\)$")


class SurveySpec(kc.RunSpec):
    """A run spec whose plan does not split the period (period <= 365 days)."""

    def plan(self) -> list[cat.PlannedQuery]:
        plan = []
        for key in self.items or ():
            item = self.catalog.item(key)
            for code in self.regions or ():
                q = kp.RetailQuery(
                    country_code=code,
                    item_category_code=item.category_code,
                    item_code=item.item_code,
                    kind_code=item.kind_code,
                    product_rank_code=item.rank_code,
                    start_day=self.start,
                    end_day=self.end,
                )
                plan.append(cat.PlannedQuery(kp.request_digest(q), key, q))
        return plan


def requests_sent(root: Path) -> int:
    total = 0
    for path in root.glob("*/checkpoint.json"):
        queries = json.loads(path.read_text(encoding="utf-8"))["queries"]
        total += sum(1 for q in queries.values() for a in q["attempts"] if "requested_at" in a)
    return total


def collect(args: argparse.Namespace) -> int:
    base = kc.make_spec(CATALOG, START, END, None, None)
    keys = tuple(args.items.split(","))
    regions = tuple(args.regions.split(",")) if args.regions else None
    for key in keys:
        base.catalog.item(key)
    spec = SurveySpec(
        **{
            **{f.name: getattr(base, f.name) for f in fields(base)},
            "items": keys,
            "regions": regions or tuple(r.country_code for r in base.catalog.regions),
        }
    )
    left = REQUEST_CAP - requests_sent(args.root)
    budget = min(args.max_requests, left)
    if budget < 1:
        print("error: SURVEY_REQUEST_CAP_REACHED", file=sys.stderr)
        return 5
    status = load_config(args.env_file)
    if not status.ready:
        print("error: MISSING_CREDENTIALS", file=sys.stderr)
        return 1
    creds = status.credentials()
    clock = kc.SystemClock()
    run = kc.open_run(
        args.root / args.run,
        spec,
        create=True,
        clock=clock,
        secrets=(creds.cert_key, creds.cert_id),
    )
    settings = kc.CollectSettings(max_requests=budget, min_interval_s=2.0, max_attempts=2)
    result = kc.collect(run, creds, settings, clock=clock)
    print(
        json.dumps(
            {
                "status": result.status,
                "reason": result.reason,
                "sent": result.requests_sent,
                "states": result.state_counts,
                "survey_requests_total": requests_sent(args.root),
            }
        )
    )
    return 0 if result.status == kc.COMPLETE else 5


def longest_gap(days: set[date], start: date, end: date) -> int:
    """Longest run of consecutive calendar days without an observation, edges included."""
    marks = [start - timedelta(days=1), *sorted(days), end + timedelta(days=1)]
    return max((b - a).days - 1 for a, b in zip(marks, marks[1:], strict=False))


def observed(root: Path) -> dict[tuple[str, str], dict]:
    """(item key, region) -> observed days with a valid market price, and response names."""
    out: dict[tuple[str, str], dict] = {}
    for run_dir in sorted(p.parent for p in root.glob("*/run.json")):
        manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        state = json.loads((run_dir / "checkpoint.json").read_text(encoding="utf-8"))["queries"]
        for q in manifest["queries"]:
            done = state[q["query_id"]]
            if done["state"] not in kc.DONE_STATES:
                continue
            key = (q["item_key"], q["p_countrycode"])
            rec = out.setdefault(
                key, {"days": set(), "units": set(), "kinds": set(), "names": set(), "outside": 0}
            )
            if done["state"] == kc.DONE_001:
                continue
            path = run_dir / "raw" / done["completed"]["artifact"]
            for row in kp.success_rows(json.loads(path.read_text(encoding="utf-8"))) or []:
                if kp.row_kind(row) != "market":
                    continue
                day = kp.parse_row_date(row)
                if day is None or not START <= day <= END:
                    rec["outside"] += 1
                    continue
                m = _KINDNAME.fullmatch(str(row.get("kindname")))
                rec["kinds"].add(m.group("kind") if m else str(row.get("kindname")))
                rec["units"].add(m.group("unit") if m else "?")
                rec["names"].add(str(row.get("itemname")))
                price = str(row.get("price") or "").replace(",", "")
                if re.fullmatch(r"\d+(\.\d+)?", price) and float(price) > 0:
                    rec["days"].add(day)
    return out


def coverage_table(data: dict[tuple[str, str], dict], regions: list[str]) -> dict:
    table: dict[str, dict] = {}
    for (item, region), rec in sorted(data.items()):
        base = len(data.get((BASE_ITEM, region), {}).get("days", ()))
        n = len(rec["days"])
        ratio = n / base if base else 0.0
        gap = longest_gap(rec["days"], START, END)
        entry = table.setdefault(item, {"regions": {}, "units": set(), "kinds": set()})
        entry["regions"][region] = {
            "days": n,
            "ratio": round(ratio, 4),
            "longest_gap": gap,
            "year_round": ratio >= MIN_RATIO and gap <= MAX_GAP_DAYS,
        }
        entry["units"] |= rec["units"]
        entry["kinds"] |= {f"{n_}/{k}" for n_ in rec["names"] for k in rec["kinds"]}
    for entry in table.values():
        cells = entry["regions"]
        yr = [r for r, c in cells.items() if c["year_round"]]
        entry["surveyed_regions"] = len(cells)
        entry["year_round_regions"] = len(yr)
        entry["mean_ratio"] = round(
            sum(min(c["ratio"], 1.0) for c in cells.values()) / len(regions), 4
        )
        entry["selectable"] = len(cells) == len(regions) and len(yr) >= MIN_REGIONS
        entry["units"] = sorted(entry["units"])
        entry["kinds"] = sorted(entry["kinds"])
    return table


def coverage(args: argparse.Namespace) -> int:
    catalog = cat.load_catalog(CATALOG)
    regions = [r.country_code for r in catalog.regions]
    table = coverage_table(observed(args.root), regions)
    doc = {
        "period": [START.isoformat(), END.isoformat()],
        "rule": {"min_ratio": MIN_RATIO, "max_gap_days": MAX_GAP_DAYS, "min_regions": MIN_REGIONS},
        "requests_sent": requests_sent(args.root),
        "items": table,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    ranked = sorted(
        table.items(), key=lambda kv: (-kv[1]["year_round_regions"], -kv[1]["mean_ratio"])
    )
    for item, e in ranked:
        print(
            f"{item:16} surveyed={e['surveyed_regions']:2} year_round={e['year_round_regions']:2} "
            f"mean_ratio={e['mean_ratio']:.3f} units={e['units']} names={e['kinds']}"
        )
    print(f"requests sent: {doc['requests_sent']}")
    return 0


def year_round(data: dict, item: str, region: str, start: date) -> bool:
    days = {d for d in data.get((item, region), {}).get("days", ()) if d >= start}
    base = sum(1 for d in data[(BASE_ITEM, region)]["days"] if d >= start)
    return len(days) / base >= MIN_RATIO and longest_gap(days, start, END) <= MAX_GAP_DAYS


def selection(data: dict, catalog: cat.Catalog) -> dict:
    """Service items and combinations by the rule of docs/scrum121-item-expansion.md.

    Selectable: year-round (whole period) in >= 12 regions and every response unit equals the
    code-table unit (coordinator decision: otherwise the item is left out). Order: year-round
    regions, then mean observation ratio (capped at 1), then catalog order; one kind per item
    code; a fruit first when the kept items hold the only fruit; up to 12 items in total.
    """
    regions = [r.country_code for r in catalog.regions]
    table = coverage_table(data, regions)
    ranked, unit_mismatch = [], []
    for order, item in enumerate(catalog.items):
        entry = table.get(item.key)
        if item.key in KEPT or entry is None or not entry["selectable"]:
            continue
        if entry["units"] != [item.unit]:
            unit_mismatch.append(item.key)
            continue
        rank = (-entry["year_round_regions"], -entry["mean_ratio"], order)
        ranked.append((rank, item))
    ranked = [item for _, item in sorted(ranked, key=lambda x: x[0])]
    fruit = [i for i in ranked if i.category_code == FRUIT_CATEGORY][:1]
    chosen = [catalog.item(k) for k in KEPT]
    for item in [*fruit, *ranked]:
        if len(chosen) < TOTAL_ITEMS and item.item_code not in {i.item_code for i in chosen}:
            chosen.append(item)
    excluded = {
        i.key: []
        if i.key in KEPT
        else [
            r for r in regions
            if not year_round(data, i.key, r, REGION_WINDOW_START.get(r, START))
        ]
        for i in chosen
    }  # fmt: skip
    counted = {
        r: sum(
            1
            for i in chosen
            if r not in excluded[i.key]
            and year_round(data, i.key, r, REGION_WINDOW_START.get(r, START))
        )
        for r in regions
    }
    return {
        "items": [i.key for i in chosen],
        "excluded_regions": excluded,
        "unit_mismatch_left_out": unit_mismatch,
        "served_per_region": {r: sum(r not in e for e in excluded.values()) for r in regions},
        "year_round_per_region": counted,
        "all_regions_reach_minimum": all(n >= MIN_ITEMS_PER_REGION for n in counted.values()),
        "combinations": sum(len(regions) - len(e) for e in excluded.values()),
    }


def select(args: argparse.Namespace) -> int:
    result = selection(observed(args.root), cat.load_catalog(CATALOG))
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["all_regions_reach_minimum"] else 5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--run", required=True)
    c.add_argument("--items", required=True)
    c.add_argument("--regions")
    c.add_argument("--max-requests", type=int, required=True)
    c.add_argument("--env-file", type=Path)
    v = sub.add_parser("coverage")
    v.add_argument("--out", type=Path, default=Path("reports/scrum121/coverage.json"))
    sub.add_parser("select")
    args = ap.parse_args()
    return {"collect": collect, "coverage": coverage, "select": select}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
