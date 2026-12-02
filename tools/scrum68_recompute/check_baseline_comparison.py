"""Independent offline recomputation of a `baseline-compare` result (SCRUM-67/68 evidence).

Standard library only. It never imports `agrihungry_ml`: the region median, the five
baseline models (including the fitted mean reversion), the split, cohort sizes and the
leakage boundaries are re-implemented from the written rules and compared value by value
with the JSON the project code produced.

Inputs are explicit paths; nothing is read from or written to the repository:

    python -I check_baseline_comparison.py --rows <market_rows.csv> \
        --json <baseline_comparison.json> [--expect-checks 1057] [--table]

    # deliberately mutated copy for the self-test (3 values changed)
    python -I check_baseline_comparison.py --json <baseline_comparison.json> \
        --write-mutated <mutated.json>

Exit codes: 0 every compared value matches (and --expect-checks, if given, is met);
1 at least one mismatch; 2 input/structure error or unexpected number of checks.
See README.md next to this file for the expected input hashes and outputs.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date, timedelta
from statistics import fmean, median

# Split written in the SCRUM-67 rules (baseline-compare defaults).
TRAIN_END = date(2025, 11, 29)
TEST_END = date(2026, 11, 29)
TEST_START = TRAIN_END + timedelta(days=1)
TRAIN_START = date(2022, 11, 30)  # 3 calendar years ending TRAIN_END
YEAR_WINDOWS = [
    (TRAIN_START, date(2023, 11, 29)),
    (date(2023, 11, 30), date(2024, 11, 29)),
    (date(2024, 11, 30), TRAIN_END),
]
HORIZONS = (1, 7, 14, 28)
MODELS = [
    "persistence",
    "rolling_mean_28d",
    "rolling_median_28d",
    "seasonal_naive_52w",
    "mean_reversion_fitted",
]
PERSISTENCE_MAX_AGE_DAYS = 7
ROLL_WINDOW_DAYS = 28
ROLL_MIN_OBS = 3
SEASONAL_LAG_DAYS = 364
SEASONAL_TOLERANCE_DAYS = 3
FIT_MIN_SAMPLES = 30


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cname(c: tuple) -> str:
    return f"{c[0]}/{c[1]}/{c[2]}/{c[3]}/{c[4]}"


def gname(c: tuple) -> str:
    return f"{c[0]}/{c[2]}/{c[3]}/{c[4]}"


def load_series(rows_path: str):
    valid: dict = defaultdict(lambda: defaultdict(list))  # combo -> date -> [prices]
    dash_days: dict = defaultdict(set)
    nrows = 0
    with open(rows_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            nrows += 1
            combo = (
                r["item_key"],
                r["request_country_code"],
                f"{r['request_category_code']}-{r['request_item_code']}-{r['request_kind_code']}",
                f"rank{r['request_rank_code']}",
                r["unit"],
            )
            d = date.fromisoformat(r["obs_date"])
            if r["price_status"] == "VALID":
                valid[combo][d].append(int(r["price_krw"]))
            else:
                dash_days[combo].add(d)
    series = {c: sorted((d, float(median(v))) for d, v in dd.items()) for c, dd in valid.items()}
    missing = {c: {d for d in dash_days[c] if d not in valid[c]} for c in valid}
    return nrows, series, missing


class History:
    def __init__(self, s):
        self.d = [x[0] for x in s]
        self.p = [x[1] for x in s]

    def view(self, cut: date) -> int:
        return bisect_right(self.d, cut)


def persistence(h: History, n: int, cut: date):
    if n == 0 or (cut - h.d[n - 1]).days > PERSISTENCE_MAX_AGE_DAYS:
        return None
    return h.p[n - 1]


def rolling(h: History, n: int, cut: date, stat: str):
    lo = bisect_left(h.d, cut - timedelta(days=ROLL_WINDOW_DAYS - 1))
    v = h.p[lo:n]
    if len(v) < ROLL_MIN_OBS:
        return None
    return fmean(v) if stat == "mean" else float(median(v))


def seasonal(h: History, n: int, target: date):
    day = target - timedelta(days=SEASONAL_LAG_DAYS)
    tol = timedelta(days=SEASONAL_TOLERANCE_DAYS)
    lo = bisect_left(h.d, day - tol)
    hi = min(bisect_right(h.d, day + tol), n)
    best = None
    for i in range(lo, hi):
        k = (abs((h.d[i] - day).days), h.d[i], h.p[i])
        if best is None or k[:2] < best[:2]:
            best = k
    return None if best is None else best[2]


def features(h: History, n: int, cut: date):
    last = persistence(h, n, cut)
    m = rolling(h, n, cut, "mean")
    if last is None or m is None:
        return None
    return last, math.log(last / m)


def maxgap(ds):
    return max((b - a).days for a, b in zip(ds, ds[1:], strict=False)) if len(ds) > 1 else None


class Checker:
    def __init__(self):
        self.n = 0
        self.mismatches: list = []

    def __call__(self, label, mine, theirs):
        self.n += 1
        if mine != theirs:
            self.mismatches.append((label, mine, theirs))


def check_coverage(chk: Checker, J: dict, series: dict, missing: dict) -> None:
    sc = J["series_coverage"]["combinations"]
    chk("n_combinations", len(series), len(sc))
    for c, s in series.items():
        ds = [d for d, _ in s]
        tr = [d for d in ds if TRAIN_START <= d <= TRAIN_END]
        te = [d for d in ds if TEST_START <= d <= TEST_END]
        j = sc[cname(c)]
        by_year = [sum(1 for d in tr if a <= d <= b) for a, b in YEAR_WINDOWS]
        chk(f"{cname(c)} by_year", by_year, j["train_traded_days_by_year"])
        chk(f"{cname(c)} train", len(tr), j["train_traded_days"])
        chk(f"{cname(c)} test", len(te), j["test_traded_days"])
        chk(f"{cname(c)} months", sorted({d.month for d in te}), j["test_months_observed"])
        chk(f"{cname(c)} gap_tr", maxgap(tr), j["train_max_gap_days"])
        chk(f"{cname(c)} gap_te", maxgap(te), j["test_max_gap_days"])
        chk(
            f"{cname(c)} before",
            sum(1 for d in ds if d < TRAIN_START),
            j["traded_days_before_train_window"],
        )
        chk(
            f"{cname(c)} miss",
            len([d for d in missing[c] if TRAIN_START <= d <= TEST_END]),
            j["train_missing_days"] + j["test_missing_days"],
        )


def fit(series: dict, lag: int):
    capped = {c: History([x for x in s if x[0] >= TRAIN_START]) for c, s in series.items()}
    label_cut = TEST_START - timedelta(days=lag)
    samples: dict = defaultdict(list)
    ntrain = 0
    tmin = tmax = None
    for c, s in series.items():
        h = capped[c]
        for d, y in s:
            if not TRAIN_START <= d <= label_cut:
                continue
            for hz in HORIZONS:
                ntrain += 1
                tmin = d if tmin is None or d < tmin else tmin
                tmax = d if tmax is None or d > tmax else tmax
                cut = d - timedelta(days=hz + lag)
                f = features(h, h.view(cut), cut)
                if f:
                    samples[(gname(c), hz)].append((f[1], math.log(y / f[0])))
    params = {}
    for g, pts in samples.items():
        if len(pts) < FIT_MIN_SAMPLES:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mx, my = fmean(xs), fmean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        b = 0.0 if sxx == 0 else sum((x - mx) * (y - my) for x, y in pts) / sxx
        params[g] = (my - b * mx, b, len(pts))
    return label_cut, ntrain, tmin, tmax, params


def check_run(chk: Checker, run: dict, series: dict, summary: dict) -> None:
    lag = run["lag_days"]
    tag = f"lag{lag}"
    label_cut, ntrain, tmin, tmax, params = fit(series, lag)
    chk(f"{tag} fit_label_cutoff", label_cut.isoformat(), run["fit_label_cutoff"])
    chk(f"{tag} train_targets", ntrain, run["train_targets"])
    lc = run["leakage_checks"]
    chk(
        f"{tag} min/max fit label",
        (tmin.isoformat(), tmax.isoformat()),
        (lc["min_fit_label_date"], lc["max_fit_label_date"]),
    )
    for (g, hz), (a, b, n) in params.items():
        jp = run["fitted_mean_reversion"][f"{g}|h{hz}"]
        chk(
            f"{tag} coef {g} h{hz}",
            (round(a, 4), round(b, 4), n),
            (jp["intercept"], jp["slope"], jp["n_train"]),
        )
    chk(f"{tag} n_coef", len(params), len(run["fitted_mean_reversion"]))

    full = {c: History(s) for c, s in series.items()}
    cells: dict = defaultdict(lambda: defaultdict(list))
    per_series: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    win: dict = defaultdict(list)
    mincut = minorig = None
    ntest = 0
    for c, s in series.items():
        h = full[c]
        for d, y in s:
            if not TEST_START <= d <= TEST_END:
                continue
            for hz in HORIZONS:
                base = d - timedelta(days=hz)
                if base < TEST_START:
                    continue
                cut = base - timedelta(days=lag)
                n = h.view(cut)
                ntest += 1
                mincut = cut if mincut is None or cut < mincut else mincut
                minorig = base if minorig is None or base < minorig else minorig
                win[hz].append(d)
                p = {
                    "persistence": persistence(h, n, cut),
                    "rolling_mean_28d": rolling(h, n, cut, "mean"),
                    "rolling_median_28d": rolling(h, n, cut, "median"),
                    "seasonal_naive_52w": seasonal(h, n, d),
                }
                f = features(h, n, cut)
                pr = params.get((gname(c), hz))
                p["mean_reversion_fitted"] = (
                    None if f is None or pr is None else f[0] * math.exp(pr[0] + pr[1] * f[1])
                )
                key = (gname(c), hz)
                cells[key]["_targets"].append(1)
                for m in MODELS:
                    if p[m] is not None:
                        cells[key][m].append((p[m], y))
                ps = per_series[cname(c)][str(hz)]
                ps[0] += 1
                if all(p[m] is not None for m in MODELS):
                    ps[1] += 1
                    cells[key]["_common"].append({**{m: p[m] for m in MODELS}, "_y": y})

    chk(f"{tag} test_tasks", ntest, run["test_tasks"])
    chk(
        f"{tag} min cutoff/origin",
        (mincut.isoformat(), minorig.isoformat()),
        (lc["min_test_information_cutoff"], lc["min_test_origin"]),
    )
    for hz in HORIZONS:
        tw = run["test_window_by_horizon"][str(hz)]
        chk(
            f"{tag} window h{hz}",
            (min(win[hz]).isoformat(), max(win[hz]).isoformat(), len(win[hz])),
            (tw["first_scored_target"], tw["last_scored_target"], tw["scored_targets"]),
        )
    for cn, byh in per_series.items():
        for hz, (t, common_n) in byh.items():
            js = run["scored_by_series"][cn][hz]
            chk(f"{tag} series {cn} h{hz}", (t, common_n), (js["targets"], js["common_n"]))
    for (g, hz), mm in cells.items():
        jc = run["results"][g][str(hz)]
        chk(f"{tag} {g} h{hz} targets", len(mm["_targets"]), jc["targets"])
        com = mm["_common"]
        chk(f"{tag} {g} h{hz} common_n", len(com), jc["common"]["n"])
        for m in MODELS:
            jm_own = jc["models"][m]
            chk(f"{tag} {g} h{hz} {m} predicted", len(mm[m]), jm_own["predicted"])
            own = [abs(p - a) for p, a in mm[m]]
            chk(
                f"{tag} {g} h{hz} {m} mae_own",
                round(fmean(own)) if own else None,
                jm_own["mae_own_krw"],
            )
            jm = jc["common"]["models"][m]
            if com:
                e = [abs(r[m] - r["_y"]) for r in com]
                den = math.fsum(r["_y"] for r in com)
                chk(f"{tag} {g} h{hz} {m} mae_common", round(fmean(e)), jm["mae_krw"])
                chk(
                    f"{tag} {g} h{hz} {m} wape_common",
                    round(math.fsum(e) / den, 4),
                    jm["wape_common"]["ratio"],
                )
                summary[(lag, g, hz, m)] = (len(com), fmean(e), math.fsum(e) / den)
            else:
                chk(
                    f"{tag} {g} h{hz} {m} wape_common empty",
                    "EMPTY_SAMPLE",
                    jm["wape_common"]["null_reason"],
                )
                summary[(lag, g, hz, m)] = (0, None, None)


def write_mutated(json_path: str, out_path: str) -> int:
    """Copy the JSON with three small, deliberate changes the checker must report."""
    with open(json_path, encoding="utf-8") as f:
        J = json.load(f)
    M = copy.deepcopy(J)
    run = M["runs"][0]
    changes = []
    # 1) a common-cohort MAE +1 KRW (first non-null cell in sorted order)
    done = False
    for g in sorted(run["results"]):
        for hz in sorted(run["results"][g], key=int):
            jm = run["results"][g][hz]["common"]["models"]["rolling_median_28d"]
            if jm["mae_krw"] is not None and not done:
                jm["mae_krw"] += 1
                changes.append(f"runs[0].results[{g}][{hz}].common.rolling_median_28d.mae_krw +1")
                done = True
    # 2) one combination's test observed days +1
    combo = sorted(M["series_coverage"]["combinations"])[0]
    M["series_coverage"]["combinations"][combo]["test_traded_days"] += 1
    changes.append(f"series_coverage[{combo}].test_traded_days +1")
    # 3) one fitted slope +0.0001
    key = sorted(run["fitted_mean_reversion"])[0]
    run["fitted_mean_reversion"][key]["slope"] = round(
        run["fitted_mean_reversion"][key]["slope"] + 0.0001, 4
    )
    changes.append(f"runs[0].fitted_mean_reversion[{key}].slope +0.0001")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, sort_keys=True, indent=2)
    for c in changes:
        print("MUTATED", c)
    print(f"wrote {len(changes)} mutations; the checker must report {len(changes)} mismatches")
    return 0


def print_table(summary: dict) -> None:
    def order(k):
        lag, g, hz, m = k
        return (lag, g, hz, MODELS.index(m))

    for k in sorted(summary, key=order):
        lag, g, hz, m = k
        n, mae, w = summary[k]
        base = summary[(lag, g, hz, "persistence")][1]
        rel = None if mae is None or not base else mae / base
        print(
            f"T lag{lag}|{g.split('/')[0]}|h{hz}|{m}|n={n}"
            f"|mae={None if mae is None else round(mae, 1)}"
            f"|wape={None if w is None else round(w * 100, 2)}"
            f"|rel={None if rel is None else round(rel, 4)}"
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", help="market_rows.csv of the fixed sample")
    ap.add_argument("--json", required=True, help="baseline_comparison.json to check")
    ap.add_argument("--expect-checks", type=int, help="fail (exit 2) unless exactly N checks ran")
    ap.add_argument("--table", action="store_true", help="print the common-cohort table")
    ap.add_argument("--write-mutated", metavar="OUT", help="write a mutated copy and exit")
    a = ap.parse_args(argv)

    if a.write_mutated:
        return write_mutated(a.json, a.write_mutated)
    if not a.rows:
        ap.error("--rows is required unless --write-mutated is given")

    rows_sha, json_sha = sha256(a.rows), sha256(a.json)
    print(f"input market_rows.csv sha256={rows_sha}")
    print(f"input json sha256={json_sha}")
    with open(a.json, encoding="utf-8") as f:
        J = json.load(f)
    claimed = J.get("input", {}).get("file_sha256", {}).get("market_rows.csv")
    if claimed != rows_sha:
        print(f"ERROR: JSON input.file_sha256[market_rows.csv]={claimed} != rows file")
        return 2

    nrows, series, missing = load_series(a.rows)
    chk = Checker()
    summary: dict = {}
    try:
        check_coverage(chk, J, series, missing)
        for run in J["runs"]:
            check_run(chk, run, series, summary)
    except (KeyError, TypeError, IndexError) as e:
        print(f"ERROR: JSON structure does not match the expected schema: {e!r}")
        return 2

    print(
        f"rows={nrows} series={len(series)} runs={len(J['runs'])} "
        f"checks={chk.n} mismatches={len(chk.mismatches)}"
    )
    for x in chk.mismatches[:40]:
        print("MISMATCH", x)
    if a.table:
        print_table(summary)
    if chk.mismatches:
        return 1
    if a.expect_checks is not None and chk.n != a.expect_checks:
        print(f"ERROR: expected {a.expect_checks} checks, ran {chk.n}")
        return 2
    print("OK: every compared value matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
