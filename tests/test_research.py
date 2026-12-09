"""Leakage, sealing and parity tests for the SCRUM-115 model-search framework (synthetic data).

Everything here runs without the optional ``research`` group except where noted.
"""

from __future__ import annotations

import importlib.util
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from test_boosting import _rows
from test_baseline_compare import row

from agrihungry_ml.collection import kat_sale as ks
from agrihungry_ml.collection.kma_asos import KmaError
from agrihungry_ml.models import boosting as bo
from agrihungry_ml.preprocessing.region_daily import aggregate
from agrihungry_ml.research import core, evalr, features as ft, folds as fo, panel as pn

FOLD = fo.Fold("T1", date(2025, 6, 1), date(2025, 8, 31))
SPECS = [
    core.Spec(),
    core.Spec(target="boxcox"),
    core.Spec(target="log"),
    core.Spec(target="diff"),
    core.Spec(outlier="hampel"),
    core.Spec(outlier="hampel_flag"),
    core.Spec(outlier="winsor"),
    core.Spec(fill="ffill"),
    core.Spec(fill="bday"),
    core.Spec(smooth="median"),
    core.Spec(smooth="ewma"),
    core.Spec(scale="standardize"),
    core.Spec(cal="ext", crop=True, cross="ext", norm=True),
    core.Spec(window_years=2.0, half_life_days=300.0),
    core.Spec(extras=("leadlag",)),
]


def _panel(rows):
    return pn.panel_from_rows(rows, None, {})


def _provider():
    from agrihungry_ml.research import external

    return external.provider({"data": {}})


def _perturbed(after: date, factor: float = 3.0):
    base = _rows()
    changed = _rows(scale_after=after, factor=factor)
    return _panel(base), _panel(changed)


# --- folds and sealing -------------------------------------------------------------------------
def test_search_folds_are_disjoint_quarters_before_the_sealed_window() -> None:
    f = fo.search_folds()
    assert len(f) == 9 and f[0].test_start == date(2024, 3, 1)
    for a, b in zip(f, f[1:], strict=False):
        assert a.test_end + timedelta(days=1) == b.test_start
    assert f[-1].test_end == fo.SEARCH_END < fo.FINAL_START
    assert fo.FINAL_END == fo.LEGACY_TEST[1] and fo.FINAL_START > fo.LEGACY_TEST[0]


def test_sealed_window_rows_never_reach_the_search_panel() -> None:
    rows = _rows()
    cut = date(2026, 5, 31)
    clean = pn.panel_from_rows(rows, cut, {})
    garbage = [
        {**r, "price_krw": "999999"} if date.fromisoformat(r["obs_date"]) > cut else r for r in rows
    ]
    other = pn.panel_from_rows(garbage, cut, {})
    assert clean.end <= cut
    assert np.array_equal(clean.price, other.price, equal_nan=True)


def test_search_fold_in_the_sealed_window_is_refused() -> None:
    p = core.PreparedPanel(_panel(_rows()))
    bad = fo.Fold("X", date(2026, 3, 1), date(2026, 8, 31))
    with pytest.raises(ValueError, match="SEALED"):
        core.build_fold(p, core.Spec(), bad, core.test_tasks(p, bad))


# --- parity with the legacy builder --------------------------------------------------------------
def test_vectorised_state_matches_the_legacy_feature_builder() -> None:
    rows = _rows()
    p = _panel(rows)
    st = ft.state_features(p.price, p.price, p.groups(), exact=True)
    ctx = bo.FeatureContext.build(aggregate(rows))
    keys = sorted(ctx.histories)
    assert [k.label() for k in p.keys] == [k.label() for k in keys]
    elig = ft.eligible_state(p.price)
    names = bo.FEATURE_NAMES
    checked = 0
    for s in (0, 1, 2):
        for c in range(40, p.n_days - 40, 37):
            r = bo.build_features(ctx, keys[s], p.day(c), p.day(c + 8))
            assert (r is None) == (not elig[s, c])
            if r is None:
                continue
            checked += 1
            for nm in [*ft.LEGACY_STATE, *ft.CROSS]:
                a, b = r[1][names.index(nm)], st[nm][s, c]
                assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, abs=1e-12), nm
    assert checked > 20


# --- leakage ----------------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["none", "hampel", "ffill", "bday", "median", "ewma", "ext"])
def test_state_features_ignore_everything_after_the_cutoff(variant: str) -> None:
    cutoff = date(2025, 3, 14)
    a, b = _perturbed(cutoff)
    assert a.n_days == b.n_days
    c = a.idx(cutoff)
    out = []
    for p in (a, b):
        pp = core.PreparedPanel(p)
        spec = {
            "none": core.Spec(),
            "hampel": core.Spec(outlier="hampel"),
            "ffill": core.Spec(fill="ffill"),
            "bday": core.Spec(fill="bday"),
            "median": core.Spec(smooth="median"),
            "ewma": core.Spec(smooth="ewma"),
            "ext": core.Spec(cross="ext"),
        }[variant]
        _, st, ext = pp.state(spec, FOLD)
        out.append({k: v[:, c] for k, v in {**st, **ext}.items() if not k.startswith("_")})
    for k in out[0]:
        assert np.array_equal(out[0][k], out[1][k], equal_nan=True), k


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.key())
def test_fold_fit_is_invariant_to_data_from_the_test_period(spec: core.Spec) -> None:
    perturb = FOLD.test_start + timedelta(days=20)
    a, b = _perturbed(perturb)
    fds = []
    for p in (a, b):
        pp = core.PreparedPanel(p)
        tasks = core.test_tasks(pp, FOLD)
        fds.append((core.build_fold(pp, spec, FOLD, tasks, _provider()), tasks))
    (fa, ta), (fb, tb) = fds
    # everything the fold fits (labels, matrices, Box-Cox lambda, scaler, weights) is unchanged
    assert np.array_equal(fa.x_tr, fb.x_tr, equal_nan=True)
    assert np.array_equal(fa.y_tr, fb.y_tr, equal_nan=True)
    assert fa.params == fb.params
    assert (fa.w_tr is None) == (fb.w_tr is None) or np.array_equal(fa.w_tr, fb.w_tr)
    # test features of tasks whose information cutoff precedes the change are unchanged
    pa = core.PreparedPanel(a)
    early = ta.cut < pa.panel.idx(perturb)
    assert early.sum() > 50
    assert np.array_equal(fa.x_te[early], fb.x_te[early], equal_nan=True)
    # ... and the sanity check that the harness can see a change when it should
    assert not np.array_equal(fa.x_te[~early], fb.x_te[~early], equal_nan=True) or spec.scale


def test_training_labels_stop_at_the_first_origin() -> None:
    p = core.PreparedPanel(_panel(_rows()))
    tasks = core.test_tasks(p, FOLD)
    fd = core.build_fold(p, core.Spec(), FOLD, tasks)
    assert fd.params["n_train"] == len(fd.y_tr) > 500
    tr = fo.make_tasks(p.panel, fo.HORIZONS, fo.LAG, p.panel.start, FOLD.info_date, None)
    assert tr.target.max() <= p.panel.idx(FOLD.test_start) - fo.LAG


def test_hampel_flags_a_spike_and_is_causal() -> None:
    q = np.full((1, 60), 100.0)
    q[0, 40] = 400.0
    cleaned, flag = ft.hampel(q)
    assert flag[0, 40] and cleaned[0, 40] == pytest.approx(100.0)
    q2 = q.copy()
    q2[0, 50:] = 1.0
    cleaned2, _ = ft.hampel(q2)
    assert np.array_equal(cleaned[0, :50], cleaned2[0, :50])


# --- metrics ----------------------------------------------------------------------------------
def _table(n: int = 200, seed: int = 0) -> evalr.FoldTable:
    rng = np.random.default_rng(seed)
    h = np.tile(np.array(fo.HORIZONS), n // 4)
    last = rng.uniform(900, 1100, len(h))
    actual = last * np.exp(rng.normal(0, 0.05, len(h)))
    z = np.zeros(len(h), dtype=int)
    return evalr.FoldTable(
        "T", z, h, np.arange(len(h)), z, actual, last, z, z % 3, np.ones(len(h), bool)
    )


def test_cell_table_ratio_and_bootstrap_detect_a_better_model() -> None:
    t = _table()
    better = t.actual + (t.last - t.actual) * 0.3  # moves 70 % of the way to the truth
    cells = evalr.cell_table([t], [better], 1)
    assert all(c["ratio_mean"] == pytest.approx(0.3, abs=1e-9) for c in cells.values())
    boot = (
        evalr.paired_bootstrap([t], [better], None, 1, boot=100)
        if False
        else evalr.paired_bootstrap([t], [better], None, 1, n_boot=100)
    )
    assert boot["distinct"] and boot["ci95"][1] < 1
    same = evalr.paired_bootstrap([t], [t.last.copy()], None, 1, n_boot=100)
    assert same["score_ratio"] == pytest.approx(1.0) and not same["distinct"]


def test_interval_metrics_coverage_width_and_pinball() -> None:
    t = _table()
    lo, hi = t.actual * 0.9, t.actual * 1.1
    m = evalr.interval_metrics([t], [lo], [hi], 1)
    assert all(v["coverage"] == 1.0 and v["rel_width"] == pytest.approx(0.2) for v in m.values())
    m2 = evalr.interval_metrics([t], [t.actual * 1.01], [t.actual * 1.02], 1)
    assert all(v["coverage"] == 0.0 for v in m2.values())


def test_direction_metrics_perfect_forecast() -> None:
    t = _table()
    d = evalr.direction_metrics([t], [t.actual])
    assert all(v["direction_acc"] == 1.0 for v in d.values())


# --- calendar / holidays -------------------------------------------------------------------------
def test_holiday_tables_agree_with_the_lunar_calendar_when_available() -> None:
    if importlib.util.find_spec("korean_lunar_calendar") is None:
        pytest.skip("korean_lunar_calendar not installed (cross-check only)")
    from korean_lunar_calendar import KoreanLunarCalendar

    for year, solar in [(d.year, d) for d in ft.SEOLLAL if 2019 <= d.year <= 2027]:
        c = KoreanLunarCalendar()
        c.setSolarDate(solar.year, solar.month, solar.day)
        assert (c.lunarMonth, c.lunarDay) == (1, 1), year
    for d in ft.CHUSEOK:
        if 2019 <= d.year <= 2027:
            c = KoreanLunarCalendar()
            c.setSolarDate(d.year, d.month, d.day)
            assert (c.lunarMonth, c.lunarDay) == (8, 15), d


def test_calendar_values_are_known_in_advance_and_item_specific() -> None:
    v = ft.calendar_values(date(2025, 9, 20), "apple")
    assert v["d_chuseok"] == 16 and v["crop_stage"] == 0
    assert ft.calendar_values(date(2025, 12, 20), "apple")["crop_stage"] == 1


# --- wholesale collector safety ---------------------------------------------------------------------
def _item(day: str) -> dict:
    return {
        "trd_clcln_ymd": day, "gds_sclsf_cd": "03", "grd_nm": "특", "plor_nm": "경기도 김포시",
        "unit_tot_qty": "100", "totprc": "1000000", "avgprc": "10000", "unit_qty": "10",
    }  # fmt: skip


def _fake(secret: str, calls: list[str]):
    def fetch(url: str) -> str:
        calls.append(url)
        day = url.split("cond%5Btrd_clcln_ymd%3A%3AEQ%5D=")[1][:10]
        body = {
            "response": {
                "header": {"resultCode": "00"},
                "body": {"totalCount": 1, "items": [_item(day)]},
            }
        }
        return json.dumps(body)

    return fetch


def test_wholesale_collector_caps_spacing_and_never_logs_the_key(tmp_path: Path) -> None:
    secret = "SECRET-KEY-VALUE"
    calls: list[str] = []
    clock = {"t": 0.0}
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        clock["t"] += s

    days = ks.daterange(date(2025, 1, 1), date(2025, 1, 10))
    rep = ks.collect_days(
        tmp_path, secret, days, "110001", "onion", {}, max_total=6,
        fetch=_fake(secret, calls), sleep=sleep, monotonic=lambda: clock["t"],
    )  # fmt: skip
    assert rep.requests == 6 and rep.stopped == "MAX_TOTAL_REACHED" and len(calls) == 6
    assert all(s >= 0.5 - 1e-9 for s in sleeps)
    log = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert secret not in log and all(
        secret not in str(p) for p in tmp_path.rglob("*.json") if False
    )
    # a finished page is never requested again and the cap also holds across restarts
    again = ks.collect_days(
        tmp_path,
        secret,
        days,
        "110001",
        "onion",
        {},
        max_total=6,
        fetch=_fake(secret, calls),
        sleep=sleep,
    )
    assert again.requests == 0 and again.skipped == 6 and len(calls) == 6


def test_wholesale_collector_per_day_cap(tmp_path: Path) -> None:
    calls: list[str] = []
    days = ks.daterange(date(2025, 1, 1), date(2025, 1, 10))
    rep = ks.collect_days(
        tmp_path, "k", days, "110001", "apple", {}, max_per_day=3, fetch=_fake("k", calls), sleep=lambda s: None
    )  # fmt: skip
    assert rep.requests == 3 and rep.stopped == "MAX_PER_DAY_REACHED"


def test_wholesale_error_message_hides_the_key(tmp_path: Path) -> None:
    def boom(url: str) -> str:
        raise OSError(f"cannot reach {url}")

    with pytest.raises(KmaError) as exc:
        ks.collect_days(
            tmp_path,
            "TOPSECRET",
            [date(2025, 1, 1)],
            "110001",
            "onion",
            {},
            fetch=boom,
            sleep=lambda s: None,
        )
    assert "TOPSECRET" not in str(exc.value)


def test_row_helper_is_importable() -> None:  # keeps the shared fixture import honest
    assert row("2025-01-01", 1000)["obs_date"] == "2025-01-01"


# --- search trend ------------------------------------------------------------------------------
def _trend_body(
    scale: float = 1.0, groups=("onion_price", "onion"), start=date(2025, 1, 1), n=400
) -> str:
    res = []
    for g in groups:
        data = [
            {
                "period": (start + timedelta(days=i)).isoformat(),
                "ratio": (1 + (i % 7)) * scale * (1 if g == "onion" else 0.01),
            }
            for i in range(n)
        ]
        res.append({"title": g, "keywords": [g], "data": data})
    return json.dumps(
        {"startDate": start.isoformat(), "endDate": "x", "timeUnit": "date", "results": res}
    )


def test_trend_collector_caps_hides_keys_and_resumes(tmp_path: Path) -> None:
    from agrihungry_ml.collection import naver_trend as nt

    seen: list[dict] = []

    def post(url, headers, body):
        seen.append(headers)
        return _trend_body()

    n = nt.collect(
        tmp_path,
        "ID-SECRET",
        "PW-SECRET",
        date(2025, 1, 1),
        date(2025, 12, 31),
        post=post,
        sleep=lambda s: None,
    )
    assert n == 2 and len(seen) == 2 and seen[0]["X-NCP-APIGW-API-KEY-ID"] == "ID-SECRET"
    log = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "ID-SECRET" not in log and "PW-SECRET" not in log
    assert (
        nt.collect(
            tmp_path,
            "i",
            "p",
            date(2025, 1, 1),
            date(2025, 12, 31),
            post=post,
            sleep=lambda s: None,
        )
        == 0
    )

    def boom(url, headers, body):
        raise OSError("bad PW-SECRET")

    with pytest.raises(KmaError) as exc:
        nt.collect(
            tmp_path / "x",
            "ID-SECRET",
            "PW-SECRET",
            date(2025, 1, 1),
            date(2025, 2, 1),
            post=boom,
            sleep=lambda s: None,
        )
    assert "PW-SECRET" not in str(exc.value)
    capped = nt.collect(
        tmp_path / "y",
        "i",
        "p",
        date(2025, 1, 1),
        date(2025, 2, 1),
        max_requests=1,
        post=post,
        sleep=lambda s: None,
    )
    assert capped == 1


def test_trend_renormalisation_ignores_the_future_maximum() -> None:
    from agrihungry_ml.collection import naver_trend as nt

    base = np.abs(np.sin(np.arange(300) / 9.0)) + 0.1
    future = base.copy()
    future[250:] *= 50.0  # a later, much larger peak
    a, b = nt.renormalise(base, 200), nt.renormalise(future, 200)
    assert np.array_equal(a[:201], b[:201]) and np.nanmax(a[:201]) == pytest.approx(100.0)
    assert np.isnan(nt.renormalise(np.zeros(10), 5)).all()  # zero search volume: undefined, not 0/0


def test_trend_features_invariant_to_the_request_period(tmp_path: Path) -> None:
    from agrihungry_ml.collection import naver_trend as nt
    from agrihungry_ml.research import external

    p = _panel(_rows())
    f = fo.Fold("T", date(2025, 6, 1), date(2025, 8, 31))
    outs = []
    for k, scale_future in enumerate((1.0, 40.0)):
        d = tmp_path / str(k)
        (d / "raw").mkdir(parents=True)
        body = json.loads(_trend_body(1.0, ("onion_price", "onion"), p.start, p.n_days))
        for res in body["results"]:
            for rec in res["data"]:
                if date.fromisoformat(rec["period"]) > f.info_date:
                    rec["ratio"] *= scale_future
        (d / "raw" / "onion_a_b.json").write_text(json.dumps(body), encoding="utf-8")
        outs.append(external.trend_features(d, p, f))
    c = p.idx(f.info_date)
    for name in outs[0]:
        assert np.array_equal(
            outs[0][name][:, : c + 1], outs[1][name][:, : c + 1], equal_nan=True
        ), name
    assert nt  # module imported
