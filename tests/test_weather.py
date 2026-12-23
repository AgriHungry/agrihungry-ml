"""Weather features and collector (SCRUM-115 weather follow-up), on synthetic data only.

No network: the collector gets a fake fetcher. Anything that fits a model needs the optional
dependency group ``experiment`` and is skipped without it.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import json
import math
import random
import urllib.error
from datetime import date, timedelta
from pathlib import Path

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.collection import kma_asos as ka
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models import boosting as bo
from agrihungry_ml.models import boosting_compare as bc
from agrihungry_ml.models import boosting_weather_compare as bw
from agrihungry_ml.models import weather as w
from agrihungry_ml.preprocessing.region_daily import aggregate
from test_baseline_compare import _tree_hashes, _write_snapshot
from test_boosting import END, TUNE_END, _rows

HAS_LGBM = importlib.util.find_spec("lightgbm") is not None and importlib.util.find_spec("numpy")
needs_lgbm = pytest.mark.skipif(not HAS_LGBM, reason="lightgbm/numpy not installed")

START = date(2022, 11, 1)
NORMALS_END = date(2024, 11, 29)
CONFIG = {
    "region_stations": {
        "3311": {"station": "A"},
        "3211": {"station": "B"},
        "3111": {"station": "A"},
    },
    "origin_stations": {"onion": {"stations": ["B", "C"]}},
}
FAKE_KEY = "k3y/with+odd=chars%and spaces" + "x" * 30


def _days(
    *, after: date | None = None, shift: float = 40.0, stations: tuple[str, ...] = ("A", "B", "C")
) -> dict[str, dict[date, w.Day]]:
    """Seasonal temperature + noise, rain on some days; values after ``after`` are shifted."""
    rng = random.Random(11)  # noqa: S311 - deterministic test data
    out: dict[str, dict[date, w.Day]] = {s: {} for s in stations}
    day = START
    while day <= END:
        for i, stn in enumerate(stations):
            t = 12 - 14 * math.cos(2 * math.pi * (day.timetuple().tm_yday - 20) / 365) + i
            avg = t + rng.gauss(0, 2)
            rain = 0.0 if rng.random() < 0.6 else rng.uniform(0.0, 30.0)
            if after is not None and day > after:
                avg, rain = avg + shift, rain + shift
            out[stn][day] = w.Day(avg, avg - 5, avg + 6, rain)
        day += timedelta(days=1)
    return out


def _ctx(days: dict[str, dict[date, w.Day]], normals: w.Climatology | None = None):
    ctx = w.WeatherContext.build(days, CONFIG, NORMALS_END)
    return ctx if normals is None else dataclasses.replace(ctx, normals=normals, _cache={})


def _same(a: list[float], b: list[float]) -> bool:
    return len(a) == len(b) and all(
        (math.isnan(x) and math.isnan(y)) or x == y for x, y in zip(a, b, strict=True)
    )


# --- features: leakage ----------------------------------------------------------------------


def test_features_ignore_every_weather_value_after_the_cutoff() -> None:
    cutoff = date(2025, 3, 14)
    base = _ctx(_days())
    future = _ctx(_days(after=cutoff), normals=base.normals)  # same normals, different future
    for region in ("3311", "3211", "3111"):
        a = base.vector(region, "onion", cutoff)
        b = future.vector(region, "onion", cutoff)
        assert not all(math.isnan(x) for x in a)
        assert _same(a, b)
    # the cutoff day itself *is* known: changing it changes the features
    on_cutoff = _days()
    for stn in on_cutoff:
        d = on_cutoff[stn][cutoff]
        on_cutoff[stn][cutoff] = w.Day(d.avg + 30, d.tmin + 30, d.tmax + 30, d.rain + 50)
    assert not _same(
        base.vector("3311", "onion", cutoff),
        _ctx(on_cutoff, base.normals).vector("3311", "onion", cutoff),
    )
    # the day after the cutoff is not
    next_day = _days()
    for stn in next_day:
        d = next_day[stn][cutoff + timedelta(days=1)]
        next_day[stn][cutoff + timedelta(days=1)] = w.Day(d.avg + 30, d.tmin, d.tmax, d.rain + 50)
    assert _same(
        base.vector("3311", "onion", cutoff),
        _ctx(next_day, base.normals).vector("3311", "onion", cutoff),
    )


def test_normals_are_built_from_the_training_window_only() -> None:
    a = w.Climatology.build(_days(), NORMALS_END)
    b = w.Climatology.build(_days(after=NORMALS_END), NORMALS_END)
    assert a.temp == b.temp and a.rain == b.rain
    c = w.Climatology.build(_days(after=NORMALS_END - timedelta(days=400)), NORMALS_END)
    assert a.temp != c.temp  # the same statistic does move when *training* weather moves


def test_context_normals_do_not_move_with_tuning_or_test_weather() -> None:
    a = _ctx(_days())
    b = _ctx(_days(after=NORMALS_END))  # tune + test period shifted by 40 degrees
    assert a.normals == b.normals
    cutoff = NORMALS_END - timedelta(days=30)  # a training-window origin: identical features
    assert _same(a.vector("3311", "onion", cutoff), b.vector("3311", "onion", cutoff))


# --- features: values ----------------------------------------------------------------------


def test_feature_values_on_a_hand_checkable_window() -> None:
    cutoff = date(2025, 1, 31)
    days = {"A": {}}
    for k in range(28):
        d = cutoff - timedelta(days=k)
        # last 7 days: -6 / -1 degrees with 2 mm rain on the cutoff day only
        cold = k < 3
        days["A"][d] = w.Day(-3.0, -6.0 if cold else -1.0, 2.0, 2.0 if k == 0 else 0.0)
    ctx = w.WeatherContext.build(
        days, {"region_stations": {"R": {"station": "A"}}, "origin_stations": {}}, NORMALS_END
    )
    vec = dict(
        zip(w.WEATHER_LOCAL_NAMES, ctx.vector("R", "none", cutoff)[: w.PER_SOURCE], strict=True)
    )
    assert vec["wl_ta_mean7"] == pytest.approx(-3.0)
    assert vec["wl_ta_min7"] == -6.0
    assert vec["wl_cold_days7"] == 3.0 and vec["wl_cold_days28"] == 3.0
    assert vec["wl_hot_days7"] == 0.0
    assert vec["wl_rain_sum7"] == pytest.approx(2.0) and vec["wl_rain_days28"] == 1.0
    assert math.isnan(vec["wl_ta_anom7"])  # no normals for a station without training-window days
    origin = ctx.vector("R", "none", cutoff)[w.PER_SOURCE :]
    assert all(math.isnan(x) for x in origin)  # item without origin stations


def test_missing_weather_stays_missing_and_blank_rain_means_dry_only_when_observed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "asos_daily.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(ka.CSV_COLUMNS)
        out.writerow(["A", "2025-01-01", "1.5", "-2.0", "5.0", ""])  # observed, blank rain -> 0
        out.writerow(["A", "2025-01-02", "", "", "", ""])  # not observed -> all missing
        out.writerow(["A", "2025-01-03", "2.0", "", "6.0", "0.0"])  # trace rain stays 0.0
    days = w.load_daily_csv(path)["A"]
    assert days[date(2025, 1, 1)].rain == 0.0
    assert all(math.isnan(x) for x in dataclasses.astuple(days[date(2025, 1, 2)]))
    assert math.isnan(days[date(2025, 1, 3)].tmin) and days[date(2025, 1, 3)].rain == 0.0


def test_sparse_windows_give_nan_not_zero() -> None:
    cutoff = date(2025, 2, 10)
    days = {"A": {cutoff - timedelta(days=k): w.Day(3.0, 0.0, 6.0, 1.0) for k in range(2)}}
    ctx = w.WeatherContext.build(
        days, {"region_stations": {"R": {"station": "A"}}, "origin_stations": {}}, NORMALS_END
    )
    vec = ctx.vector("R", "x", cutoff)[: w.PER_SOURCE]
    assert all(math.isnan(x) for x in vec)  # 2 of 7+ days observed < half of every window
    assert all(math.isnan(x) for x in ctx.vector("UNKNOWN", "x", cutoff))


# --- collector ----------------------------------------------------------------------------


def _page(rows: list[dict[str, str]], total: int | None = None) -> str:
    return json.dumps(
        {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                "body": {
                    "totalCount": total if total is not None else len(rows),
                    "items": {"item": rows},
                },
            }
        }
    )


def _item(stn: str, day: date) -> dict[str, str]:
    return {
        "stnId": stn,
        "stnNm": "N" + stn,
        "tm": day.isoformat(),
        "avgTa": "1.0",
        "minTa": "-2.0",
        "maxTa": "4.0",
        "sumRn": "",
    }


def test_collector_caps_requests_paces_them_and_never_stores_the_key(tmp_path: Path) -> None:
    urls: list[str] = []
    clock = {"t": 0.0}
    sleeps: list[float] = []

    def fetch(url: str) -> str:
        urls.append(url)
        clock["t"] += 0.1
        return _page([_item("101", date(2025, 1, 1))], total=2500)  # always "more pages"

    def sleep(s: float) -> None:
        sleeps.append(s)
        clock["t"] += s

    report = ka.collect(
        tmp_path,
        FAKE_KEY,
        ["101", "102"],
        date(2025, 1, 1),
        date(2025, 1, 31),
        max_requests=3,
        rows_per_page=1000,
        fetch=fetch,
        sleep=sleep,
        monotonic=lambda: clock["t"],
    )
    assert report.stopped == "MAX_REQUESTS_REACHED" and len(urls) == 3
    assert ka.count_calls(tmp_path) == 3
    assert all(s >= 0.9 - 1e-9 for s in sleeps) and len(sleeps) == 2  # >= 1 s between starts
    assert all(FAKE_KEY not in u for u in urls)  # the key is URL-encoded in the request...
    blob = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
    assert FAKE_KEY not in blob and "serviceKey" not in blob  # ...and stored nowhere
    # a restart continues from the stored pages and the persisted call count (cap holds)
    again = ka.collect(
        tmp_path, FAKE_KEY, ["101", "102"], date(2025, 1, 1), date(2025, 1, 31), max_requests=3,
        rows_per_page=1000, fetch=fetch, sleep=sleep, monotonic=lambda: clock["t"],
    )  # fmt: skip
    assert len(urls) == 3 and again.stopped == "MAX_REQUESTS_REACHED"


def test_collector_retries_once_and_masks_the_key_in_errors(tmp_path: Path) -> None:
    calls: list[str] = []

    def failing(url: str) -> str:
        calls.append(url)
        raise urllib.error.URLError(f"cannot open {url}")

    with pytest.raises(ka.KmaError) as err:
        ka.collect(
            tmp_path, FAKE_KEY, ["101"], date(2025, 1, 1), date(2025, 1, 2), fetch=failing,
            sleep=lambda _: None, monotonic=lambda: 0.0,
        )  # fmt: skip
    assert len(calls) == 2  # one try + one retry
    assert FAKE_KEY not in str(err.value) and "<KEY>" in str(err.value)
    assert FAKE_KEY not in (tmp_path / "calls.jsonl").read_text(encoding="utf-8")


def test_collector_does_not_retry_deterministic_service_errors(tmp_path: Path) -> None:
    bad = json.dumps({"response": {"header": {"resultCode": "99", "resultMsg": "too many rows"}}})
    calls: list[str] = []

    def fetch(url: str) -> str:
        calls.append(url)
        return bad

    with pytest.raises(ka.KmaError, match="RESULT_99"):
        ka.collect(
            tmp_path, FAKE_KEY, ["101"], date(2025, 1, 1), date(2025, 1, 2), fetch=fetch,
            sleep=lambda _: None, monotonic=lambda: 0.0,
        )  # fmt: skip
    assert len(calls) == 1
    with pytest.raises(ka.KmaError, match="MIN_INTERVAL_BELOW_FLOOR"):
        ka.collect(
            tmp_path, FAKE_KEY, ["101"], date(2025, 1, 1), date(2025, 1, 2), min_interval_s=0.5
        )


def test_collector_pages_and_builds_the_csv(tmp_path: Path) -> None:
    days = [date(2025, 1, 1) + timedelta(days=k) for k in range(5)]

    def fetch(url: str) -> str:
        page = int(url.split("pageNo=")[1].split("&")[0])
        chunk = days[(page - 1) * 2 : page * 2]
        return _page([_item("101", d) for d in chunk], total=len(days))

    report = ka.collect(
        tmp_path, FAKE_KEY, ["101"], days[0], days[-1], rows_per_page=2, fetch=fetch,
        sleep=lambda _: None, monotonic=lambda: 0.0,
    )  # fmt: skip
    assert report.requests == 3 and report.stopped is None
    summary = ka.build_daily_csv(tmp_path, tmp_path / "out" / ka.DAILY_CSV, ["101"])
    assert summary["rows"] == 5 and summary["station_names"] == {"101": ["N101"]}
    loaded = w.load_daily_csv(tmp_path / "out" / ka.DAILY_CSV)["101"]
    assert sorted(loaded) == days and loaded[days[0]].rain == 0.0  # blank rain, observed day


def test_weather_collect_without_a_key_stops_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Blank wins over the file, so no key is found even next to a .env.local that has one.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(ka.KEY_VARIABLE, "")
    (tmp_path / ".env.local").write_text(f"{ka.KEY_VARIABLE}=from-file\n", encoding="utf-8")
    code = main(["weather-collect", "--run-dir", str(tmp_path / "run"), "--out-dir", str(tmp_path)])
    assert code == 2 and "KMA_SERVICE_KEY" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_station_config_is_consistent_and_holds_no_secret() -> None:
    path = Path(__file__).resolve().parents[1] / "config" / "kma_asos_stations.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    stations = set(cfg["stations"])
    catalog = json.loads((path.parent / "kamis_service_catalog.json").read_text(encoding="utf-8"))
    assert {r["country_code"] for r in catalog["regions"]} == set(cfg["region_stations"])
    assert {v["station"] for v in cfg["region_stations"].values()} <= stations
    for origin in cfg["origin_stations"].values():
        assert set(origin["stations"]) <= stations
    assert "serviceKey" not in path.read_text(encoding="utf-8")


# --- model: needs the optional dependency ------------------------------------------------


def _write_weather(tmp_path: Path, days: dict[str, dict[date, w.Day]]) -> tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    csv_path = tmp_path / "asos_daily.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        out = csv.writer(fh, lineterminator="\n")
        out.writerow(ka.CSV_COLUMNS)
        for stn, series in sorted(days.items()):
            for day, d in sorted(series.items()):
                out.writerow([stn, day.isoformat(), d.avg, d.tmin, d.tmax, d.rain])
    cfg = tmp_path / "stations.json"
    cfg.write_text(json.dumps(CONFIG), encoding="utf-8")
    return csv_path, cfg


@pytest.fixture
def small_grids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        bc, "GRID", ((7, 30, "regression", "full"), (7, 30, "regression_l1", "no_cross"))
    )
    monkeypatch.setattr(
        bw,
        "WEATHER_GRID",
        ((7, 30, "regression", "weather_local"), (7, 30, "regression_l1", "weather_local+origin")),
    )


def _run(tmp_path: Path, name: str, rows, days, **kw):
    snap = _write_snapshot(tmp_path / name, rows)
    csv_path, cfg = _write_weather(tmp_path / f"{name}_w", days)
    return (
        snap,
        csv_path,
        cfg,
        bw.run_experiment(snap, csv_path, cfg, horizons=(1, 7), lags=(1, 3), **kw),
    )


@needs_lgbm
def test_price_only_model_inside_the_weather_run_reproduces_boosting_compare(
    tmp_path: Path, small_grids: None
) -> None:
    snap, csv_path, cfg, result = _run(tmp_path, "a", _rows(), _days())
    ref = bc.run_experiment(snap, horizons=(1, 7), lags=(1, 3))
    assert result["tuning"]["price_only"]["selected"] == ref["tuning"]["selected"]
    assert result["tuning"]["price_only"]["grid"] == ref["tuning"]["grid"]
    for run, ref_run in zip(result["runs"], ref["runs"], strict=True):
        assert run["leakage_checks"]["ok"] and run["common_rows"] == ref_run["common_rows"]
        for group, by_h in run["results"].items():
            for h, cell in by_h.items():
                got = cell["common"]["models"]
                want = ref_run["results"][group][h]["common"]["models"]
                for name in ("persistence", "mean_reversion_fitted", bc.MODEL):
                    assert got[name] == want[name]
                assert (
                    cell["interval_common"][bc.MODEL]
                    == ref_run["results"][group][h]["interval_common"]
                )
    # deterministic, and the same weather file gives the same bytes
    again = bw.run_experiment(snap, csv_path, cfg, horizons=(1, 7), lags=(1, 3))
    assert bt.dump_json(result) == bt.dump_json(again)
    assert "weather vs price" in bw.render_markdown(result)


@needs_lgbm
def test_tuning_never_sees_weather_after_the_tuning_window(
    tmp_path: Path, small_grids: None
) -> None:
    _, _, _, base = _run(tmp_path, "a", _rows(), _days(), tune_only=True)
    _, _, _, changed = _run(tmp_path, "b", _rows(), _days(after=TUNE_END), tune_only=True)
    assert base["tune_only"] and base["runs"] == []
    assert base["tuning"] == changed["tuning"]


@needs_lgbm
def test_test_weather_never_touches_tuning_or_the_price_only_model(
    tmp_path: Path, small_grids: None
) -> None:
    _, _, _, base = _run(tmp_path, "a", _rows(), _days())
    _, _, _, changed = _run(tmp_path, "b", _rows(), _days(after=TUNE_END))
    run, other = base["runs"][0], changed["runs"][0]
    assert base["tuning"] == changed["tuning"]
    for group, by_h in run["results"].items():
        for h, cell in by_h.items():  # price-only model and baselines do not see weather
            c, o = cell["common"]["models"], other["results"][group][h]["common"]["models"]
            assert c[bc.MODEL] == o[bc.MODEL] and c["persistence"] == o["persistence"]
    share = run["weather_gain_share"]["7"]
    assert share["price"] + share["weather_local"] + share["weather_origin"] == pytest.approx(1.0)


def test_cli_without_the_weather_file_says_so_and_runs_price_only(
    tmp_path: Path, small_grids: None, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("lightgbm")
    snap = _write_snapshot(tmp_path / "snap", _rows())
    before = _tree_hashes(snap)
    out = tmp_path / "out"
    args = ["boosting-compare", "--snapshot-dir", str(snap), "--out-dir", str(out)]
    args += ["--horizons", "1,7", "--lags", "1", "--with-weather"]
    args += ["--weather-csv", str(tmp_path / "missing.csv")]
    assert main(args) == 0
    assert "WEATHER_FILE_MISSING" in capsys.readouterr().err
    assert (out / "synthetic_v1" / "boosting_compare.json").is_file()
    assert not (out / "synthetic_v1" / "boosting_weather_compare.json").exists()
    assert _tree_hashes(snap) == before


@needs_lgbm
def test_cli_writes_the_weather_report(tmp_path: Path, small_grids: None) -> None:
    snap = _write_snapshot(tmp_path / "snap", _rows())
    csv_path, cfg = _write_weather(tmp_path / "w", _days())
    out = tmp_path / "out"
    args = ["boosting-compare", "--snapshot-dir", str(snap), "--out-dir", str(out)]
    args += ["--horizons", "1,7", "--lags", "1", "--with-weather"]
    args += ["--weather-csv", str(csv_path), "--weather-stations", str(cfg)]
    assert main(args) == 0
    target = out / "synthetic_v1"
    result = json.loads((target / "boosting_weather_compare.json").read_text(encoding="utf-8"))
    assert result["experiment_id"] == bw.EXPERIMENT_ID
    assert (target / "boosting_weather_compare.md").is_file()
    assert bo.ALL_FEATURE_NAMES[-1] == w.WEATHER_ORIGIN_NAMES[-1]


@needs_lgbm
def test_weather_columns_reach_the_model_and_the_samples(tmp_path: Path) -> None:
    # model level: a label driven by one weather column is learned from that column
    names = list(bo.ALL_FEATURE_NAMES)
    col = names.index("wl_ta_mean7")
    rng = random.Random(5)  # noqa: S311 - deterministic test data
    rows = []
    for _ in range(800):
        vec = [0.0] * len(names)
        vec[col] = rng.uniform(-10, 30)
        rows.append(vec)
    labels = [0.01 * r[col] for r in rows]
    cfg = bo.BoostingConfig(
        num_leaves=7, n_estimators=60, objective="regression", feature_set="weather_local"
    )
    model = bo.BoostingLogRatio(cfg, intervals=False)
    model.fit({1: (rows, labels)})
    gain = model.importance()["1"]
    assert gain["wl_ta_mean7"] > 0.9 and "wo_ta_mean7" not in gain  # origin bundle not selected
    low, high = [list(rows[0]), list(rows[0])]
    low[col], high[col] = -5.0, 25.0
    p_low, p_high = model.predict(1, [low, high])
    assert p_high - p_low > 0.1

    # sample level: price vector first, then weather, and the weather part obeys the cutoff
    series = aggregate(_rows())
    ctx = bo.FeatureContext.build(series)
    base = _ctx(_days())
    tasks = bt.make_tasks(series, (7,), 1, date(2025, 6, 1), date(2025, 6, 20), date(2025, 6, 1))
    first = bw._featurizer(ctx, base)(tasks)
    shifted = bw._featurizer(ctx, _ctx(_days(after=date(2025, 6, 19)), base.normals))(tasks)
    n_price, n_all = len(bo.FEATURE_NAMES), len(bo.ALL_FEATURE_NAMES)
    assert all(s is not None and len(s.vec) == n_all for s in first)
    for a, b, t in zip(first, shifted, tasks, strict=True):
        assert a is not None and b is not None and a.vec[:n_price] == b.vec[:n_price]
        same = _same(a.vec[n_price:], b.vec[n_price:])
        assert same == (t.cutoff <= date(2025, 6, 19))  # only cutoffs after the shift see it
