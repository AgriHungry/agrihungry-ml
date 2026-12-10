"""Leakage tests for the follow-up 3 paths (synthetic data): later publication and outage
variants of the wholesale features, tuning and feature selection inputs, the switch/stacking
rules and the deep-model inputs."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from agrihungry_ml.research import core, evalr, external, runner
from agrihungry_ml.research import folds as fo
from agrihungry_ml.research import panel as pn
from agrihungry_ml.research import wholesale as wh
from test_boosting import END, START, _rows

FOLD = fo.Fold("T1", date(2025, 6, 1), date(2025, 8, 31))
BUNDLES = {"wh_basic", "wh_spread", "wh_comp"}


def _need(*names: str):
    missing = [n for n in names if importlib.util.find_spec(n) is None]
    return pytest.mark.skipif(bool(missing), reason=f"research group not installed: {missing}")


def _write_wholesale(root: Path, change_after: date | None = None) -> Path:
    out = root / "raw" / "110001"
    out.mkdir(parents=True)
    day = START
    k = 0
    while day <= END:
        if day.weekday() != 6:
            k += 1
            changed = change_after is not None and day > change_after
            rows = [
                {
                    "gds_sclsf_cd": "03",
                    "grd_nm": grade,
                    "plor_nm": f"{prov} x",
                    "unit_tot_qty": str((100 + k % 17 + j) * (5 if changed else 1)),
                    "totprc": str(
                        (100 + k % 17 + j) * (1000 + 3 * (k % 31)) * (40 if changed else 1)
                    ),
                }  # fmt: skip
                for j, (grade, prov) in enumerate(
                    (("특", "A"), ("상", "B"), ("특", "C" if k % 5 else "D"))
                )
            ]
            body = {
                "response": {
                    "header": {"resultCode": "00"},
                    "body": {"totalCount": len(rows), "items": rows},
                }
            }
            (out / f"{day.isoformat()}_onion_p1.json").write_text(
                json.dumps(body), encoding="utf-8"
            )
        day += timedelta(days=1)
    return root


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    cut = FOLD.info_date
    a = _write_wholesale(tmp_path_factory.mktemp("wh_a"))
    b = _write_wholesale(tmp_path_factory.mktemp("wh_b"), change_after=cut)
    return (
        pn.panel_from_rows(_rows(), None, {}),
        wh.WholesaleProvider(a),
        wh.WholesaleProvider(b),
        cut,
    )


@pytest.mark.parametrize(
    "kw", [{}, {"delay": 1}, {"delay": 2}, {"gap": 3}, {"gap": 14}, {"stale": 7}]
)
def test_wholesale_variants_ignore_later_settlements(sources, kw) -> None:
    panel, a, b, cut = sources
    fa, fb = a.features(BUNDLES, panel, FOLD, **kw), b.features(BUNDLES, panel, FOLD, **kw)
    # climatology and spread statistics are fitted up to the information date; beyond that a
    # value of day t may only use settlements of days <= t - delay - (gap or stale)
    late = kw.get("delay", 0) + kw.get("stale", 0) + kw.get("gap", 0)
    safe = panel.idx(cut) + late
    assert set(fa) == set(fb)
    for name in fa:
        assert np.array_equal(fa[name][:, : safe + 1], fb[name][:, : safe + 1], equal_nan=True), (
            name
        )
    # ... and the change is visible later (so the check is not vacuous)
    if kw.get("gap", 0) < 14:  # with 14 days missing hardly any value still depends on data
        assert any(not np.array_equal(fa[n], fb[n], equal_nan=True) for n in fa)


def test_delayed_publication_fits_nothing_on_unpublished_days(sources, tmp_path) -> None:
    panel, a, _, _ = sources
    for delay in (1, 2):
        cut = FOLD.info_date - timedelta(days=delay)
        b = wh.WholesaleProvider(_write_wholesale(tmp_path / str(delay), change_after=cut))
        fa = a.features(BUNDLES, panel, FOLD, delay=delay)
        fb = b.features(BUNDLES, panel, FOLD, delay=delay)
        info = panel.idx(FOLD.info_date)
        for name in fa:  # every training value and every fitted statistic is unchanged
            assert np.array_equal(
                fa[name][:, : info + 1], fb[name][:, : info + 1], equal_nan=True
            ), name


def test_wholesale_delay_shifts_the_values_and_gap_zero_is_the_default(sources) -> None:
    panel, a, _, _ = sources
    base = a.features(BUNDLES, panel, FOLD)
    zero = a.features(BUNDLES, panel, FOLD, delay=0, gap=0, stale=0)
    late = a.features(BUNDLES, panel, FOLD, delay=2)
    for name in base:
        assert np.array_equal(base[name], zero[name], equal_nan=True), name
    assert np.array_equal(late["wh_p7"][:, 100:], base["wh_p7"][:, 98:-2], equal_nan=True)
    gap = a.features(BUNDLES, panel, FOLD, gap=14)
    assert np.isnan(gap["wh_p7"]).all()  # no settlement left inside the 7-day window
    assert np.isfinite(gap["wh_chg14_28"]).sum() == 0 and np.isfinite(gap["wh_hhi14"]).any()


def test_wholesale_modifiers_reach_the_provider(sources, tmp_path_factory) -> None:
    panel, a, _, _ = sources
    call = external.provider({"data": {"wholesale_dir": str(a.raw_dir)}})
    spec = ("wh_basic", "wh_delay=2")
    assert np.array_equal(
        call(spec, panel, FOLD)["wh_p7"],
        a.features({"wh_basic"}, panel, FOLD, delay=2)["wh_p7"],
        equal_nan=True,
    )


def _runs(tmp_path: Path, sources):
    """Two runs that differ only in prices and settlements after the fold's information date."""
    _, a, _, _ = sources
    b = _write_wholesale(tmp_path / "wh_future", change_after=FOLD.info_date)
    out = []
    for i, (rows, raw) in enumerate(((_rows(), a.raw_dir), (_rows(scale_after=FOLD.info_date), b))):
        pp = core.PreparedPanel(pn.panel_from_rows(rows, None, {}))
        provider = external.provider({"data": {"wholesale_dir": str(raw)}})
        out.append(runner.Run(pp, tmp_path / f"run{i}", provider))
    return out


def test_tuning_and_selection_inputs_end_before_the_fold(tmp_path, sources) -> None:
    from agrihungry_ml.research import trees

    ra, rb = _runs(tmp_path, sources)
    for spec in (core.Spec(), trees.WH_ALL):
        for (da, ta), (db, tb) in zip(
            trees.inner_data(ra, spec, FOLD, 2), trees.inner_data(rb, spec, FOLD, 2), strict=True
        ):
            assert np.array_equal(da.x_tr, db.x_tr, equal_nan=True)
            assert np.array_equal(da.x_te, db.x_te, equal_nan=True)
            assert np.array_equal(da.y_tr, db.y_tr) and np.array_equal(ta.actual, tb.actual)


@_need("optuna")
def test_optuna_trials_do_not_change_with_the_future(tmp_path, sources) -> None:
    from agrihungry_ml.research import trees

    ra, rb = _runs(tmp_path, sources)
    a = trees.study_fold(ra, "lgbm_price", FOLD, trials=3)["trials"]
    b = trees.study_fold(rb, "lgbm_price", FOLD, trials=3)["trials"]
    assert a == b and len(a) == 3
    assert a[0]["params"]["leaves"] == trees.DEFAULTS["lgbm"]["leaves"]


def _tables(n_folds: int = 4) -> list[evalr.FoldTable]:
    rng = np.random.default_rng(3)
    out = []
    for k in range(n_folds):
        h = np.tile(np.array(fo.HORIZONS), 40)
        last = rng.uniform(900, 1100, len(h))
        z = np.zeros(len(h), dtype=int)
        out.append(
            evalr.FoldTable(
                f"F{k + 1}",
                z,
                h,
                np.arange(len(h)),
                z,
                last * np.exp(rng.normal(0, 0.05, len(h))),
                last,
                z,
                z,
                np.ones(len(h), bool),
            )  # fmt: skip
        )
    return out


def test_switch_rule_uses_earlier_folds_only() -> None:
    from agrihungry_ml.research import combine

    tables = _tables()
    preds = [t.last * 1.02 for t in tables]
    t = tables[2]
    a = combine.switch_choice(tables, preds, 2, t.h, t.item, "past_h")
    changed = [*tables[:2], *[_replace_actual(x, x.last * 1.02) for x in tables[2:]]]
    b = combine.switch_choice(changed, preds, 2, t.h, t.item, "past_h")
    assert np.array_equal(a, b)
    first = combine.switch_choice(tables, preds, 0, t.h, t.item, "past_item_h")
    assert np.array_equal(first, t.h != 1)


def _replace_actual(t: evalr.FoldTable, actual: np.ndarray) -> evalr.FoldTable:
    return evalr.FoldTable(**{**t.__dict__, "actual": actual})


@_need("scipy")
def test_stacking_weights_of_a_fold_ignore_that_fold_and_later_ones() -> None:
    from agrihungry_ml.research import combine

    class FakeRun:
        def __init__(self, tables):
            self.tables = tables

        def table(self, fold):
            return self.tables[int(fold.name[1:]) - 1], None

    tables = _tables()
    folds = [fo.Fold(t.name, FOLD.test_start, FOLD.test_end) for t in tables]
    rng = np.random.default_rng(5)
    members = combine.registry()["stack_price"].recipe[1]
    memo = {m: [t.last * np.exp(rng.normal(0, 0.02, len(t.h))) for t in tables] for m in members}
    results = []
    for tabs in (tables, [*tables[:2], *[_replace_actual(t, t.actual * 3) for t in tables[2:]]]):
        pr = combine.Predictor(FakeRun(tabs), folds, {})
        pr.memo.update(memo)
        pred = pr.get("stack_price")
        results.append((pred, pr.info["stack_price"]["weights_by_fold"]))
    (pa, wa), (pb, wb) = results
    assert wa[:3] == wb[:3] and wa[2]  # folds 1-3 were fitted on folds 1-2 at most
    for k in range(3):
        assert np.array_equal(pa[k], pb[k])
    assert wa[3] != wb[3]  # the check can see a change when it should


def test_deep_ratio_inputs_and_labels_stop_at_the_information_date() -> None:
    from agrihungry_ml.research import deep

    a = core.PreparedPanel(pn.panel_from_rows(_rows(), None, {}))
    b = core.PreparedPanel(pn.panel_from_rows(_rows(scale_after=FOLD.info_date), None, {}))
    info = a.panel.idx(FOLD.info_date)
    xa, xb = deep.ratio_arrays(a), deep.ratio_arrays(b)
    for name in ("log", "obs", "nat"):
        assert np.array_equal(xa[name][:, : info + 1], xb[name][:, : info + 1], equal_nan=True)
    sa, sb = deep.ratio_samples(a, FOLD), deep.ratio_samples(b, FOLD)
    for name in ("s", "c", "y", "tgt"):
        assert np.array_equal(sa[name], sb[name], equal_nan=True), name
    assert sa["tgt"][~np.isnan(sa["y"])].max() <= info


@_need("pandas")
def test_neural_input_frame_ends_at_the_cutoff() -> None:
    from agrihungry_ml.research import deep

    cut_day = date(2025, 3, 14)
    a = core.PreparedPanel(pn.panel_from_rows(_rows(), None, {}))
    b = core.PreparedPanel(pn.panel_from_rows(_rows(scale_after=cut_day), None, {}))
    cut = a.panel.idx(cut_day)
    fa = deep.nf_frame(a, [("0", 0, cut)], 400, None)
    fb = deep.nf_frame(b, [("0", 0, cut)], 400, None)
    assert fa.equals(fb) and fa["ds"].max().date() == cut_day


_TORCH_CHECK = """
import faulthandler

faulthandler.enable()
from test_research_followup import FOLD, _rows
import numpy as np
from agrihungry_ml.research import core, deep, panel as pn

outs = []
for rows in (_rows(), _rows(scale_after=FOLD.info_date)):
    pp = core.PreparedPanel(pn.panel_from_rows(rows, None, {}))
    tasks = core.test_tasks(pp, FOLD)
    data = deep._Data(deep.ratio_arrays(pp), pp, "cpu")
    preds, info = deep.ratio_fold(pp, data, FOLD, tasks, "gru", [1], 2, 2)
    early = tasks.cut <= pp.panel.idx(FOLD.info_date)
    outs.append((preds[1][early], info["best"], [t["inner_score"] for t in info["trials"]]))
assert outs[0][1] == outs[1][1] and outs[0][2] == outs[1][2]
# only the first origin has its information cutoff at or before the fold information date
assert np.allclose(outs[0][0], outs[1][0]) and len(outs[0][0]) > 0
"""


@_need("torch")
def test_deep_ratio_tuning_does_not_change_with_the_future() -> None:
    """Runs in its own interpreter: it changes global torch settings and keeps torch apart from
    the LightGBM runtime loaded by other tests."""
    here = Path(__file__).parent
    # hiding the GPU (CUDA_VISIBLE_DEVICES=-1) makes the CUDA build of torch crash on CPU backward
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["PYTHONPATH"] = str(here)
    done = subprocess.run(
        [sys.executable, "-c", _TORCH_CHECK], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
