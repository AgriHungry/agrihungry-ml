"""Offline 52-week forecast **candidate** for one ``base_date``, checked in time order (SCRUM-70).

Unlike :mod:`weekly_year_artifact` (accepted horizons only), every weekly slot may hold a value
here, and none of them is accepted: this is a research candidate next to the evidence about it.

Everything is derived from ``base_date`` and ``lag``, and nothing after the candidate's own
information cutoff ``base_date - lag`` is read:

* ``replay_base = base_date - 364`` days: the same 52-week frame issued one year earlier.
* ``selection_cutoff = replay_base - lag`` (= candidate cutoff - 364). Per item identity + unit
  and horizon band, the baseline with the lower common-cohort MAE on targets
  ``<= selection_cutoff`` is selected (tie: persistence). Regions are pooled. No common row: no
  selection and no candidate value in that band.
* holdout targets are in ``(selection_cutoff, min(cutoff, last source date)]``, scored in three
  views: every origin, only origins ``>= replay_base`` (issued after the selection data closed)
  and the single ``replay_base`` trajectory.
* history starts at the 3-calendar-year window ending at ``selection_cutoff``. Both baselines
  (:class:`~agrihungry_ml.models.baselines.Persistence`, ``SeasonalNaive``) are unfitted; every
  forecast reads observations ``<= its own origin - lag`` only.
* a series gets a candidate value only if persistence could forecast at that origin (last
  observation at most 7 days old at the cutoff, the SCRUM-44 input rule), in evaluation as in
  generation. A selected model that abstains is not replaced by the other one.

Not a service forecast: no ``modelVersion``, interval value, numeric ID or database write.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models import forecast_artifact as fa
from agrihungry_ml.models import long_horizon as lh
from agrihungry_ml.models import weekly_year_artifact as wy
from agrihungry_ml.models.baselines import (
    AvailableHistory,
    Persistence,
    SeasonalNaive,
    SeriesHistory,
)
from agrihungry_ml.models.validation_coverage import train_window_start
from agrihungry_ml.preprocessing.region_daily import (
    STATUS_TRADED,
    DailyAggregate,
    SeriesKey,
    aggregate,
)

ARTIFACT_SCHEMA = 1
ARTIFACT_ID = "scrum70-offline-year-candidate-v1"
STATUS = "OFFLINE_CANDIDATE_NOT_ACCEPTED_NOT_FOR_SERVICE"
SELECTION_RULE = "LOWER_COMMON_MAE_PER_ITEM_UNIT_AND_BAND_V1"
NOT_ACCEPTED = "NOT_ACCEPTED"

REPLAY_OFFSET_DAYS = max(wy.WEEKLY_HORIZONS)  # 364: the same frame one year earlier
BANDS: tuple[tuple[int, int], ...] = tuple(
    b for b in lh.HORIZON_BANDS if b[1] <= REPLAY_OFFSET_DAYS
)

PERSISTENCE = Persistence()
SEASONAL = SeasonalNaive()
MODELS = (PERSISTENCE.name, SEASONAL.name)

# Why a baseline or the candidate has no value (internal notes, not a public contract).
REASON_NO_OBSERVATION = fa.REASON_NO_OBSERVATION
REASON_STALE = fa.REASON_STALE
REASON_NO_SEASONAL = "NO_OBSERVATION_NEAR_TARGET_MINUS_364D"
REASON_NO_SELECTION = "NO_SELECTION_EVIDENCE_IN_BAND"

# Replay slot states.
SCORED = "SCORED"
NO_CANDIDATE = "TARGET_OBSERVED_NO_CANDIDATE_VALUE"
TARGET_MISSING = "TARGET_ALL_MARKETS_DASH"
TARGET_NO_ROW = "TARGET_NO_SOURCE_ROW"
TARGET_NOT_YET = "TARGET_AFTER_EVALUATION_END"

# Reasons that hold for every run of this design, whatever the numbers say.
STANDING_REASONS = (
    "NO_APPROVED_ERROR_OR_MINIMUM_SAMPLE_THRESHOLD",
    "SCRUM44_POLICY_ACCEPTS_ONLY_H_1_7_14_28",
    "SINGLE_HOLDOUT_YEAR",
    "OVERLAPPING_ROWS_NO_SIGNIFICANCE_TEST",
    "SELECTION_RULE_WRITTEN_AFTER_SCRUM69_LONG_HORIZON_RESULTS_WERE_KNOWN",
    "PUBLICATION_AND_REVISION_TIMES_UNVERIFIED",
    "NO_VALIDATED_PREDICTION_INTERVAL",
)

SOURCE_FILES = (
    *wy.SOURCE_FILES,
    "models/year_candidate.py",
)


def band_of(horizon: int) -> str:
    for lo, hi in BANDS:
        if lo <= horizon <= hi:
            return lh._band_label((lo, hi))
    raise ValueError("HORIZON_OUTSIDE_BANDS")


BAND_LABELS = tuple(lh._band_label(b) for b in BANDS)


def _forecast(
    view: AvailableHistory, target: date
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Both baselines on one history view, with the reason for each missing value."""
    values = {
        PERSISTENCE.name: PERSISTENCE.predict(view, target),
        SEASONAL.name: SEASONAL.predict(view, target),
    }
    reasons: dict[str, str] = {}
    if values[PERSISTENCE.name] is None:
        reasons[PERSISTENCE.name] = REASON_NO_OBSERVATION if view.last() is None else REASON_STALE
    if values[SEASONAL.name] is None:
        reasons[SEASONAL.name] = REASON_NO_SEASONAL
    return values, reasons


def _candidate(
    values: dict[str, float | None], reasons: dict[str, str], selected: str | None
) -> tuple[float | None, str | None]:
    """Candidate value and, if none, why: input gate first, then selection, then the model."""
    if values[PERSISTENCE.name] is None:
        return None, reasons[PERSISTENCE.name]
    if selected is None:
        return None, REASON_NO_SELECTION
    return values[selected], reasons.get(selected)


class _Scored:
    """Evaluation tasks with both baseline forecasts."""

    def __init__(self, tasks: list[bt.Task], histories: dict[SeriesKey, SeriesHistory]) -> None:
        self.tasks = tasks
        self.preds: list[dict[str, float | None]] = []
        self.reasons: list[dict[str, str]] = []
        for t in tasks:
            values, reasons = _forecast(histories[t.key].until(t.cutoff), t.target)
            self.preds.append(values)
            self.reasons.append(reasons)

    def common(self, idx: Sequence[int]) -> list[int]:
        return [i for i in idx if all(self.preds[i][m] is not None for m in MODELS)]

    def mae(self, idx: Sequence[int], model: str) -> float | None:
        if not idx:
            return None
        return fmean(abs(self.preds[i][model] - self.tasks[i].actual) for i in idx)  # type: ignore[operator]

    def metrics(self, pairs: list[tuple[float, float]]) -> dict[str, Any]:
        mae = fmean(abs(p - a) for p, a in pairs) if pairs else None
        return {"mae_krw": None if mae is None else round(mae), "wape": bt.wape(pairs)}

    def cell(self, idx: list[int], selected: str | None) -> dict[str, Any]:
        """One sample of one item unit: availability, the common-cohort comparison and the
        candidate on its own rows."""
        com = self.common(idx)
        own: list[tuple[float, float]] = []
        why_not: Counter[str] = Counter()
        for i in idx:
            value, reason = _candidate(self.preds[i], self.reasons[i], selected)
            if value is None:
                why_not[str(reason)] += 1
            else:
                own.append((value, self.tasks[i].actual))
        maes = {m: self.mae(com, m) for m in MODELS}
        other = [m for m in MODELS if m != selected]
        lower = None
        if com and selected is not None:
            lower = maes[selected] < maes[other[0]]  # type: ignore[operator]
        return {
            "targets": len(idx),
            "predicted": {m: sum(1 for i in idx if self.preds[i][m] is not None) for m in MODELS},
            "common": {
                "n": len(com),
                "distinct_target_dates": len({self.tasks[i].target for i in com}),
                "distinct_origins": len({self.tasks[i].base for i in com}),
                "regions": len({self.tasks[i].key.country_code for i in com}),
                **{
                    m: self.metrics([(self.preds[i][m], self.tasks[i].actual) for i in com])  # type: ignore[misc]
                    for m in MODELS
                },
            },
            "selected_model": selected,
            "selected_strictly_lower_on_common": lower,
            "candidate_own": {
                "n": len(own),
                **self.metrics(own),
                "no_value_by_reason": dict(sorted(why_not.items())),
            },
        }


def _select(scored: _Scored, dev: list[int], groups: list[str]) -> dict[str, dict[str, Any]]:
    cells: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i in dev:
        t = scored.tasks[i]
        cells[(bt.item_group(t.key), band_of(t.horizon))].append(i)
    out: dict[str, dict[str, Any]] = {}
    for g in groups:
        for band in BAND_LABELS:
            idx = cells.get((g, band), [])
            com = scored.common(idx)
            selected = None
            if com:
                # min() keeps the first of equal MAEs: a tie goes to persistence.
                selected = min(MODELS, key=lambda m: scored.mae(com, m))  # type: ignore[arg-type,return-value]
            out.setdefault(g, {})[band] = scored.cell(idx, selected)
    return out


def _view(
    scored: _Scored,
    idx: list[int],
    selection: dict[str, dict[str, Any]],
    series_keys: list[SeriesKey],
    *,
    by_horizon: bool,
) -> dict[str, Any]:
    """One holdout view: item x band, region combination x band and (optionally) item x h."""
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    combos: dict[tuple[SeriesKey, str], list[int]] = defaultdict(list)
    horizons: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i in idx:
        t = scored.tasks[i]
        g, band = bt.item_group(t.key), band_of(t.horizon)
        groups[(g, band)].append(i)
        combos[(t.key, band)].append(i)
        horizons[(g, t.horizon)].append(i)

    def chosen(g: str, band: str) -> str | None:
        return selection[g][band]["selected_model"]

    out: dict[str, Any] = {
        "tasks": len(idx),
        "by_item_group": {
            g: {b: scored.cell(groups.get((g, b), []), chosen(g, b)) for b in BAND_LABELS}
            for g in selection
        },
        "by_series": {
            k.label(): {
                b: scored.cell(combos.get((k, b), []), chosen(bt.item_group(k), b))
                for b in BAND_LABELS
            }
            for k in series_keys
        },
    }
    if by_horizon:
        out["by_horizon"] = {
            g: {
                str(h): scored.cell(horizons.get((g, h), []), chosen(g, band_of(h)))
                for h in wy.WEEKLY_HORIZONS
            }
            for g in selection
        }
    return out


def _replay_trajectory(
    key: SeriesKey,
    aggregates: Sequence[DailyAggregate],
    selection: dict[str, Any],
    replay_base: date,
    lag: int,
    evaluation_end: date,
) -> dict[str, Any]:
    """The 52 weekly slots of one series issued at ``replay_base``, every one accounted for."""
    view = SeriesHistory(aggregates).until(replay_base - timedelta(days=lag))
    by_day = {a.obs_date: a for a in aggregates}
    slots = []
    for h in wy.WEEKLY_HORIZONS:
        target = replay_base + timedelta(days=h)
        values, reasons = _forecast(view, target)
        selected = selection[band_of(h)]["selected_model"]
        value, reason = _candidate(values, reasons, selected)
        actual = None
        if target > evaluation_end:
            state = TARGET_NOT_YET
        elif target not in by_day:
            state = TARGET_NO_ROW
        elif by_day[target].status != STATUS_TRADED:
            state = TARGET_MISSING
        else:
            actual = by_day[target].price_float
            state = NO_CANDIDATE if value is None else SCORED
        slots.append(
            {
                "horizon_days": h,
                "target_date": target.isoformat(),
                "candidate_model": selected,
                "candidate_value": value,
                "candidate_no_value_reason": reason,
                "actual": actual,
                "state": state,
            }
        )
    return {
        "states": dict(sorted(Counter(s["state"] for s in slots).items())),
        "slots": slots,
    }


def _totals(scored: _Scored, idx: list[int], selection: dict[str, Any]) -> dict[str, Any]:
    """All bands of one view per item unit, on rows where both baselines forecast and the band
    has a selection, so candidate and both fixed baselines are compared on the same rows."""
    out: dict[str, Any] = {}
    for g in selection:
        rows = []
        for i in scored.common(idx):
            t = scored.tasks[i]
            if bt.item_group(t.key) != g:
                continue
            selected = selection[g][band_of(t.horizon)]["selected_model"]
            if selected is not None:
                rows.append((i, selected))
        out[g] = {
            "n": len(rows),
            "regions": len({scored.tasks[i].key.country_code for i, _ in rows}),
            "max_horizon_days": max((scored.tasks[i].horizon for i, _ in rows), default=None),
            "candidate": scored.metrics(
                [(scored.preds[i][m], scored.tasks[i].actual) for i, m in rows]  # type: ignore[misc]
            ),
            **{
                name: scored.metrics(
                    [(scored.preds[i][name], scored.tasks[i].actual) for i, _ in rows]  # type: ignore[misc]
                )
                for name in MODELS
            },
        }
    return out


def _leakage_checks(
    tasks: list[bt.Task],
    dev: list[int],
    holdout: list[int],
    strict: list[int],
    *,
    lag: int,
    window_start: date,
    selection_cutoff: date,
    cutoff: date,
) -> dict[str, Any]:
    """Recorded boundaries. ``ok`` is False when either side has nothing to check."""
    checks = {
        "cutoff_equals_target_minus_h_minus_lag": all(
            t.cutoff == t.target - timedelta(days=t.horizon + lag) for t in tasks
        ),
        "all_information_cutoffs_before_target": all(t.cutoff < t.target for t in tasks),
        "all_origins_on_or_after_history_start": all(t.base >= window_start for t in tasks),
        "selection_targets_on_or_before_selection_cutoff": all(
            tasks[i].target <= selection_cutoff for i in dev
        ),
        "holdout_targets_after_selection_cutoff": all(
            tasks[i].target > selection_cutoff for i in holdout
        ),
        "no_target_after_candidate_cutoff": all(t.target <= cutoff for t in tasks),
        "after_selection_view_issued_after_selection_data": all(
            tasks[i].cutoff >= selection_cutoff for i in strict
        ),
    }
    empty = not dev or not holdout
    return {
        "selection_tasks": len(dev),
        "holdout_tasks": len(holdout),
        **checks,
        "ok": not empty and all(checks.values()),
        "not_ok_reason": lh.NO_TASKS if empty else None,
    }


def _band_reasons(
    selection: dict[str, Any], views: dict[str, Any], group: str, band: str
) -> list[str]:
    if selection[group][band]["selected_model"] is None:
        return [REASON_NO_SELECTION]
    reasons = []
    for view, none_reason, worse_reason in (
        ("all_origins", "NO_HOLDOUT_ROWS", "SELECTED_NOT_LOWER_ON_HOLDOUT"),
        (
            "issued_after_selection",
            "NO_ROWS_ISSUED_AFTER_SELECTION",
            "SELECTED_NOT_LOWER_ON_ROWS_ISSUED_AFTER_SELECTION",
        ),
        ("replay_origin", "NO_REPLAY_ORIGIN_ROWS", "SELECTED_NOT_LOWER_ON_REPLAY_ORIGIN"),
    ):
        lower = views[view]["by_item_group"][group][band]["selected_strictly_lower_on_common"]
        if lower is None:
            reasons.append(none_reason)
        elif not lower:
            reasons.append(worse_reason)
    return reasons


def _candidate_series(
    meta: dict[str, Any],
    group: str | None,
    aggregates: Sequence[DailyAggregate],
    selection: dict[str, Any],
    base_date: date,
    lag: int,
) -> dict[str, Any]:
    cutoff = base_date - timedelta(days=lag)
    view = SeriesHistory(aggregates).until(cutoff)
    producing = meta["scope"] in fa.PRODUCING_SCOPES
    slots = []
    for week, h in enumerate(wy.WEEKLY_HORIZONS, start=1):
        target = base_date + timedelta(days=h)
        band = band_of(h)
        selected = None if group is None else selection[group][band]["selected_model"]
        if producing:
            values, reasons = _forecast(view, target)
            value, reason = _candidate(values, reasons, selected)
            if values[PERSISTENCE.name] is None:
                # input gate: no baseline value is offered for a series that fails it
                gate = reasons[PERSISTENCE.name]
                values, reasons = dict.fromkeys(MODELS), dict.fromkeys(MODELS, gate)
        else:
            reason = fa.REASON_HELD if meta["scope"] == fa.HELD else fa.REASON_NOT_ELIGIBLE
            values, reasons = dict.fromkeys(MODELS), dict.fromkeys(MODELS, reason)
            value = None
        slots.append(
            {
                "week": week,
                "target_date": target.isoformat(),
                "horizon_days": h,
                "band": band,
                "baseline_values": values,
                "baseline_no_value_reasons": reasons,
                "candidate_model": selected if producing else None,
                "candidate_value": value,
                "candidate_no_value_reason": reason,
                # with this availability lag seasonal naive can read only part of its window
                "seasonal_window_truncated": h + lag > SEASONAL.lag_days - SEASONAL.tolerance_days,
                "accepted": False,
                "lower_bound": None,
                "upper_bound": None,
            }
        )
    kept = {k: v for k, v in meta.items() if k not in ("predictions", "internal_no_result_reason")}
    return {
        **kept,
        "item_group": group,
        "weeks_with_candidate_value": sum(1 for s in slots if s["candidate_value"] is not None),
        "weekly_slots": slots,
    }


def build_year_candidate(snapshot_dir: Path, *, base_date: date, lag: int) -> dict[str, Any]:
    """Deterministic candidate and evidence for one ``base_date``; the snapshot is only read."""
    if lag < 1:
        raise ValueError("LAG_MUST_BE_POSITIVE")
    short = fa.build_artifact(snapshot_dir, base_date=base_date, lag=lag)
    snap = bt.load_snapshot(snapshot_dir, require_str_snapshot_id=True)
    if snap.file_sha256 != short["input"]["file_sha256"]:
        raise bt.SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")
    series = aggregate(snap.rows)

    cutoff = base_date - timedelta(days=lag)
    replay_base = base_date - timedelta(days=REPLAY_OFFSET_DAYS)
    selection_cutoff = replay_base - timedelta(days=lag)
    window_start = train_window_start(selection_cutoff)
    last_source = max((a.obs_date for v in series.values() for a in v), default=None)
    evaluation_end = cutoff if last_source is None else min(cutoff, last_source)

    # Nothing after the candidate's own cutoff exists from here on.
    capped = {k: [a for a in v if window_start <= a.obs_date <= cutoff] for k, v in series.items()}
    histories = {k: SeriesHistory(v) for k, v in capped.items()}
    keys = sorted(capped)
    groups = sorted({bt.item_group(k) for k in keys})
    tasks = bt.make_tasks(
        capped, wy.WEEKLY_HORIZONS, lag, window_start, evaluation_end, window_start
    )
    scored = _Scored(tasks, histories)
    dev = [i for i, t in enumerate(tasks) if t.target <= selection_cutoff]
    holdout = [i for i, t in enumerate(tasks) if t.target > selection_cutoff]
    strict = [i for i in holdout if tasks[i].base >= replay_base]
    replay = [i for i in strict if tasks[i].base == replay_base]

    selection = _select(scored, dev, groups)
    views = {
        "all_origins": _view(scored, holdout, selection, keys, by_horizon=True),
        "issued_after_selection": _view(scored, strict, selection, keys, by_horizon=True),
        "replay_origin": _view(scored, replay, selection, keys, by_horizon=False),
    }
    for name, idx in (
        ("all_origins", holdout),
        ("issued_after_selection", strict),
        ("replay_origin", replay),
    ):
        views[name]["totals_by_item_group"] = _totals(scored, idx, selection)
    views["replay_origin"]["trajectories"] = {
        k.label(): _replay_trajectory(
            k, capped[k], selection[bt.item_group(k)], replay_base, lag, evaluation_end
        )
        for k in keys
    }

    by_identity = {
        (k.category_code, k.item_code, k.kind_code, k.rank_code, k.unit, k.country_code): k
        for k in keys
    }
    candidates = []
    for meta in short["series"]:
        key = by_identity.get(tuple(meta[f] for f in fa.IDENTITY_FIELDS))
        candidates.append(
            _candidate_series(
                meta,
                None if key is None else bt.item_group(key),
                [] if key is None else capped[key],
                selection,
                base_date,
                lag,
            )
        )
    slots = [s for c in candidates for s in c["weekly_slots"]]
    valued = sum(1 for s in slots if s["candidate_value"] is not None)

    if bt.snapshot_hashes(snapshot_dir) != snap.file_sha256:
        raise bt.SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")
    package_dir = Path(__file__).resolve().parents[1]
    return {
        "artifact_schema": ARTIFACT_SCHEMA,
        "artifact_id": ARTIFACT_ID,
        "status": STATUS,
        "result_status": wy.HAS_VALUES if valued else wy.NO_VALUES,
        "base_date": base_date.isoformat(),
        "availability_lag_days": lag,
        "information_cutoff": cutoff.isoformat(),
        "generated_at": None,
        "interval": None,
        "model": {
            "candidates": list(MODELS),
            "selection_rule": SELECTION_RULE,
            "model_version": None,
            "model_version_status": "ISSUANCE_RULE_UNDECIDED",
            "max_age_days_at_cutoff": PERSISTENCE.max_age_days,
        },
        "acceptance": {
            "status": NOT_ACCEPTED,
            "meaning": "no weekly value in this file is accepted, validated or servable; band "
            "reasons describe this run's evidence and an empty list is not an acceptance",
            "standing_reasons": list(STANDING_REASONS),
            "reasons_by_item_group_and_band": {
                g: {b: _band_reasons(selection, views, g, b) for b in BAND_LABELS} for g in groups
            },
        },
        "prediction_bounds": {"status": "NOT_VALIDATED"},
        "policy": short["policy"],
        "input": short["input"],
        "code": {
            "package_version": __version__,
            "source_sha256": {n: bt.sha256_file(package_dir / n) for n in SOURCE_FILES},
        },
        "service_blockers": [*wy.SERVICE_BLOCKERS, "CANDIDATE_NOT_ACCEPTED"],
        "summary": {
            "series": len(candidates),
            "series_with_candidate_values": sum(
                1 for c in candidates if c["weeks_with_candidate_value"]
            ),
            "slots": len(slots),
            "slots_with_candidate_value": valued,
            "slots_without_value_by_reason": dict(
                sorted(
                    Counter(
                        s["candidate_no_value_reason"]
                        for s in slots
                        if s["candidate_value"] is None
                    ).items()
                )
            ),
        },
        "candidate_series": candidates,
        "evaluation": {
            "history_start": window_start.isoformat(),
            "selection_cutoff": selection_cutoff.isoformat(),
            "replay_base_date": replay_base.isoformat(),
            "holdout_target_window": [
                (selection_cutoff + timedelta(days=1)).isoformat(),
                evaluation_end.isoformat(),
            ],
            "horizon_bands": list(BAND_LABELS),
            "target": "observed TRADED region daily median on the exact target date; other days "
            "are not scored",
            "leakage_checks": _leakage_checks(
                tasks,
                dev,
                holdout,
                strict,
                lag=lag,
                window_start=window_start,
                selection_cutoff=selection_cutoff,
                cutoff=cutoff,
            ),
            "selection": selection,
            "holdout": views,
        },
    }


def _pct(metrics: dict[str, Any]) -> str:
    ratio = metrics["wape"]["ratio"]
    return "—" if ratio is None else f"{metrics['mae_krw']} / {ratio * 100:.2f}"


def _comparison(cell: dict[str, Any]) -> str:
    """``n: persistence MAE / WAPE% | seasonal MAE / WAPE%`` on the common rows."""
    com = cell["common"]
    return f"{com['n']} | {_pct(com[PERSISTENCE.name])} | {_pct(com[SEASONAL.name])}"


def _yes(value: bool | None) -> str:
    return "—" if value is None else "yes" if value else "NO"


def render_markdown(artifact: dict[str, Any]) -> str:
    ev = artifact["evaluation"]
    views = ev["holdout"]
    lc = ev["leakage_checks"]
    summary = artifact["summary"]
    reasons = artifact["acceptance"]["reasons_by_item_group_and_band"]
    start, end = ev["holdout_target_window"]
    lines = [
        f"# {artifact['artifact_id']} — {artifact['status']}",
        "",
        f"**Candidate only. Acceptance: {artifact['acceptance']['status']}.** baseDate "
        f"{artifact['base_date']}, lag {artifact['availability_lag_days']}, information cutoff "
        f"{artifact['information_cutoff']}. {artifact['result_status']}. modelVersion, "
        "generatedAt, interval, lowerBound, upperBound: null.",
        "",
        f"Snapshot `{artifact['input']['snapshot_id']}`, last source date "
        f"{artifact['input']['last_source_date']}. Series {summary['series']}, with candidate "
        f"values {summary['series_with_candidate_values']}; slots {summary['slots']}, with value "
        f"{summary['slots_with_candidate_value']}, without "
        f"{summary['slots_without_value_by_reason']}.",
        "",
        f"History from {ev['history_start']}. Selection on targets <= {ev['selection_cutoff']}; "
        f"holdout targets {start} – {end}; replay base {ev['replay_base_date']}. Leakage checks "
        f"ok: {lc['ok']} (selection tasks {lc['selection_tasks']}, holdout tasks "
        f"{lc['holdout_tasks']}).",
        "",
        "Standing reasons against acceptance: "
        + ", ".join(artifact["acceptance"]["standing_reasons"])
        + ".",
        "",
        "MAE in KRW per item unit; WAPE in %. Nothing is pooled across item units. Rows share "
        "targets and origins, so n is not a count of independent samples.",
        "",
        "## Selection and holdout, per item unit and band (common rows)",
        "",
    ]
    header = [
        "| view | band | selected | n | persist MAE / WAPE% | seas52w MAE / WAPE% "
        "| selected lower | target dates | candidate own n |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    named = (
        ("selection", ev["selection"]),
        ("holdout all origins", views["all_origins"]["by_item_group"]),
        ("issued after selection", views["issued_after_selection"]["by_item_group"]),
        ("replay origin", views["replay_origin"]["by_item_group"]),
    )
    for g in ev["selection"]:
        lines += [f"### {g}", "", *header]
        for band in ev["horizon_bands"]:
            for label, data in named:
                cell = data[g][band]
                lines.append(
                    f"| {label} | {band} | {cell['selected_model'] or '—'} | {_comparison(cell)} "
                    f"| {_yes(cell['selected_strictly_lower_on_common'])} "
                    f"| {cell['common']['distinct_target_dates']} "
                    f"| {cell['candidate_own']['n']} |"
                )
        lines += [
            "",
            "Band reasons: "
            + "; ".join(
                f"{b}: {', '.join(r) or 'none beyond standing'}" for b, r in reasons[g].items()
            ),
            "",
        ]
    lines += [
        "## Candidate against each fixed baseline, all bands together (same rows)",
        "",
        "`replay_origin` is the whole 52-week frame issued one year earlier.",
        "",
        "| view | item unit | n (regions) | max h | candidate MAE / WAPE% | persist MAE / WAPE% "
        "| seas52w MAE / WAPE% |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, view in views.items():
        for g, t in view["totals_by_item_group"].items():
            lines.append(
                f"| {name} | {g} | {t['n']} ({t['regions']}) | {t['max_horizon_days'] or '—'} | "
                f"{_pct(t['candidate'])} | {_pct(t[PERSISTENCE.name])} | {_pct(t[SEASONAL.name])} |"
            )
    states = (SCORED, NO_CANDIDATE, TARGET_MISSING, TARGET_NO_ROW, TARGET_NOT_YET)
    lines += [
        "",
        "Replay slot states per combination (52 each): " + ", ".join(states) + ".",
        "",
        "| combination | " + " | ".join(states) + " |",
        "| --- |" + " --- |" * len(states),
    ]
    for label, t in views["replay_origin"]["trajectories"].items():
        lines.append(
            f"| {label} | " + " | ".join(str(t["states"].get(s, 0)) for s in states) + " |"
        )
    lines += [
        "",
        "## Holdout (all origins) per region combination",
        "",
        "Cells: common n: candidate-selected model WAPE% / other model WAPE%.",
        "",
        "| combination | " + " | ".join(ev["horizon_bands"]) + " |",
        "| --- |" + " --- |" * len(ev["horizon_bands"]),
    ]
    for label, bands in views["all_origins"]["by_series"].items():
        cells = []
        for cell in bands.values():
            com, selected = cell["common"], cell["selected_model"]
            if not com["n"] or selected is None:
                cells.append(f"{com['n']}: —")
                continue
            (other,) = (m for m in MODELS if m != selected)
            cells.append(
                f"{com['n']}: {com[selected]['wape']['ratio'] * 100:.2f} / "
                f"{com[other]['wape']['ratio'] * 100:.2f}"
            )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    shown = [c for c in artifact["candidate_series"] if c["scope"] in fa.PRODUCING_SCOPES]
    lines += [
        "",
        "## Candidate values (NOT ACCEPTED), KRW per unit",
        "",
        "Supported and conditional policy scopes only; held and ineligible series have no value. "
        "`P` persistence, `S` seasonal naive: the model selected for that band.",
        "",
        "| week | target date | h | "
        + " | ".join(f"{c['product_code']}/{c['source_region_code']} {c['unit']}" for c in shown)
        + " |",
        "| --- | --- | --- |" + " --- |" * len(shown),
    ]
    mark = {PERSISTENCE.name: "P", SEASONAL.name: "S", None: ""}
    for i, h in enumerate(wy.WEEKLY_HORIZONS):
        cells = []
        for c in shown:
            slot = c["weekly_slots"][i]
            value = slot["candidate_value"]
            cells.append("—" if value is None else f"{value} {mark[slot['candidate_model']]}")
        target = date.fromisoformat(artifact["base_date"]) + timedelta(days=h)
        lines.append(f"| {i + 1} | {target.isoformat()} | {h} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
