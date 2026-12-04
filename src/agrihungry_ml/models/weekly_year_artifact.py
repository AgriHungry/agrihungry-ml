"""Offline 52-week (one year) forecast frame for one ``base_date`` (SCRUM-70).

The frame lists every weekly target date ``base_date + 7 .. base_date + 364`` for every series,
but it **is not a validated one-year forecast**:

* a value exists only where the offline short-horizon artifact (:mod:`forecast_artifact`) has
  one, i.e. at the weekly horizons the provisional SCRUM-44 policy accepts (7, 14, 28). No
  value is computed here and nothing is carried forward past h=28;
* every other slot is ``null`` with a reason, and interval bounds are always ``null``;
* the weekly post-hoc evaluation (:mod:`long_horizon`) is attached as a **separate** record of
  limits. It scores forecasts issued from many different origins and never turns a horizon
  into an accepted one.

Not a service batch: no ``modelVersion``, ``batch_key``, ``generatedAt``, interval value,
numeric item/region ID or database write.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models import forecast_artifact as fa
from agrihungry_ml.models import long_horizon as lh
from agrihungry_ml.models.backtest import DEFAULT_HORIZONS, SnapshotError, sha256_file
from agrihungry_ml.models.baselines import Persistence

ARTIFACT_SCHEMA = 1
ARTIFACT_ID = "scrum70-offline-weekly-year-v1"

WEEK_COUNT = 52
WEEKLY_HORIZONS: tuple[int, ...] = tuple(7 * week for week in range(1, WEEK_COUNT + 1))
ACCEPTED_WEEKLY_HORIZONS: tuple[int, ...] = tuple(
    h for h in WEEKLY_HORIZONS if h in DEFAULT_HORIZONS
)

# Slot reason when the series itself could produce values but this horizon is not accepted.
# A series without any value repeats its own internal reason in every slot instead.
REASON_HORIZON = "HORIZON_NOT_ACCEPTED"

HAS_VALUES = "HAS_VALUES"
NO_VALUES = "NO_VALUES"

# User-adopted working rule (2026-12-03): show a result only while its base date is at most this
# many days before the service date. It is recorded here; nothing in ML enforces it, and it is
# a different rule from the input age limit at the information cutoff.
DISPLAY_MAX_BASE_AGE_DAYS = 7

SERVICE_BLOCKERS = (
    *fa.SERVICE_BLOCKERS,
    "HORIZONS_OVER_28_DAYS_NOT_ACCEPTED",
    "WEEKLY_TARGET_DATE_RULE_UNDECIDED",
)

# Files that determine a slot value, and the further files that determine the rest.
PREDICTION_SOURCE_FILES = fa.SOURCE_FILES
SOURCE_FILES = (
    *PREDICTION_SOURCE_FILES,
    "models/long_horizon.py",
    "models/validation_coverage.py",
    "models/weekly_year_artifact.py",
)


def _reproduction_id(source_sha256: dict[str, str]) -> str:
    """Identifies the producing model code and parameters. It is not a ``modelVersion``."""
    model = Persistence()
    text = "".join(f"{name}={source_sha256[name]}\n" for name in PREDICTION_SOURCE_FILES)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"offline-{model.name}-age{model.max_age_days}-{digest}"


def _weekly_series(series: dict[str, Any], base_date: date) -> dict[str, Any]:
    values = {p["horizon_days"]: p["predicted_price"] for p in series["predictions"]}
    series_reason = series["internal_no_result_reason"]
    slots = []
    for week, horizon in enumerate(WEEKLY_HORIZONS, start=1):
        value = values.get(horizon)
        slots.append(
            {
                "week": week,
                "target_date": (base_date + timedelta(days=horizon)).isoformat(),
                "horizon_days": horizon,
                "predicted_price": value,
                "lower_bound": None,
                "upper_bound": None,
                "no_value_reason": None if value is not None else series_reason or REASON_HORIZON,
            }
        )
    dropped = ("predictions", "internal_no_result_reason")
    return {
        **{k: v for k, v in series.items() if k not in dropped},
        "series_no_result_reason": series_reason,
        "slots_with_value": sum(1 for s in slots if s["predicted_price"] is not None),
        "weekly_slots": slots,
    }


def _items(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per item identity + unit and scope: which regions have values for this base date."""
    fields = fa.IDENTITY_FIELDS[:-1]
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for s in series:
        grouped.setdefault((*(s[f] for f in fields), s["scope"]), []).append(s)
    return [
        {
            **dict(zip((*fields, "scope"), key, strict=True)),
            "regions_with_values": [
                s["source_region_code"] for s in members if s["slots_with_value"]
            ],
            "regions_without_values": {
                s["source_region_code"]: s["series_no_result_reason"]
                for s in members
                if not s["slots_with_value"]
            },
        }
        for key, members in sorted(grouped.items())
    ]


def _post_hoc(evaluation: dict[str, Any], cutoff: date, last_source: str | None) -> dict[str, Any]:
    (run,) = evaluation["runs"]
    by_group: dict[str, list[dict[str, Any]]] = {}
    for group, by_horizon in run["by_horizon"].items():
        rows = []
        for horizon in WEEKLY_HORIZONS:
            common = by_horizon[str(horizon)]["common"]
            persistence = common["models"][Persistence().name]
            rows.append(
                {
                    "horizon_days": horizon,
                    "common_n": common["n"],
                    "regions": common["regions"],
                    "persistence_mae_krw": persistence["mae_krw"],
                    "persistence_wape_ratio": persistence["wape_common"]["ratio"],
                    "null_reason": persistence["wape_common"]["null_reason"],
                }
            )
        by_group[group] = rows
    test_start, test_end = run["test_window"]
    return {
        "role": "SEPARATE_RECORD_OF_LIMITS_NOT_ACCEPTANCE",
        "experiment_id": evaluation["experiment_id"],
        "document": "docs/scrum69-model-selection.md section 7",
        "meaning": "each target scored from its own origin (target - h); not a score of this "
        "base date's frame",
        "cohort": "rows where persistence and seasonal naive both forecast, pooled over regions",
        "lag_days": run["lag_days"],
        "test_window": [test_start, test_end],
        "uses_targets_after_information_cutoff": last_source is not None
        and cutoff < date.fromisoformat(min(test_end, last_source)),
        "leakage_checks_ok": run["leakage_checks"]["ok"],
        "by_item_group": by_group,
    }


def build_year_artifact(snapshot_dir: Path, *, base_date: date, lag: int) -> dict[str, Any]:
    """Deterministic weekly frame for one ``base_date``; reads the snapshot, never modifies it."""
    short = fa.build_artifact(snapshot_dir, base_date=base_date, lag=lag)
    evaluation = lh.run_experiment(snapshot_dir, horizons=WEEKLY_HORIZONS, lags=(lag,))
    if evaluation["input"]["file_sha256"] != short["input"]["file_sha256"]:
        raise SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")

    series = [_weekly_series(s, base_date) for s in short["series"]]
    slots = [slot for s in series for slot in s["weekly_slots"]]
    valued = sum(1 for slot in slots if slot["predicted_price"] is not None)
    package_dir = Path(__file__).resolve().parents[1]
    source_sha256 = {name: sha256_file(package_dir / name) for name in SOURCE_FILES}
    return {
        "artifact_schema": ARTIFACT_SCHEMA,
        "artifact_id": ARTIFACT_ID,
        "status": short["status"],
        "result_status": HAS_VALUES if valued else NO_VALUES,
        "base_date": short["base_date"],
        "availability_lag_days": lag,
        "information_cutoff": short["information_cutoff"],
        "generated_at": None,
        "interval": None,
        "weekly_grid": {
            "anchor": "base_date + 7 * week, calendar days",
            "date_rule_status": "UNDECIDED_D21_D22",
            "week_count": WEEK_COUNT,
            "first_target_date": (base_date + timedelta(days=WEEKLY_HORIZONS[0])).isoformat(),
            "last_target_date": (base_date + timedelta(days=WEEKLY_HORIZONS[-1])).isoformat(),
        },
        "model": {
            **short["model"],
            "offline_reproduction_id": _reproduction_id(source_sha256),
        },
        "horizon_support": {
            "accepted_horizons_days": list(DEFAULT_HORIZONS),
            "accepted_in_weekly_grid_days": list(ACCEPTED_WEEKLY_HORIZONS),
            "weekly_horizons_without_acceptance": WEEK_COUNT - len(ACCEPTED_WEEKLY_HORIZONS),
            "basis": "short-horizon holdout, docs/scrum69-model-selection.md sections 3-5; "
            "acceptance is provisional",
        },
        "one_year_forecast": {
            "status": "UNMET",
            "frame_horizon_days": WEEKLY_HORIZONS[-1],
            "max_accepted_horizon_days": max(DEFAULT_HORIZONS),
            "last_target_date_that_can_hold_a_value": (
                base_date + timedelta(days=ACCEPTED_WEEKLY_HORIZONS[-1])
            ).isoformat(),
        },
        "prediction_bounds": {"status": "NOT_VALIDATED"},
        "display_freshness": {
            "rule_status": "USER_ADOPTED_WORKING_RULE_NOT_ENFORCED_HERE",
            "max_base_date_age_days_at_service_date": DISPLAY_MAX_BASE_AGE_DAYS,
            "last_displayable_service_date": (
                base_date + timedelta(days=DISPLAY_MAX_BASE_AGE_DAYS)
            ).isoformat(),
        },
        "policy": short["policy"],
        "input": short["input"],
        "code": {"package_version": __version__, "source_sha256": source_sha256},
        "service_blockers": list(SERVICE_BLOCKERS),
        "empty_result_meaning": short["empty_result_meaning"],
        "summary": {
            "series": len(series),
            "series_with_values": sum(1 for s in series if s["slots_with_value"]),
            "slots": len(slots),
            "slots_with_value": valued,
            "slots_without_value_by_reason": dict(
                sorted(Counter(s["no_value_reason"] for s in slots if s["no_value_reason"]).items())
            ),
        },
        "items": _items(series),
        "series": series,
        "post_hoc_evidence": _post_hoc(
            evaluation,
            date.fromisoformat(short["information_cutoff"]),
            short["input"]["last_source_date"],
        ),
    }


def render_markdown(artifact: dict[str, Any]) -> str:
    inp = artifact["input"]
    model = artifact["model"]
    grid = artifact["weekly_grid"]
    summary = artifact["summary"]
    shown = artifact["horizon_support"]["accepted_in_weekly_grid_days"]
    evidence = artifact["post_hoc_evidence"]
    base = date.fromisoformat(artifact["base_date"])
    lines = [
        f"# {artifact['artifact_id']} — {artifact['status']}",
        "",
        f"baseDate {artifact['base_date']}, lag {artifact['availability_lag_days']}, "
        f"information cutoff {artifact['information_cutoff']}. {artifact['result_status']}.",
        "",
        f"Model {model['name']}; modelVersion null ({model['model_version_status']}); offline "
        f"reproduction id `{model['offline_reproduction_id']}` (not a modelVersion). generatedAt "
        "and interval null. lowerBound/upperBound null (no validated interval).",
        "",
        f"Snapshot `{inp['snapshot_id']}`, last source date {inp['last_source_date']}. Rule "
        f"`{inp['region_rule_version']}`. Policy `{artifact['policy']['document']}` "
        f"({artifact['policy']['status']}).",
        "",
        f"**One-year forecast: {artifact['one_year_forecast']['status']}.** The frame has "
        f"{grid['week_count']} weekly target dates {grid['first_target_date']} – "
        f"{grid['last_target_date']} (date rule {grid['date_rule_status']}), but only h "
        f"{', '.join(map(str, shown))} can hold a value. Every other slot is null; nothing is "
        "extended past h=28.",
        "",
        f"Series {summary['series']}, with values {summary['series_with_values']}; slots "
        f"{summary['slots']}, with value {summary['slots_with_value']}, without "
        f"{summary['slots_without_value_by_reason']}.",
        "",
        f"An empty series means {artifact['empty_result_meaning']}.",
        "",
        "Display rule (user-adopted, not enforced by this file): not to be shown after service "
        f"date {artifact['display_freshness']['last_displayable_service_date']}.",
        "",
        "## Series",
        "",
        "Prices are KRW per unit. Only the weekly horizons that can hold a value are columns; "
        "the JSON lists all slots.",
        "",
    ]
    headers = [f"{(base + timedelta(days=h)).isoformat()} (h{h})" for h in shown]
    lines += [
        "| category-product-variety / grade / unit | region | scope | last observed (age) | "
        + " | ".join(headers)
        + " | slots with value | series reason |",
        "| --- | --- | --- | --- |" + " --- |" * (len(shown) + 2),
    ]
    for s in artifact["series"]:
        points = {p["horizon_days"]: p["predicted_price"] for p in s["weekly_slots"]}
        last = s["last_valid_observed_date"]
        observed = "—" if last is None else f"{last} ({s['age_days_at_cutoff']})"
        lines.append(
            f"| {s['category_code']}-{s['product_code']}-{s['variety_code']} / "
            f"{s['grade_code']} / {s['unit']} | {s['source_region_code']} | {s['scope']} | "
            f"{observed} | "
            + " | ".join("—" if points[h] is None else str(points[h]) for h in shown)
            + f" | {s['slots_with_value']}/{len(s['weekly_slots'])} | "
            f"{s['series_no_result_reason'] or '—'} |"
        )
    groups = list(evidence["by_item_group"])
    lines += [
        "",
        "## Separate post-hoc record (does not accept any horizon)",
        "",
        f"{evidence['experiment_id']}, targets {evidence['test_window'][0]} – "
        f"{evidence['test_window'][1]}, lag {evidence['lag_days']}; {evidence['meaning']}. "
        f"Leakage checks ok: {evidence['leakage_checks_ok']}. Uses targets after this "
        f"artifact's cutoff: {evidence['uses_targets_after_information_cutoff']}.",
        "",
        "Cells: common n: persistence MAE in KRW per item unit (never pooled across units).",
        "",
        "| h | accepted | " + " | ".join(groups) + " |",
        "| --- | --- |" + " --- |" * len(groups),
    ]
    for i, horizon in enumerate(WEEKLY_HORIZONS):
        cells = []
        for g in groups:
            row = evidence["by_item_group"][g][i]
            mae = row["persistence_mae_krw"]
            cells.append(f"{row['common_n']}: {'—' if mae is None else mae}")
        accepted = "yes" if horizon in shown else "no"
        lines.append(f"| {horizon} | {accepted} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
