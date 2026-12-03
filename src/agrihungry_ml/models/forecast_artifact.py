"""Offline ``baseDate`` / ``targetDate`` forecast artifact from a frozen MARKET snapshot (SCRUM-70).

Applies the persistence baseline under the **provisional** SCRUM-44 acceptance policy
(``docs/scrum44-selection-policy.md``). The scope table below is copied from that policy, not
decided here; change the policy first.

This is not a service prediction batch: there is no ``modelVersion``, ``batch_key``,
``generatedAt``, interval value, numeric item/region ID or database write, because those rules
are undecided or unimplemented. Only validated horizons (``DEFAULT_HORIZONS``) are produced;
there is deliberately no option to extend them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models.backtest import (
    DEFAULT_HORIZONS,
    SnapshotError,
    load_snapshot,
    sha256_file,
    snapshot_hashes,
)
from agrihungry_ml.models.baselines import Persistence, SeriesHistory
from agrihungry_ml.preprocessing.region_daily import (
    RULE_VERSION,
    AggregationError,
    DailyAggregate,
    aggregate,
)

ARTIFACT_SCHEMA = 1
ARTIFACT_ID = "scrum70-offline-forecast-v1"
STATUS = "OFFLINE_PROVISIONAL_NOT_FOR_SERVICE"
POLICY_DOCUMENT = "docs/scrum44-selection-policy.md"

SUPPORTED = "SUPPORTED"
CONDITIONAL = "CONDITIONAL"
HELD = "HELD"
NOT_ELIGIBLE = "NOT_ELIGIBLE"
PRODUCING_SCOPES = (SUPPORTED, CONDITIONAL)

# Policy sections 1 and 2.1: (category, product, variety, grade, unit) -> scope, per region.
POLICY_REGIONS = ("3211", "3214", "3311", "3511", "3711")
POLICY_ITEMS = (
    (("200", "245", "00", "04", "1kg"), SUPPORTED),  # onion
    (("400", "411", "05", "04", "10개"), CONDITIONAL),  # Fuji apple
    (("200", "211", "03", "04", "1포기"), HELD),  # autumn cabbage
    (("200", "231", "03", "04", "1개"), HELD),  # autumn radish
)
IDENTITY_FIELDS = (
    "category_code",
    "product_code",
    "variety_code",
    "grade_code",
    "unit",
    "source_region_code",
)

# Internal notes only. The public contract has no failure reason code.
REASON_HELD = "SCOPE_HELD"
REASON_NOT_ELIGIBLE = "SCOPE_NOT_ELIGIBLE"
REASON_NO_OBSERVATION = "NO_OBSERVATION_BY_CUTOFF"
REASON_STALE = "LAST_OBSERVATION_OLDER_THAN_LIMIT"

SERVICE_BLOCKERS = (
    "MODEL_VERSION_RULE_UNDECIDED",
    "BATCH_KEY_FORMAT_UNDECIDED",
    "PREDICTION_INTERVAL_VALUES_UNDECIDED",
    "SERVICE_CALC_RULE_VERSION_UNDECIDED",
    "NUMERIC_ITEM_AND_REGION_ID_MAPPING_NOT_CONFIRMED",
    "NO_DATABASE_LOADER",
)

# Files whose bytes determine the artifact (a reproduction fingerprint, not a model version).
SOURCE_FILES = (
    "models/backtest.py",
    "models/baselines.py",
    "models/forecast_artifact.py",
    "preprocessing/region_daily.py",
)


def _scope_table() -> dict[tuple[str, ...], str]:
    return {(*item, region): scope for item, scope in POLICY_ITEMS for region in POLICY_REGIONS}


def _series_result(
    identity: tuple[str, ...],
    scope: str,
    aggregates: Sequence[DailyAggregate],
    base_date: date,
    cutoff: date,
) -> dict[str, Any]:
    model = Persistence()
    view = SeriesHistory(aggregates).until(cutoff)
    last = view.last()
    predictions: list[dict[str, Any]] = []
    if scope in PRODUCING_SCOPES:
        for h in DEFAULT_HORIZONS:
            target = base_date + timedelta(days=h)
            value = model.predict(view, target)
            if value is not None:
                predictions.append(
                    {
                        "target_date": target.isoformat(),
                        "horizon_days": h,
                        "predicted_price": value,
                        "lower_bound": None,
                        "upper_bound": None,
                    }
                )
    if predictions:
        reason = None
    elif scope == HELD:
        reason = REASON_HELD
    elif scope == NOT_ELIGIBLE:
        reason = REASON_NOT_ELIGIBLE
    elif last is None:
        reason = REASON_NO_OBSERVATION
    else:
        reason = REASON_STALE
    return {
        **dict(zip(IDENTITY_FIELDS, identity, strict=True)),
        "item_key": aggregates[0].key.item_key if aggregates else None,
        "scope": scope,
        "last_valid_observed_date": None if last is None else last[0].isoformat(),
        "age_days_at_cutoff": None if last is None else (cutoff - last[0]).days,
        "last_valid_market_count": None if last is None else len(last[2]),
        "internal_no_result_reason": reason,
        "predictions": predictions,
    }


def build_artifact(snapshot_dir: Path, *, base_date: date, lag: int) -> dict[str, Any]:
    """Deterministic artifact for one ``base_date``; reads the snapshot, never modifies it.

    Only observations on or before ``base_date - lag`` can reach a prediction. Every policy
    combination and every other series in the snapshot gets one entry, with or without points.
    """
    if lag < 1:
        raise ValueError("LAG_MUST_BE_POSITIVE")
    snap = load_snapshot(snapshot_dir)
    series = aggregate(snap.rows)
    cutoff = base_date - timedelta(days=lag)

    observed: dict[tuple[str, ...], list[DailyAggregate]] = {}
    for key, aggs in series.items():
        identity = (
            key.category_code,
            key.item_code,
            key.kind_code,
            key.rank_code,
            key.unit,
            key.country_code,
        )
        if identity in observed:
            raise AggregationError("DUPLICATE_SERIES_IDENTITY:" + key.label())
        observed[identity] = aggs
    scopes = _scope_table()
    results = [
        _series_result(i, scopes.get(i, NOT_ELIGIBLE), observed.get(i, []), base_date, cutoff)
        for i in sorted(scopes.keys() | observed.keys())
    ]
    if snapshot_hashes(snapshot_dir) != snap.file_sha256:
        raise SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")

    last_source = max((a.obs_date for v in series.values() for a in v), default=None)
    package_dir = Path(__file__).resolve().parents[1]
    model = Persistence()
    return {
        "artifact_schema": ARTIFACT_SCHEMA,
        "artifact_id": ARTIFACT_ID,
        "status": STATUS,
        "base_date": base_date.isoformat(),
        "availability_lag_days": lag,
        "information_cutoff": cutoff.isoformat(),
        "generated_at": None,
        "interval": None,
        "model": {
            "name": model.name,
            "model_version": None,
            "model_version_status": "ISSUANCE_RULE_UNDECIDED",
            "max_age_days_at_cutoff": model.max_age_days,
        },
        "validated_horizons_days": list(DEFAULT_HORIZONS),
        "one_year_forecast": {
            "status": "UNMET",
            "max_validated_horizon_days": max(DEFAULT_HORIZONS),
        },
        "policy": {"document": POLICY_DOCUMENT, "status": "PROVISIONAL_NOT_TEAM_APPROVED"},
        "input": {
            "snapshot_id": snap.snapshot_id,
            "file_sha256": snap.file_sha256,
            "region_rule_version": RULE_VERSION,
            "last_source_date": None if last_source is None else last_source.isoformat(),
            "cutoff_days_after_last_source_date": None
            if last_source is None
            else max(0, (cutoff - last_source).days),
        },
        "code": {
            "package_version": __version__,
            "source_sha256": {name: sha256_file(package_dir / name) for name in SOURCE_FILES},
        },
        "service_blockers": list(SERVICE_BLOCKERS),
        "empty_result_meaning": "no result row for this base_date; it does not by itself make "
        "the public API answer available:false, because an older SUCCEEDED batch with results "
        "may still be selected (undecided, policy 3.3)",
        "summary": {
            "series": len(results),
            "series_with_predictions": sum(1 for r in results if r["predictions"]),
            "prediction_points": sum(len(r["predictions"]) for r in results),
            "no_result_reasons": dict(
                sorted(
                    Counter(
                        r["internal_no_result_reason"] for r in results if not r["predictions"]
                    ).items()
                )
            ),
        },
        "series": results,
    }


def render_markdown(artifact: dict[str, Any]) -> str:
    inp = artifact["input"]
    horizons = artifact["validated_horizons_days"]
    summary = artifact["summary"]
    lines = [
        f"# {artifact['artifact_id']} — {artifact['status']}",
        "",
        f"baseDate {artifact['base_date']}, lag {artifact['availability_lag_days']}, "
        f"information cutoff {artifact['information_cutoff']}. "
        f"Model {artifact['model']['name']}; modelVersion null "
        f"({artifact['model']['model_version_status']}). generatedAt and interval null. "
        "lowerBound/upperBound null (no validated interval).",
        "",
        f"Snapshot `{inp['snapshot_id']}`, last source date {inp['last_source_date']}, cutoff "
        f"{inp['cutoff_days_after_last_source_date']} day(s) after it. Rule "
        f"`{inp['region_rule_version']}`. Policy `{artifact['policy']['document']}` "
        f"({artifact['policy']['status']}). 1-year forecast: "
        f"{artifact['one_year_forecast']['status']}.",
        "",
        f"Series {summary['series']}, with predictions {summary['series_with_predictions']}, "
        f"points {summary['prediction_points']}, no result {summary['no_result_reasons']}.",
        "",
        f"An empty series means {artifact['empty_result_meaning']}.",
        "",
        "Prices are KRW per unit. Columns are target dates (horizon in days).",
        "",
    ]
    base = date.fromisoformat(artifact["base_date"])
    headers = [f"{(base + timedelta(days=h)).isoformat()} (h{h})" for h in horizons]
    lines += [
        "| category-product-variety / grade / unit | region | scope | last observed (age) | "
        + " | ".join(headers)
        + " | internal reason |",
        "| --- | --- | --- | --- |" + " --- |" * (len(horizons) + 1),
    ]
    for s in artifact["series"]:
        points = {p["horizon_days"]: p["predicted_price"] for p in s["predictions"]}
        last = s["last_valid_observed_date"]
        observed = "—" if last is None else f"{last} ({s['age_days_at_cutoff']})"
        lines.append(
            f"| {s['category_code']}-{s['product_code']}-{s['variety_code']} / "
            f"{s['grade_code']} / {s['unit']} | {s['source_region_code']} | {s['scope']} | "
            f"{observed} | "
            + " | ".join(str(points[h]) if h in points else "—" for h in horizons)
            + f" | {s['internal_no_result_reason'] or '—'} |"
        )
    return "\n".join(lines) + "\n"
