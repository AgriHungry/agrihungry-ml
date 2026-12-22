"""Freeze a MARKET-only experimental snapshot from a validated, completed collector run.

Offline only: no network, no credentials, no dotenv. Inputs are the run directory
(``run.json``, ``catalog.json``, ``checkpoint.json``, raw artifacts) and the run's derived
``rows.csv``/``observations.csv``/``quarantine.csv``/``sample_metadata.json``. Before anything
is written, the run must be complete, every raw artifact must match its checkpoint SHA-256,
and the derived CSVs regenerated in memory with the current normalizer must equal both the
files on disk and the checksums recorded in ``sample_metadata.json``.

Outputs (``out_dir``, written once):

- ``market_rows.csv``: every MARKET row inside its request fragment (``rows.csv`` columns),
  including null/``-`` prices with ``price_status`` and ``disposition`` (never 0), except
  ``QUARANTINE_NONPOSITIVE_PRICE`` rows (the BE loader refuses a whole snapshot over them).
- ``market_observations.csv``: only the valid MARKET observations (``observations.csv``
  columns).
- ``manifest.json``: source/run/catalog/implementation identities, upstream hashes, counts,
  series identities, rules and output checksums.

Excluded on purpose: ``평균`` (SOURCE_AVERAGE), ``평년`` (SOURCE_NORMAL_YEAR), unclassified rows
and rows outside the request fragment. They stay in the upstream files. Nothing is imputed,
merged across markets, averaged or turned into a regional price.

The snapshot is immutable. Re-running on the same inputs and code leaves every byte as it is
(``UNCHANGED``). Anything else (different upstream, different code, foreign or edited files)
is refused with ``SNAPSHOT_CONFLICT``. The creation revision in ``provenance`` is the only
field allowed to differ on such a re-run, and it is never rewritten.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.collection import kamis_collector as kc
from agrihungry_ml.collection.kamis_catalog import canonical_sha256
from agrihungry_ml.preprocessing import kamis_quality as kq

SNAPSHOT_SCHEMA = 1
ROWS_FILE = "market_rows.csv"
OBSERVATIONS_FILE = "market_observations.csv"
MANIFEST_FILE = "manifest.json"
SNAPSHOT_FILES = (ROWS_FILE, OBSERVATIONS_FILE, MANIFEST_FILE)
UPSTREAM_PROCESSED = ("rows.csv", "observations.csv", "quarantine.csv")

RULES = {
    "market_rows": "rows.csv rows with row_type == MARKET and date_status == VALID (date inside "
    "the request fragment); every such row is kept with its disposition, except "
    "QUARANTINE_NONPOSITIVE_PRICE",
    "market_observations": "observations.csv rows with row_type == MARKET (identical "
    "duplicates already collapsed upstream with source_row_count)",
    "null_prices": "null/empty/'-' prices stay in market_rows.csv with price_status and "
    "disposition NULL_PRICE and an empty price_krw; never 0, never in market_observations.csv",
    "excluded": "SOURCE_AVERAGE (평균), SOURCE_NORMAL_YEAR (평년), OTHER and rows outside the "
    "request fragment (QUARANTINE_OUT_OF_REQUEST_RANGE) and zero/negative-price MARKET rows "
    "(QUARANTINE_NONPOSITIVE_PRICE) stay only in the upstream files",
    "market_code": "official table mapping by region + market name only; otherwise empty "
    "market_code with market_code_status UNKNOWN (never inferred, never merged)",
    "not_done": "no gap filling, imputation, outlier removal, market merging, averaging, "
    "regional price, 평년 as observed history, train/test split or model fitting",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _module_hashes() -> dict[str, str]:
    """LF-normalized SHA-256 of the exporter and of every module that decides its bytes."""
    out = {}
    for path in (Path(__file__), *kq.IMPLEMENTATION_MODULES):
        out[path.name] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(sorted(out.items()))


def _load_validated(
    run_dir: Path, processed_dir: Path
) -> tuple[kc.Run, kq.Inputs, list[dict[str, str]], kq.Derived, dict[str, Any]]:
    spec = kc.spec_from_run_dir(run_dir)
    run = kc.open_run(run_dir, spec, create=False, clock=kc.SystemClock())
    if run is None:
        raise kc.CollectError("RUN_MANIFEST_MISSING")
    if any(run.state_counts()[s] for s in kc.STATES if s not in kc.DONE_STATES):
        raise kc.CollectError("RUN_NOT_COMPLETE")
    inputs = kq.load_inputs(run)  # re-checks every raw artifact SHA-256
    derived = kq.derive(inputs)

    try:
        meta = json.loads((processed_dir / "sample_metadata.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise kc.CollectError("UPSTREAM_METADATA_MISSING") from None
    except (OSError, ValueError):
        raise kc.CollectError("UPSTREAM_METADATA_CORRUPT") from None
    if not isinstance(meta, dict) or (
        meta.get("normalize_schema") != kq.NORMALIZE_SCHEMA
        or meta.get("run_fingerprint") != run.fingerprint
        or meta.get("inputs") != inputs.artifacts
        or not isinstance(meta.get("outputs"), dict)
    ):
        raise kc.CollectError("UPSTREAM_METADATA_MISMATCH")

    rows = [kq.row_dict(r, d) for r, d in zip(inputs.rows, derived.dispositions, strict=True)]
    regenerated = {
        "rows.csv": kq._csv_text(kq.ROW_COLUMNS, rows),
        "observations.csv": kq._csv_text(kq.OBSERVATION_COLUMNS, derived.observations),
        "quarantine.csv": kq._csv_text(
            kq.ROW_COLUMNS, [r for r in rows if r["disposition"].startswith("QUARANTINE_")]
        ),
    }
    recorded = meta["outputs"]
    for name in UPSTREAM_PROCESSED:
        path = processed_dir / name
        digest = _sha(regenerated[name])
        if not path.is_file() or kc.sha256_file(path) != digest:
            raise kc.CollectError("UPSTREAM_OUTPUT_MISSING_OR_CHANGED")
        if recorded.get(f"processed/{name}") != digest:
            raise kc.CollectError("UPSTREAM_OUTPUT_MISMATCH")
    return run, inputs, rows, derived, meta


def _series(market_rows: list[dict[str, str]], obs: list[dict[str, str]]) -> list[dict[str, Any]]:
    ident = ("item_key", "country_code", "category_code", "item_code", "kind_code", "rank_code",
             "convert_kg_yn", "unit", "county_name", "market_name", "market_code",
             "market_code_status")  # fmt: skip
    from_row = ("item_key", "request_country_code", "request_category_code",
                "request_item_code", "request_kind_code", "request_rank_code",
                "request_convert_kg_yn", "unit", "src_countyname", "src_marketname",
                "market_code", "market_code_status")  # fmt: skip
    rows_by: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for r in market_rows:
        rows_by[tuple(r[c] for c in from_row)][r["disposition"]] += 1
    dates_by: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for o in obs:
        dates_by[tuple(o[c] for c in ident)].append(o["obs_date"])
    out = []
    for key in sorted(set(rows_by) | set(dates_by)):
        dates = sorted(dates_by.get(key, []))
        out.append(
            {
                **dict(zip(ident, key, strict=True)),
                "in_range_rows": sum(rows_by[key].values()),
                "rows_by_disposition": dict(sorted(rows_by[key].items())),
                "valid_observations": len(dates),
                "first_valid_date": dates[0] if dates else None,
                "last_valid_date": dates[-1] if dates else None,
            }
        )
    return out


def render(
    run_dir: Path, processed_dir: Path, snapshot_id: str
) -> tuple[dict[str, str], dict[str, Any]]:
    """Validate the inputs; return the CSV texts and the manifest object (nothing written)."""
    run, inputs, all_rows, derived, meta = _load_validated(run_dir, processed_dir)
    market_rows = [
        r
        for r in all_rows
        if r["row_type"] == kq.MARKET
        and r["date_status"] == "VALID"
        and r["disposition"] != "QUARANTINE_NONPOSITIVE_PRICE"
    ]
    market_obs = [o for o in derived.observations if o["row_type"] == kq.MARKET]
    texts = {
        ROWS_FILE: kq._csv_text(kq.ROW_COLUMNS, market_rows),
        OBSERVATIONS_FILE: kq._csv_text(kq.OBSERVATION_COLUMNS, market_obs),
    }
    by_type_disp: dict[str, Counter[str]] = defaultdict(Counter)
    for r in all_rows:
        by_type_disp[r["row_type"]][r["disposition"]] += 1
    m = run.manifest
    processed_hashes = {
        n: kc.sha256_file(processed_dir / n) for n in (*UPSTREAM_PROCESSED, "sample_metadata.json")
    }
    manifest = {
        "snapshot_schema": SNAPSHOT_SCHEMA,
        "snapshot_id": snapshot_id,
        "purpose": "Experimental MARKET-only sample frozen from one completed KAMIS run. Not a "
        "final supported catalog, not a regional daily price, not model-ready features.",
        "source": m["source"],
        "fixed_params": m["fixed_params"],
        "run": {
            "run_id": m["run_id"],
            "run_fingerprint": run.fingerprint,
            "plan": m["plan"],
            "period": m["period"],
            "filters": m["filters"],
            "created_at": m["created_at"],
            "collection_code": m.get("code"),
            "state_counts": run.state_counts(),
        },
        "catalog": m["catalog"],
        "upstream": {
            "run_dir_files_sha256": {
                n: kc.sha256_file(run_dir / n)
                for n in ("run.json", "catalog.json", "checkpoint.json")
            },
            "processed_files_sha256": processed_hashes,
            "normalization_implementation": meta.get("implementation"),
            "raw_artifacts": inputs.artifacts,
            "raw_artifacts_fingerprint": canonical_sha256(inputs.artifacts),
        },
        "implementation": {
            "package_version": __version__,
            "snapshot_schema": SNAPSHOT_SCHEMA,
            "normalize_schema": kq.NORMALIZE_SCHEMA,
            "modules_sha256": _module_hashes(),
        },
        "rules": RULES,
        "counts": {
            "source_rows": len(all_rows),
            "source_rows_by_row_type_and_disposition": {
                k: dict(sorted(v.items())) for k, v in sorted(by_type_disp.items())
            },
            "market_rows": len(market_rows),
            "market_rows_by_disposition": dict(
                sorted(Counter(r["disposition"] for r in market_rows).items())
            ),
            "market_rows_by_price_status": dict(
                sorted(Counter(r["price_status"] for r in market_rows).items())
            ),
            "market_rows_by_market_code_status": dict(
                sorted(Counter(r["market_code_status"] for r in market_rows).items())
            ),
            "market_observations": len(market_obs),
            "excluded_rows": {
                "SOURCE_AVERAGE": sum(by_type_disp[kq.SOURCE_AVERAGE].values()),
                "SOURCE_NORMAL_YEAR": sum(by_type_disp[kq.SOURCE_NORMAL_YEAR].values()),
                "OTHER": sum(by_type_disp[kq.OTHER].values()),
                "MARKET_OUTSIDE_REQUEST_RANGE": sum(
                    1
                    for r in all_rows
                    if r["row_type"] == kq.MARKET and r["date_status"] != "VALID"
                ),
                "MARKET_NONPOSITIVE_PRICE": by_type_disp[kq.MARKET]["QUARANTINE_NONPOSITIVE_PRICE"],
            },
        },
        "series": _series(market_rows, market_obs),
        "outputs_sha256": {n: _sha(t) for n, t in sorted(texts.items())},
        "provenance": {"created_by_source": kc.git_info()},
    }
    return texts, manifest


def _expected_manifest(existing: bytes, manifest: dict[str, Any]) -> bytes:
    """New manifest bytes, keeping the creation provenance of an existing manifest."""
    try:
        old = json.loads(existing.decode("utf-8"))
    except ValueError:
        return _dump(manifest).encode("utf-8")
    if isinstance(old, dict) and "provenance" in old:
        manifest = {**manifest, "provenance": old["provenance"]}
    return _dump(manifest).encode("utf-8")


def freeze(run_dir: Path, processed_dir: Path, out_dir: Path) -> tuple[str, dict[str, str]]:
    """Write the snapshot once. Returns (``CREATED`` | ``UNCHANGED``, ``{file: sha256}``)."""
    texts, manifest = render(run_dir, processed_dir, out_dir.name)
    texts[MANIFEST_FILE] = _dump(manifest)
    if out_dir.exists():
        if not out_dir.is_dir():
            raise kc.CollectError("SNAPSHOT_CONFLICT")
        present = {p.name for p in out_dir.iterdir()}
        if present - set(SNAPSHOT_FILES) or any(not (out_dir / n).is_file() for n in present):
            raise kc.CollectError("SNAPSHOT_CONFLICT")
        for name in present:
            current = (out_dir / name).read_bytes()
            expected = (
                _expected_manifest(current, manifest)
                if name == MANIFEST_FILE
                else texts[name].encode("utf-8")
            )
            if current != expected:
                raise kc.CollectError("SNAPSHOT_CONFLICT")
        if present == set(SNAPSHOT_FILES):
            return "UNCHANGED", {n: kc.sha256_file(out_dir / n) for n in SNAPSHOT_FILES}
    else:
        out_dir.mkdir(parents=True)
    # Data files first, manifest last: a manifest means the snapshot is complete. An interrupted
    # write leaves only files whose bytes were already checked above.
    for name in SNAPSHOT_FILES:
        if not (out_dir / name).exists():
            kc.write_atomic(out_dir / name, texts[name])
    return "CREATED", {n: kc.sha256_file(out_dir / n) for n in SNAPSHOT_FILES}
