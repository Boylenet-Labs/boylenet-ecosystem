"""Standalone adapter for sanitized ``bulk-downloader`` (BD) batch workload receipts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from boylenet_ecosystem.contracts import (
    ALLOWED_RECEIPT_STATUSES,
    CapabilityManifest,
    ContractValidationError,
    NormalizedReceipt,
    SideEffectFlags,
    build_power_provenance,
    classify_schema_version,
    make_receipt,
    require_bool_field,
    require_optional_bool_field,
)
from boylenet_ecosystem.opsec import assert_opsec_clean
from boylenet_ecosystem.strict_json import is_exact_int, is_finite_number, strict_loads

BD_CAPABILITY: Final[CapabilityManifest] = CapabilityManifest(
    project_id="bulk-downloader",
    version="0.1.0",
    role="workload_runtime",
    execution_mode="offline_analysis",
    side_effects=SideEffectFlags(),
    consumes_schemas=(),
    produces_schemas=("boylenet.bd.workload.v1", "boylenet.ecosystem.receipt.v1"),
    power_meter_sources=("rapl_pkg", "external_wall_meter"),
    legacy_adapted=False,
    source_schema="boylenet.bd.workload.v1",
    notes="Sanitized bulk-downloader batch receipt adapter; zero Hub/BD_PERSIST coupling.",
)


def _decode(raw: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        parsed = strict_loads(raw)
        if not isinstance(parsed, Mapping):
            raise ContractValidationError("bd workload receipt root must be an object")
        return parsed
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError("bd workload receipt must be a mapping or strict JSON")


def adapt_bd_workload_receipt(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Adapt current ``boylenet.bd.workload.v1`` or previous ``v0``/unversioned BD receipts."""
    data = _decode(
        raw,
    )
    assert_opsec_clean(data, label="bd_workload_receipt")
    cls = classify_schema_version(data, family_hint="bd.workload")

    if cls.schema_generation == "current_v1":
        workload_id = data.get("workload_id")
        completed = data.get("items_completed")
        failed = data.get("items_failed", 0)
        transferred = data.get("bytes_transferred", 0)
    else:
        workload_id = data.get("workload_id") or data.get("job_id") or data.get("batch_id")
        completed = data.get("items_completed", data.get("completed"))
        failed = data.get("items_failed", data.get("failed", 0))
        transferred = data.get("bytes_transferred", data.get("bytes", 0))

    if not isinstance(workload_id, str) or not workload_id:
        raise ContractValidationError("bd workload receipt requires non-empty workload_id/job_id")
    if not is_exact_int(completed) or completed < 0:
        raise ContractValidationError("bd workload items_completed must be a non-negative integer")
    if not is_exact_int(failed) or failed < 0:
        raise ContractValidationError("bd workload items_failed must be a non-negative integer")
    if not is_exact_int(transferred) or transferred < 0:
        raise ContractValidationError(
            "bd workload bytes_transferred must be a non-negative integer"
        )

    duration_s = data.get("duration_s", 0.0)
    if not is_finite_number(duration_s) or float(duration_s) < 0.0:
        raise ContractValidationError("bd workload duration_s must be non-negative finite number")

    power_entries = []
    if "meter_source" in data:
        meter_source = data["meter_source"]
        if not isinstance(meter_source, str):
            raise ContractValidationError("bd workload meter_source must be a string")
        power_entries.append(
            build_power_provenance(
                meter_source,
                includes_wall_overhead=require_optional_bool_field(
                    data, "includes_wall_overhead", field="bd workload includes_wall_overhead"
                ),
                power_w=data.get("mean_power_w"),
                energy_j=data.get("energy_j"),
                duration_s=float(duration_s),
            )
        )

    if "status" in data:
        raw_status = data["status"]
        if not isinstance(raw_status, str) or raw_status not in ALLOWED_RECEIPT_STATUSES:
            raise ContractValidationError(f"bd workload receipt invalid status: {raw_status!r}")
        status = raw_status
    else:
        status = "ok"

    synthetic = require_bool_field(data, "synthetic", default=False, field="bd workload synthetic")
    raw_ts = data.get("timestamp_utc")
    if raw_ts is not None and not isinstance(raw_ts, str):
        raise ContractValidationError("bd workload timestamp_utc must be a string or null")

    return make_receipt(
        receipt_id=f"bd:{workload_id}",
        producer="bulk-downloader",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status=status,
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=raw_ts,
        metrics={
            "items_completed": int(completed),
            "items_failed": int(failed),
            "bytes_transferred": int(transferred),
            "duration_s": round(float(duration_s), 3),
        },
        power_provenance=tuple(power_entries),
        notes="Normalized BD workload receipt (zero live Hub or BD_PERSIST access).",
    )


def bd_synthetic_fixture() -> dict[str, Any]:
    """Return a clean synthetic ``boylenet.bd.workload.v1`` receipt."""
    return {
        "schema_version": "boylenet.bd.workload.v1",
        "workload_id": "bd-batch-synthetic-01",
        "status": "ok",
        "synthetic": True,
        "timestamp_utc": "2026-12-25T05:00:00Z",
        "items_completed": 120,
        "items_failed": 0,
        "bytes_transferred": 48_000_000,
        "duration_s": 12.5,
        "meter_source": "rapl_pkg",
        "includes_wall_overhead": False,
        "mean_power_w": 22.4,
    }
