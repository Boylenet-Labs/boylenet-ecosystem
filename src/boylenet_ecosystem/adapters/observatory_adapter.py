"""Standalone adapter and pure-stdlib ClientVerifier for Observatory ``public_snapshot.v1``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Final

from boylenet_ecosystem.contracts import (
    CapabilityManifest,
    ContractValidationError,
    NormalizedReceipt,
    SideEffectFlags,
    classify_schema_version,
    make_receipt,
    require_bool_field,
)
from boylenet_ecosystem.opsec import OpsecViolationError, assert_opsec_clean
from boylenet_ecosystem.strict_json import (
    StrictJSONError,
    canonical_sha256,
    is_exact_int,
    is_finite_number,
    strict_dumps,
    strict_loads,
)

OBSERVATORY_SCHEMA_V1: Final[str] = "boylenet.observatory.public_snapshot.v1"
OBSERVATORY_CAPABILITY: Final[CapabilityManifest] = CapabilityManifest(
    project_id="boylenet-observatory-pub",
    version="0.1.0",
    role="public_observatory",
    execution_mode="offline_analysis",
    side_effects=SideEffectFlags(),
    consumes_schemas=("boylenet.ecosystem.receipt.v1",),
    produces_schemas=(OBSERVATORY_SCHEMA_V1,),
    power_meter_sources=(),
    legacy_adapted=False,
    source_schema=OBSERVATORY_SCHEMA_V1,
    notes=(
        "Strict allowlist-only delayed aggregate snapshot builder and fail-closed ClientVerifier."
    ),
)

MAX_SNAPSHOT_BYTES: Final[int] = 16384
MAX_EPOCH_SECONDS: Final[int] = 4_102_444_800
BUCKET_SECONDS: Final[int] = 60

_ALLOWED_DATA_MODES: Final[frozenset[str]] = frozenset({"SIMULATED", "DELAYED_AGGREGATE"})
_ALLOWED_STATUSES: Final[frozenset[str]] = frozenset({"ACTIVE", "DEGRADED", "MAINTENANCE"})
_ALLOWED_LAYER_STATES: Final[frozenset[str]] = frozenset({"ACTIVE", "IDLE", "DEGRADED", "OFFLINE"})
_ALLOWED_LAYER_KEYS: Final[frozenset[str]] = frozenset({"l1", "l2", "l3", "l4"})

_REQUIRED_TOP_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "snapshot_id",
        "published_utc",
        "data_mode",
        "min_delay_seconds",
        "freshness_ttl_seconds",
        "status",
        "cluster_utilization_pct",
        "power_envelope_pct",
        "aggregate_envelope_w",
        "active_workloads_count",
        "aggregate_fabric_gbps",
        "layer_activity",
        "snapshot_sha256",
    }
)
_PRE_ID_KEYS: Final[frozenset[str]] = _REQUIRED_TOP_KEYS - {"snapshot_id", "snapshot_sha256"}
_BODY_KEYS: Final[frozenset[str]] = _REQUIRED_TOP_KEYS - {"snapshot_sha256"}

_SNAPSHOT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^pub-[0-9]{8}T[0-9]{4}Z-[0-9a-f]{12}$")
_PUBLISHED_UTC_RE: Final[re.Pattern[str]] = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:00Z$"
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


class ClientState(StrEnum):
    """Fail-closed consumer state matching ``boylenet-observatory-pub``."""

    ACTIVE = "ACTIVE"
    DEGRADED = "DEGRADED"
    MAINTENANCE = "MAINTENANCE"
    STALE = "STALE"
    OFFLINE = "OFFLINE"


class DataMode(StrEnum):
    """Orthogonal provenance indicator kept separate from health state."""

    SIMULATED = "SIMULATED"
    DELAYED_AGGREGATE = "DELAYED_AGGREGATE"


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Consumer verification outcome; ``snapshot`` is ``None`` when STALE or OFFLINE."""

    state: ClientState
    is_fresh: bool
    reason: str
    data_mode: DataMode | None = None
    snapshot: dict[str, Any] | None = None
    snapshot_sha256: str | None = None
    published_utc: str | None = None
    published_epoch: int | None = None
    age_seconds: float | None = None
    data_age_lower_bound_seconds: float | None = None


def _epoch_to_utc_bucket(epoch_seconds: int) -> datetime:
    if not is_exact_int(epoch_seconds) or epoch_seconds < 0 or epoch_seconds > MAX_EPOCH_SECONDS:
        raise ContractValidationError("epoch_seconds out of bounds")
    if epoch_seconds % BUCKET_SECONDS != 0:
        raise ContractValidationError("epoch_seconds must align to 60-second bucket")
    return datetime.fromtimestamp(epoch_seconds, tz=UTC)


def _parse_published_utc(value: Any) -> int:
    if not isinstance(value, str) or not _PUBLISHED_UTC_RE.fullmatch(value):
        raise ContractValidationError("published_utc must match YYYY-MM-DDTHH:MM:00Z")
    try:
        dt = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except ValueError as exc:
        raise ContractValidationError("published_utc is not a valid calendar timestamp") from exc
    epoch = int(dt.timestamp())
    if epoch < 0 or epoch > MAX_EPOCH_SECONDS:
        raise ContractValidationError("published_utc out of supported epoch bounds")
    return epoch


def _check_decimal_tenth(value: Any) -> float:
    if not is_finite_number(value):
        raise ContractValidationError("aggregate_fabric_gbps must be finite number")
    num = float(value)
    if num < 0.0 or num > 10000.0:
        raise ContractValidationError("aggregate_fabric_gbps out of bounds [0, 10000]")
    try:
        dec = Decimal(str(value))
    except InvalidOperation as exc:
        raise ContractValidationError(
            "aggregate_fabric_gbps invalid decimal representation"
        ) from exc
    if (dec * Decimal("10")) % Decimal("1") != Decimal("0"):
        raise ContractValidationError("aggregate_fabric_gbps must be quantized to 0.1 Gbps")
    return num


def _check_int_range(value: Any, lo: int, hi: int, field: str, multiple_of: int = 1) -> int:
    if not is_exact_int(value):
        raise ContractValidationError(f"{field} must be an integer")
    if value < lo or value > hi:
        raise ContractValidationError(f"{field} out of bounds [{lo}, {hi}]")
    if multiple_of > 1 and value % multiple_of != 0:
        raise ContractValidationError(f"{field} must be a multiple of {multiple_of}")
    return int(value)


def build_public_snapshot_v1(
    *,
    published_epoch: int,
    data_mode: str = "SIMULATED",
    min_delay_seconds: int = 300,
    freshness_ttl_seconds: int = 180,
    status: str = "ACTIVE",
    cluster_utilization_pct: int = 42,
    power_envelope_pct: int = 35,
    aggregate_envelope_w: int = 1000,
    active_workloads_count: int = 4,
    aggregate_fabric_gbps: float = 12.4,
    layer_activity: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a strictly allowlisted, deterministically hashed ``public_snapshot.v1`` dict."""
    if not is_exact_int(published_epoch):
        raise ContractValidationError("published_epoch must be an exact integer")
    if not is_exact_int(min_delay_seconds):
        raise ContractValidationError("min_delay_seconds must be an exact integer")
    if not is_exact_int(freshness_ttl_seconds):
        raise ContractValidationError("freshness_ttl_seconds must be an exact integer")
    if not is_exact_int(cluster_utilization_pct):
        raise ContractValidationError("cluster_utilization_pct must be an exact integer")
    if not is_finite_number(power_envelope_pct):
        raise ContractValidationError("power_envelope_pct must be a finite number")
    if not is_finite_number(aggregate_envelope_w):
        raise ContractValidationError("aggregate_envelope_w must be a finite number")
    if not is_exact_int(active_workloads_count):
        raise ContractValidationError("active_workloads_count must be an exact integer")
    if not is_finite_number(aggregate_fabric_gbps):
        raise ContractValidationError("aggregate_fabric_gbps must be a finite number")

    bucket_epoch = (int(published_epoch) // BUCKET_SECONDS) * BUCKET_SECONDS
    dt = _epoch_to_utc_bucket(bucket_epoch)
    published_utc = dt.strftime("%Y-%m-%dT%H:%M:00Z")
    compact = dt.strftime("%Y%m%dT%H%MZ")

    if layer_activity is None:
        layers: dict[str, str] = {"l1": "ACTIVE", "l2": "ACTIVE", "l3": "ACTIVE", "l4": "ACTIVE"}
    elif isinstance(layer_activity, Mapping):
        layers = dict(layer_activity)
    else:
        raise ContractValidationError("layer_activity must be a mapping or None")

    pre_id: dict[str, Any] = {
        "schema_version": OBSERVATORY_SCHEMA_V1,
        "published_utc": published_utc,
        "data_mode": data_mode,
        "min_delay_seconds": int(min_delay_seconds),
        "freshness_ttl_seconds": int(freshness_ttl_seconds),
        "status": status,
        "cluster_utilization_pct": int(cluster_utilization_pct),
        "power_envelope_pct": round(float(power_envelope_pct) / 5.0) * 5,
        "aggregate_envelope_w": round(float(aggregate_envelope_w) / 250.0) * 250,
        "active_workloads_count": int(active_workloads_count),
        "aggregate_fabric_gbps": round(float(aggregate_fabric_gbps), 1),
        "layer_activity": layers,
    }
    id_digest = canonical_sha256(pre_id)
    body = dict(pre_id)
    body["snapshot_id"] = f"pub-{compact}-{id_digest[:12]}"
    body["snapshot_sha256"] = canonical_sha256(body)
    return validate_public_snapshot_v1_dict(body)


def validate_public_snapshot_v1_dict(obj: Any, *, verify_digest: bool = True) -> dict[str, Any]:
    """Validate an untrusted mapping against exact ``public_snapshot.v1`` allowlist rules."""
    if not isinstance(obj, Mapping):
        raise ContractValidationError("snapshot root must be a JSON object")
    if set(obj.keys()) != _REQUIRED_TOP_KEYS:
        raise ContractValidationError("snapshot keys must match exact public_snapshot.v1 allowlist")
    if obj["schema_version"] != OBSERVATORY_SCHEMA_V1 or not isinstance(obj["schema_version"], str):
        raise ContractValidationError("unsupported public_snapshot schema_version")

    published_epoch = _parse_published_utc(obj["published_utc"])
    compact = _epoch_to_utc_bucket(published_epoch).strftime("%Y%m%dT%H%MZ")
    snapshot_id = obj["snapshot_id"]
    if not isinstance(snapshot_id, str) or not _SNAPSHOT_ID_RE.fullmatch(snapshot_id):
        raise ContractValidationError("invalid snapshot_id format")
    if not snapshot_id.startswith(f"pub-{compact}-"):
        raise ContractValidationError("snapshot_id timestamp prefix does not match published_utc")

    data_mode = obj["data_mode"]
    if not isinstance(data_mode, str) or data_mode not in _ALLOWED_DATA_MODES:
        raise ContractValidationError("invalid data_mode")
    status = obj["status"]
    if not isinstance(status, str) or status not in _ALLOWED_STATUSES:
        raise ContractValidationError("invalid status")

    layers = obj["layer_activity"]
    if not isinstance(layers, Mapping) or set(layers.keys()) != _ALLOWED_LAYER_KEYS:
        raise ContractValidationError("layer_activity must contain exact keys l1..l4")
    for k, v in layers.items():
        if not isinstance(v, str) or v not in _ALLOWED_LAYER_STATES:
            raise ContractValidationError(f"invalid layer_activity[{k}] state")

    min_delay = _check_int_range(obj["min_delay_seconds"], 60, 86400, "min_delay_seconds")
    ttl = _check_int_range(obj["freshness_ttl_seconds"], 60, 300, "freshness_ttl_seconds")
    util = _check_int_range(obj["cluster_utilization_pct"], 0, 100, "cluster_utilization_pct")
    pwr_pct = _check_int_range(
        obj["power_envelope_pct"], 0, 100, "power_envelope_pct", multiple_of=5
    )
    agg_w = _check_int_range(
        obj["aggregate_envelope_w"], 0, 50000, "aggregate_envelope_w", multiple_of=250
    )
    workloads = _check_int_range(obj["active_workloads_count"], 0, 10000, "active_workloads_count")
    fabric_gbps = _check_decimal_tenth(obj["aggregate_fabric_gbps"])

    digest = obj["snapshot_sha256"]
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        raise ContractValidationError("invalid snapshot_sha256 format")

    out: dict[str, Any] = {
        "schema_version": OBSERVATORY_SCHEMA_V1,
        "snapshot_id": snapshot_id,
        "published_utc": str(obj["published_utc"]),
        "data_mode": data_mode,
        "min_delay_seconds": min_delay,
        "freshness_ttl_seconds": ttl,
        "status": status,
        "cluster_utilization_pct": util,
        "power_envelope_pct": pwr_pct,
        "aggregate_envelope_w": agg_w,
        "active_workloads_count": workloads,
        "aggregate_fabric_gbps": fabric_gbps,
        "layer_activity": {k: str(layers[k]) for k in ("l1", "l2", "l3", "l4")},
        "snapshot_sha256": digest,
    }
    assert_opsec_clean(out, label="public_snapshot")

    if verify_digest:
        pre_id = {k: out[k] for k in _PRE_ID_KEYS}
        expected_id = f"pub-{compact}-{canonical_sha256(pre_id)[:12]}"
        if snapshot_id != expected_id:
            raise ContractValidationError("snapshot_id does not bind to pre-ID snapshot body")
        body = {k: out[k] for k in _BODY_KEYS}
        expected_sha = canonical_sha256(body)
        if digest != expected_sha:
            raise ContractValidationError("snapshot_sha256 digest mismatch")
    return out


def verify_public_snapshot(
    raw_payload: str | bytes | Mapping[str, Any] | None,
    *,
    now_epoch: int | float,
    max_clock_skew_seconds: int | float = 30,
    last_seen_published_epoch: int | None = None,
    last_seen_snapshot_sha256: str | None = None,
) -> VerificationResult:
    """Fail-closed pure-stdlib verifier matching ``boylenet-observatory-pub`` semantics."""
    try:
        if (
            not is_finite_number(now_epoch)
            or float(now_epoch) < 0.0
            or float(now_epoch) > float(MAX_EPOCH_SECONDS)
        ):
            return VerificationResult(ClientState.OFFLINE, False, "invalid_verifier_clock")
        if not is_finite_number(max_clock_skew_seconds) or float(max_clock_skew_seconds) < 0.0:
            return VerificationResult(ClientState.OFFLINE, False, "invalid_clock_skew_policy")
        if raw_payload is None:
            return VerificationResult(ClientState.OFFLINE, False, "missing_snapshot")

        if isinstance(raw_payload, Mapping):
            raw_text = strict_dumps(raw_payload)
        elif isinstance(raw_payload, bytes):
            if len(raw_payload) > MAX_SNAPSHOT_BYTES:
                return VerificationResult(ClientState.OFFLINE, False, "snapshot_too_large")
            raw_text = raw_payload.decode("utf-8", errors="strict")
        elif isinstance(raw_payload, str):
            if len(raw_payload) > MAX_SNAPSHOT_BYTES or (
                len(raw_payload.encode("utf-8", errors="strict")) > MAX_SNAPSHOT_BYTES
            ):
                return VerificationResult(ClientState.OFFLINE, False, "snapshot_too_large")
            raw_text = raw_payload
        else:
            return VerificationResult(ClientState.OFFLINE, False, "unsupported_payload_type")

        assert_opsec_clean(raw_text, label="public_snapshot_raw")
        decoded = strict_loads(raw_text, max_bytes=MAX_SNAPSHOT_BYTES, max_depth=32)
        validated = validate_public_snapshot_v1_dict(decoded, verify_digest=True)
        published_epoch = _parse_published_utc(validated["published_utc"])
        digest = validated["snapshot_sha256"]
        data_mode = DataMode(validated["data_mode"])

        if last_seen_published_epoch is not None and published_epoch < last_seen_published_epoch:
            return VerificationResult(ClientState.OFFLINE, False, "rollback_detected")
        if (
            last_seen_published_epoch is not None
            and last_seen_snapshot_sha256 is not None
            and published_epoch == last_seen_published_epoch
            and digest != last_seen_snapshot_sha256
        ):
            return VerificationResult(
                ClientState.OFFLINE, False, "conflicting_snapshot_same_bucket"
            )

        age_seconds = float(now_epoch) - float(published_epoch)
        if age_seconds < -float(max_clock_skew_seconds):
            return VerificationResult(ClientState.OFFLINE, False, "future_timestamp_skew")
        effective_age = max(0.0, age_seconds)
        lower_bound = effective_age + float(validated["min_delay_seconds"])

        if effective_age > float(validated["freshness_ttl_seconds"]):
            return VerificationResult(
                state=ClientState.STALE,
                is_fresh=False,
                reason="snapshot_ttl_expired",
                data_mode=data_mode,
                snapshot=None,
                snapshot_sha256=digest,
                published_utc=validated["published_utc"],
                published_epoch=published_epoch,
                age_seconds=age_seconds,
                data_age_lower_bound_seconds=lower_bound,
            )

        return VerificationResult(
            state=ClientState(validated["status"]),
            is_fresh=True,
            reason="verified",
            data_mode=data_mode,
            snapshot=validated,
            snapshot_sha256=digest,
            published_utc=validated["published_utc"],
            published_epoch=published_epoch,
            age_seconds=age_seconds,
            data_age_lower_bound_seconds=lower_bound,
        )
    except OpsecViolationError:
        return VerificationResult(ClientState.OFFLINE, False, "opsec_gate_rejected")
    except (
        ContractValidationError,
        StrictJSONError,
        UnicodeDecodeError,
        UnicodeEncodeError,
        ValueError,
        OverflowError,
    ) as exc:
        return VerificationResult(ClientState.OFFLINE, False, f"invalid_snapshot:{exc}")
    except Exception as exc:
        return VerificationResult(
            ClientState.OFFLINE, False, f"unexpected_error:{type(exc).__name__}"
        )


def adapt_observatory_snapshot(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Adapt current ``public_snapshot.v1`` or previous ``v0``/legacy summary into a receipt."""
    decoded = strict_loads(raw) if isinstance(raw, (str, bytes)) else raw
    if not isinstance(decoded, Mapping):
        raise ContractValidationError("observatory payload must be an object")
    assert_opsec_clean(decoded, label="observatory_snapshot")
    cls = classify_schema_version(decoded, family_hint="boylenet.observatory.public_snapshot")

    if cls.schema_generation == "current_v1":
        snap = validate_public_snapshot_v1_dict(decoded, verify_digest=True)
        return make_receipt(
            receipt_id=f"obs:{snap['snapshot_id']}",
            producer="boylenet-observatory-pub",
            workload_id=snap["snapshot_id"],
            source_schema=cls.source_schema,
            schema_generation="current_v1",
            legacy_adapted=False,
            status="simulated" if snap["data_mode"] == "SIMULATED" else "ok",
            synthetic=(snap["data_mode"] == "SIMULATED"),
            execution_mode="offline_analysis",
            timestamp_utc=snap["published_utc"],
            metrics={
                "cluster_utilization_pct": snap["cluster_utilization_pct"],
                "power_envelope_pct": snap["power_envelope_pct"],
                "aggregate_envelope_w": snap["aggregate_envelope_w"],
                "active_workloads_count": snap["active_workloads_count"],
                "aggregate_fabric_gbps": snap["aggregate_fabric_gbps"],
            },
            notes="Verified strict allowlist-only public_snapshot.v1.",
        )

    util = decoded.get("cluster_utilization_pct", 0)
    if not is_exact_int(util) or not (0 <= util <= 100):
        raise ContractValidationError(
            "legacy observatory snapshot requires integer cluster_utilization_pct 0..100"
        )
    snap_id = str(decoded.get("snapshot_id") or "legacy-obs-snapshot")
    synthetic = require_bool_field(
        decoded, "synthetic", default=True, field="observatory synthetic"
    )
    raw_workloads = decoded.get("active_workloads_count", 0)
    if not is_exact_int(raw_workloads) or raw_workloads < 0:
        raise ContractValidationError(
            "legacy observatory snapshot requires non-negative integer active_workloads_count"
        )
    return make_receipt(
        receipt_id=f"obs:{snap_id}",
        producer="boylenet-observatory-pub",
        workload_id=snap_id,
        source_schema=cls.source_schema,
        schema_generation="previous_v0_legacy",
        legacy_adapted=True,
        status="simulated",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=decoded.get("published_utc")
        if isinstance(decoded.get("published_utc"), str)
        else None,
        metrics={
            "cluster_utilization_pct": util,
            "active_workloads_count": int(raw_workloads),
        },
        notes="Legacy observatory snapshot explicitly tagged legacy_adapted=True.",
    )


def observatory_synthetic_snapshot(*, published_epoch: int = 1798174800) -> dict[str, Any]:
    """Return a clean synthetic ``public_snapshot.v1`` (2026-12-25T05:00:00Z)."""
    return build_public_snapshot_v1(
        published_epoch=published_epoch,
        data_mode="SIMULATED",
        min_delay_seconds=300,
        freshness_ttl_seconds=180,
        status="ACTIVE",
        cluster_utilization_pct=44,
        power_envelope_pct=35,
        aggregate_envelope_w=1000,
        active_workloads_count=5,
        aggregate_fabric_gbps=14.3,
        layer_activity={"l1": "ACTIVE", "l2": "ACTIVE", "l3": "ACTIVE", "l4": "ACTIVE"},
    )
