"""Core dataclasses and fail-closed validators for ecosystem capabilities and receipts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

from boylenet_ecosystem.opsec import assert_opsec_clean
from boylenet_ecosystem.schemas import load_capability_schema, load_receipt_schema
from boylenet_ecosystem.strict_json import (
    StrictJSONError,
    canonical_sha256,
    is_exact_int,
    is_finite_number,
    strict_loads,
)

CAPABILITY_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.capability.v1"
RECEIPT_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.receipt.v1"

SILICON_METER_SOURCES: Final[frozenset[str]] = frozenset({"rapl_pkg", "rapl_psys", "nvml_board"})
WALL_METER_SOURCES: Final[frozenset[str]] = frozenset(
    {"wall_ups", "pdu_outlet", "redfish_psu", "external_wall_meter"}
)
ALL_METER_SOURCES: Final[frozenset[str]] = SILICON_METER_SOURCES | WALL_METER_SOURCES

ALLOWED_ROLES: Final[frozenset[str]] = frozenset(
    {
        "topology",
        "power_admission",
        "workload_runtime",
        "benchmark_verifier",
        "public_observatory",
        "adapter",
    }
)
ALLOWED_EXECUTION_MODES: Final[frozenset[str]] = frozenset(
    {"simulation_only", "offline_analysis", "live_optional"}
)
ALLOWED_RECEIPT_STATUSES: Final[frozenset[str]] = frozenset(
    {"ok", "degraded", "skipped", "simulated"}
)
ALLOWED_GENERATIONS: Final[frozenset[str]] = frozenset({"current_v1", "previous_v0_legacy"})

_PROJECT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_SEMVER_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$")
_RECEIPT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$")
_WORKLOAD_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_UTC_TS_RE: Final[re.Pattern[str]] = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$"
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")

_CAPABILITY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "project_id",
        "version",
        "role",
        "execution_mode",
        "side_effects",
        "consumes_schemas",
        "produces_schemas",
        "power_meter_sources",
        "legacy_adapted",
        "source_schema",
        "notes",
    }
)
_SIDE_EFFECT_KEYS: Final[frozenset[str]] = frozenset(
    {"network_egress", "live_hardware_mutation", "subprocess_execution"}
)
_RECEIPT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "receipt_id",
        "producer",
        "workload_id",
        "source_schema",
        "schema_generation",
        "legacy_adapted",
        "status",
        "synthetic",
        "execution_mode",
        "timestamp_utc",
        "metrics",
        "power_provenance",
        "payload_sha256",
        "notes",
    }
)
_POWER_KEYS: Final[frozenset[str]] = frozenset(
    {
        "meter_source",
        "provenance_class",
        "includes_wall_overhead",
        "power_w",
        "energy_j",
        "duration_s",
    }
)

_CURRENT_SCHEMA_MAP: Final[dict[str, str]] = {
    "atlas.v1": "atlas.v1",
    "boylenet-bench/v1": "boylenet-bench/v1",
    "1.0.0": "grid.policy.1.0.0",
    "grid.policy.v1": "grid.policy.1.0.0",
    "fabric.dual_t4_gpu_codec_ab.v1": "fabric.dual_t4_gpu_codec_ab.v1",
    "fabric.dual_t4_matrix.v1": "fabric.dual_t4_matrix.v1",
    "boylenet.multipath.netns_inverted_and_4modes.v1": (
        "boylenet.multipath.netns_inverted_and_4modes.v1"
    ),
    "boylenet.observatory.public_snapshot.v1": "boylenet.observatory.public_snapshot.v1",
    "boylenet.bd.workload.v1": "boylenet.bd.workload.v1",
    "bd.workload.v1": "boylenet.bd.workload.v1",
    "boylenet.turing.v1": "boylenet.turing.v1",
    "boylenet.turing.kv_codec.v1": "boylenet.turing.kv_codec.v1",
    "boylenet.fabric.magkv02.v1": "boylenet.fabric.magkv02.v1",
    "boylenet.safety.ups_thermal.v1": "boylenet.safety.ups_thermal.v1",
    "boylenet.bench.byte_iso.v1": "boylenet.bench.byte_iso.v1",
    "triad.v1": "triad.v1",
}

_PREVIOUS_SCHEMA_MAP: Final[dict[str, str]] = {
    "atlas.v0": "atlas.v0",
    "boylenet-bench/v0": "boylenet-bench/v0",
    "0.9.0": "grid.policy.0.9.0",
    "0.1.0": "grid.policy.0.1.0",
    "grid.policy.v0": "grid.policy.v0",
    "fabric.v0": "fabric.v0",
    "netns-asym-bench-v1": "netns-asym-bench-v1",
    "boylenet.observatory.public_snapshot.v0": "boylenet.observatory.public_snapshot.v0",
    "bd.workload.v0": "bd.workload.v0",
    "boylenet.bd.workload.v0": "boylenet.bd.workload.v0",
    "triad.v0": "triad.v0",
}


class ContractValidationError(ValueError):
    """Raised when a manifest, receipt, or schema payload fails fail-closed validation."""


class SafetyViolationError(ContractValidationError):
    """Raised when execution_mode or side-effect safety invariants are violated."""


@dataclass(frozen=True, slots=True)
class SideEffectFlags:
    """Explicit side-effect capability declaration."""

    network_egress: bool = False
    live_hardware_mutation: bool = False
    subprocess_execution: bool = False

    def any_enabled(self) -> bool:
        """Return True if any side-effect capability is enabled."""
        return self.network_egress or self.live_hardware_mutation or self.subprocess_execution

    def to_dict(self) -> dict[str, bool]:
        return {
            "network_egress": self.network_egress,
            "live_hardware_mutation": self.live_hardware_mutation,
            "subprocess_execution": self.subprocess_execution,
        }


@dataclass(frozen=True, slots=True)
class CapabilityManifest:
    """Standalone capability declaration conforming to ``boylenet.ecosystem.capability.v1``."""

    project_id: str
    version: str
    role: str
    execution_mode: str
    side_effects: SideEffectFlags
    consumes_schemas: tuple[str, ...] = ()
    produces_schemas: tuple[str, ...] = ()
    power_meter_sources: tuple[str, ...] = ()
    legacy_adapted: bool = False
    source_schema: str | None = None
    notes: str = ""
    schema_version: str = CAPABILITY_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "version": self.version,
            "role": self.role,
            "execution_mode": self.execution_mode,
            "side_effects": self.side_effects.to_dict(),
            "consumes_schemas": list(self.consumes_schemas),
            "produces_schemas": list(self.produces_schemas),
            "power_meter_sources": list(self.power_meter_sources),
            "legacy_adapted": self.legacy_adapted,
            "source_schema": self.source_schema,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class PowerProvenance:
    """Canonical power measurement provenance with silicon vs wall overhead enforcement."""

    meter_source: str
    provenance_class: str
    includes_wall_overhead: bool
    power_w: float | None = None
    energy_j: float | None = None
    duration_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "meter_source": self.meter_source,
            "provenance_class": self.provenance_class,
            "includes_wall_overhead": self.includes_wall_overhead,
            "power_w": self.power_w,
            "energy_j": self.energy_j,
            "duration_s": self.duration_s,
        }


@dataclass(frozen=True, slots=True)
class NormalizedReceipt:
    """Canonical normalized receipt conforming to ``boylenet.ecosystem.receipt.v1``."""

    receipt_id: str
    producer: str
    workload_id: str
    source_schema: str
    schema_generation: str
    legacy_adapted: bool
    status: str
    synthetic: bool
    execution_mode: str
    timestamp_utc: str | None
    metrics: dict[str, float | int | str | bool]
    power_provenance: tuple[PowerProvenance, ...]
    payload_sha256: str
    notes: str = ""
    schema_version: str = RECEIPT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "producer": self.producer,
            "workload_id": self.workload_id,
            "source_schema": self.source_schema,
            "schema_generation": self.schema_generation,
            "legacy_adapted": self.legacy_adapted,
            "status": self.status,
            "synthetic": self.synthetic,
            "execution_mode": self.execution_mode,
            "timestamp_utc": self.timestamp_utc,
            "metrics": dict(self.metrics),
            "power_provenance": [p.to_dict() for p in self.power_provenance],
            "payload_sha256": self.payload_sha256,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class SchemaClassification:
    """Normalized result of classifying a payload's current vs previous schema tag."""

    source_schema: str
    schema_generation: str
    legacy_adapted: bool
    raw_version: str | int | None


def _require_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ContractValidationError(f"{field} must be a boolean")
    return value


def require_bool_field(
    mapping: Mapping[str, Any],
    key: str,
    *,
    default: bool,
    field: str | None = None,
) -> bool:
    """Return a strict boolean from ``mapping[key]`` or ``default`` when the key is absent."""
    if key not in mapping:
        return default
    return _require_bool(mapping[key], field or key)


def require_optional_bool_field(
    mapping: Mapping[str, Any],
    key: str,
    *,
    field: str | None = None,
) -> bool | None:
    """Return a strict boolean when ``key`` is present (rejecting null), else ``None``."""
    if key not in mapping:
        return None
    return _require_bool(mapping[key], field or key)


def _validate_utc_timestamp(value: Any) -> str:
    if not isinstance(value, str) or not _UTC_TS_RE.fullmatch(value):
        raise ContractValidationError(f"invalid timestamp_utc: {value!r}")
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except ValueError as exc:
        raise ContractValidationError(
            f"invalid calendar timestamp_utc: {value!r}"
        ) from exc
    return value


def _require_non_neg_float_or_none(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if not is_finite_number(value):
        raise ContractValidationError(f"{field} must be a finite number or null")
    num = float(value)
    if num < 0.0:
        raise ContractValidationError(f"{field} must be non-negative")
    return num


def _require_string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ContractValidationError(f"{field} must be an array of strings")
    items: list[str] = []
    seen: set[str] = set()
    for elem in value:
        if not isinstance(elem, str) or not elem or len(elem) > 128:
            raise ContractValidationError(f"{field} items must be non-empty strings <= 128 chars")
        if elem in seen:
            raise ContractValidationError(f"{field} contains duplicate entry: {elem!r}")
        seen.add(elem)
        items.append(elem)
    return tuple(items)


def _check_execution_mode_safety(
    project_id: str,
    execution_mode: str,
    side_effects: SideEffectFlags,
) -> None:
    if execution_mode not in ALLOWED_EXECUTION_MODES:
        raise ContractValidationError(f"unsupported execution_mode: {execution_mode!r}")
    if project_id in {"boylenet-grid", "boylenet-ups-thermal-safety"} and (
        execution_mode != "simulation_only"
    ):
        raise SafetyViolationError(
            f"{project_id} must declare execution_mode == 'simulation_only'"
        )
    if execution_mode == "simulation_only" and side_effects.any_enabled():
        raise SafetyViolationError(
            "simulation_only mode forbids network_egress, live_hardware_mutation, "
            "and subprocess_execution"
        )


def build_power_provenance(
    meter_source: str,
    *,
    includes_wall_overhead: bool | None = None,
    power_w: float | int | None = None,
    energy_j: float | int | None = None,
    duration_s: float | int | None = None,
) -> PowerProvenance:
    """Validate and construct canonical ``PowerProvenance`` failing closed on mismatches."""
    if not isinstance(meter_source, str) or meter_source not in ALL_METER_SOURCES:
        raise ContractValidationError(f"unknown power meter_source: {meter_source!r}")

    if meter_source in SILICON_METER_SOURCES:
        expected_class = "silicon"
        expected_wall = False
    else:
        expected_class = "wall"
        expected_wall = True

    if includes_wall_overhead is None:
        resolved_wall = expected_wall
    else:
        if not isinstance(includes_wall_overhead, bool):
            raise ContractValidationError("includes_wall_overhead must be a boolean")
        if includes_wall_overhead != expected_wall:
            raise ContractValidationError(
                f"power provenance mismatch: meter_source={meter_source!r} requires "
                f"includes_wall_overhead={expected_wall}"
            )
        resolved_wall = includes_wall_overhead

    return PowerProvenance(
        meter_source=meter_source,
        provenance_class=expected_class,
        includes_wall_overhead=resolved_wall,
        power_w=_require_non_neg_float_or_none(power_w, "power_w"),
        energy_j=_require_non_neg_float_or_none(energy_j, "energy_j"),
        duration_s=_require_non_neg_float_or_none(duration_s, "duration_s"),
    )


@dataclass(frozen=True, slots=True)
class SchemaFamilyRule:
    """Strict project-scoped allowlist for a single adapter's current and legacy schemas."""

    current: frozenset[str]
    previous: frozenset[str]
    allow_int_versions: bool = False
    allow_0x_semver: bool = False
    allow_unversioned: bool = True


SCHEMA_FAMILY_RULES: Final[dict[str, SchemaFamilyRule]] = {
    "atlas": SchemaFamilyRule(
        current=frozenset({"atlas.v1"}),
        previous=frozenset({"atlas.v0"}),
    ),
    "grid.policy": SchemaFamilyRule(
        current=frozenset({"grid.policy.1.0.0"}),
        previous=frozenset({"grid.policy.0.9.0", "grid.policy.0.1.0", "grid.policy.v0"}),
        allow_unversioned=False,
    ),
    "boylenet-bench": SchemaFamilyRule(
        current=frozenset({"boylenet-bench/v1"}),
        previous=frozenset({"boylenet-bench/v0"}),
    ),
    "fabric": SchemaFamilyRule(
        current=frozenset({"fabric.dual_t4_gpu_codec_ab.v1", "fabric.dual_t4_matrix.v1"}),
        previous=frozenset({"fabric.v0"}),
    ),
    "triad": SchemaFamilyRule(
        current=frozenset({"triad.v1"}),
        previous=frozenset({"triad.v0"}),
        allow_int_versions=True,
    ),
    "multipath": SchemaFamilyRule(
        current=frozenset({"boylenet.multipath.netns_inverted_and_4modes.v1"}),
        previous=frozenset({"netns-asym-bench-v1"}),
        allow_unversioned=False,
    ),
    "turing": SchemaFamilyRule(
        current=frozenset({"boylenet.turing.v1"}),
        previous=frozenset(),
    ),
    "turing.kv_codec": SchemaFamilyRule(
        current=frozenset({"boylenet.turing.kv_codec.v1"}),
        previous=frozenset(),
        allow_unversioned=False,
    ),
    "fabric.magkv02": SchemaFamilyRule(
        current=frozenset({"boylenet.fabric.magkv02.v1"}),
        previous=frozenset(),
        allow_unversioned=False,
    ),
    "safety.ups_thermal": SchemaFamilyRule(
        current=frozenset({"boylenet.safety.ups_thermal.v1"}),
        previous=frozenset(),
        allow_unversioned=False,
    ),
    "bench.byte_iso": SchemaFamilyRule(
        current=frozenset({"boylenet.bench.byte_iso.v1"}),
        previous=frozenset(),
        allow_unversioned=False,
    ),
    "boylenet.observatory.public_snapshot": SchemaFamilyRule(
        current=frozenset({"boylenet.observatory.public_snapshot.v1"}),
        previous=frozenset({"boylenet.observatory.public_snapshot.v0"}),
    ),
    "bd.workload": SchemaFamilyRule(
        current=frozenset({"boylenet.bd.workload.v1", "bd.workload.v1"}),
        previous=frozenset({"boylenet.bd.workload.v0", "bd.workload.v0"}),
    ),
}


def classify_schema_version(
    payload: Mapping[str, Any],
    *,
    family_hint: str | None = None,
) -> SchemaClassification:
    """Classify current (v1) vs previous (v0/legacy) schemas across repo conventions.

    Accepts ``schema`` or ``schema_version`` (failing closed if both are present and
    disagree, or if explicitly null/boolean). Handles integer ``1``/``0`` for families
    that permit integer versions (Triad), explicitly flags legacy/unversioned receipts
    with ``legacy_adapted=True``, and enforces strict project-scoped family allowlists
    whenever ``family_hint`` names a registered adapter family.
    """
    rule = SCHEMA_FAMILY_RULES.get(family_hint) if family_hint is not None else None
    if family_hint is not None and rule is None:
        raise ContractValidationError(f"unknown schema family_hint: {family_hint!r}")

    has_schema = "schema" in payload
    has_schema_version = "schema_version" in payload
    if has_schema and has_schema_version:
        s_val = payload["schema"]
        sv_val = payload["schema_version"]
        if isinstance(s_val, bool) or isinstance(sv_val, bool):
            raise ContractValidationError("schema/schema_version cannot be a boolean")
        if type(s_val) is not type(sv_val) or s_val != sv_val:
            raise ContractValidationError(
                f"contradictory schema ({s_val!r}) and schema_version ({sv_val!r})"
            )
        raw = sv_val
        version_present = True
    elif has_schema_version:
        raw = payload["schema_version"]
        version_present = True
    elif has_schema:
        raw = payload["schema"]
        version_present = True
    else:
        raw = None
        version_present = False

    if isinstance(raw, bool):
        raise ContractValidationError("schema/schema_version cannot be a boolean")

    if not version_present:
        if rule is not None and not rule.allow_unversioned:
            raise ContractValidationError(
                f"schema family {family_hint!r} requires explicit schema/schema_version"
            )
        label = f"{family_hint}.unversioned.legacy" if family_hint else "unversioned.legacy"
        return SchemaClassification(
            source_schema=label,
            schema_generation="previous_v0_legacy",
            legacy_adapted=True,
            raw_version=None,
        )

    if raw is None:
        raise ContractValidationError("schema/schema_version cannot be null")

    if isinstance(raw, int):
        if rule is not None and not rule.allow_int_versions:
            raise ContractValidationError(
                f"schema family {family_hint!r} forbids integer schema version: {raw!r}"
            )
        if raw == 1:
            source = f"{family_hint}.v1" if family_hint else "triad.v1"
            cls = SchemaClassification(
                source_schema=source,
                schema_generation="current_v1",
                legacy_adapted=False,
                raw_version=raw,
            )
        elif raw == 0:
            source = f"{family_hint}.v0" if family_hint else "legacy.v0"
            cls = SchemaClassification(
                source_schema=source,
                schema_generation="previous_v0_legacy",
                legacy_adapted=True,
                raw_version=raw,
            )
        else:
            raise ContractValidationError(f"unsupported integer schema version: {raw!r}")
    elif not isinstance(raw, str) or not raw.strip():
        raise ContractValidationError(f"invalid schema/schema_version value: {raw!r}")
    else:
        token = raw.strip()
        if token in _CURRENT_SCHEMA_MAP:
            cls = SchemaClassification(
                source_schema=_CURRENT_SCHEMA_MAP[token],
                schema_generation="current_v1",
                legacy_adapted=False,
                raw_version=token,
            )
        elif token in _PREVIOUS_SCHEMA_MAP:
            cls = SchemaClassification(
                source_schema=_PREVIOUS_SCHEMA_MAP[token],
                schema_generation="previous_v0_legacy",
                legacy_adapted=True,
                raw_version=token,
            )
        elif re.fullmatch(r"0\.[0-9]+(?:\.[0-9]+)?", token):
            if rule is not None and not rule.allow_0x_semver:
                raise ContractValidationError(
                    f"unsupported schema version {token!r} for family {family_hint!r}"
                )
            source = f"{family_hint}.{token}" if family_hint else f"legacy.{token}"
            cls = SchemaClassification(
                source_schema=source,
                schema_generation="previous_v0_legacy",
                legacy_adapted=True,
                raw_version=token,
            )
        else:
            raise ContractValidationError(f"unsupported schema version: {token!r}")

    if rule is not None:
        allowed = rule.current if cls.schema_generation == "current_v1" else rule.previous
        if cls.source_schema not in allowed:
            raise ContractValidationError(
                f"schema {cls.source_schema!r} ({cls.schema_generation}) is not allowed "
                f"for family {family_hint!r}"
            )
    return cls


def _unwrap_payload(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        try:
            decoded = strict_loads(raw)
        except StrictJSONError as exc:
            raise ContractValidationError(str(exc)) from exc
        if not isinstance(decoded, Mapping):
            raise ContractValidationError("payload root must be a JSON object")
        return decoded
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError("payload must be a mapping or strict JSON text/bytes")


def validate_capability(
    obj: CapabilityManifest | Mapping[str, Any] | str | bytes,
) -> CapabilityManifest:
    """Validate a capability manifest against capability.v1, safety invariants, and OPSEC."""
    # Ensure bundled schema is readable and intact on wheel installs.
    schema = load_capability_schema()
    if (
        schema.get("properties", {}).get("schema_version", {}).get("const")
        != CAPABILITY_SCHEMA_VERSION
    ):
        raise ContractValidationError("bundled capability schema version mismatch")

    data = obj.to_dict() if isinstance(obj, CapabilityManifest) else dict(_unwrap_payload(obj))
    if set(data.keys()) != _CAPABILITY_KEYS:
        raise ContractValidationError("capability manifest keys do not match exact v1 schema")

    assert_opsec_clean(data, label="capability")

    if data["schema_version"] != CAPABILITY_SCHEMA_VERSION or not isinstance(
        data["schema_version"], str
    ):
        raise ContractValidationError("unsupported capability schema_version")

    project_id = data["project_id"]
    if not isinstance(project_id, str) or not _PROJECT_ID_RE.fullmatch(project_id):
        raise ContractValidationError(f"invalid project_id: {project_id!r}")

    version = data["version"]
    if not isinstance(version, str) or not _SEMVER_RE.fullmatch(version):
        raise ContractValidationError(f"invalid semver version: {version!r}")

    role = data["role"]
    if not isinstance(role, str) or role not in ALLOWED_ROLES:
        raise ContractValidationError(f"invalid role: {role!r}")

    execution_mode = data["execution_mode"]
    if not isinstance(execution_mode, str) or execution_mode not in ALLOWED_EXECUTION_MODES:
        raise ContractValidationError(f"invalid execution_mode: {execution_mode!r}")

    raw_effects = data["side_effects"]
    if not isinstance(raw_effects, Mapping) or set(raw_effects.keys()) != _SIDE_EFFECT_KEYS:
        raise ContractValidationError("side_effects must contain exact boolean flag keys")
    side_effects = SideEffectFlags(
        network_egress=_require_bool(raw_effects["network_egress"], "side_effects.network_egress"),
        live_hardware_mutation=_require_bool(
            raw_effects["live_hardware_mutation"], "side_effects.live_hardware_mutation"
        ),
        subprocess_execution=_require_bool(
            raw_effects["subprocess_execution"], "side_effects.subprocess_execution"
        ),
    )

    _check_execution_mode_safety(project_id, execution_mode, side_effects)

    consumes = _require_string_tuple(data["consumes_schemas"], "consumes_schemas")
    produces = _require_string_tuple(data["produces_schemas"], "produces_schemas")
    meters = _require_string_tuple(data["power_meter_sources"], "power_meter_sources")
    for meter in meters:
        if meter not in ALL_METER_SOURCES:
            raise ContractValidationError(f"unknown power meter source in capability: {meter!r}")

    legacy_adapted = _require_bool(data["legacy_adapted"], "legacy_adapted")
    source_schema = data["source_schema"]
    if source_schema is not None and (
        not isinstance(source_schema, str) or len(source_schema) > 128
    ):
        raise ContractValidationError("source_schema must be a string <= 128 chars or null")

    notes = data["notes"]
    if not isinstance(notes, str) or len(notes) > 512:
        raise ContractValidationError("notes must be a string <= 512 chars")

    return CapabilityManifest(
        project_id=project_id,
        version=version,
        role=role,
        execution_mode=execution_mode,
        side_effects=side_effects,
        consumes_schemas=consumes,
        produces_schemas=produces,
        power_meter_sources=meters,
        legacy_adapted=legacy_adapted,
        source_schema=source_schema,
        notes=notes,
        schema_version=CAPABILITY_SCHEMA_VERSION,
    )


def make_receipt(
    *,
    receipt_id: str,
    producer: str,
    workload_id: str,
    source_schema: str,
    schema_generation: str,
    legacy_adapted: bool,
    status: str,
    synthetic: bool,
    execution_mode: str,
    timestamp_utc: str | None,
    metrics: Mapping[str, float | int | str | bool],
    power_provenance: tuple[PowerProvenance, ...] = (),
    notes: str = "",
) -> NormalizedReceipt:
    """Build a canonically hashed, validated ``NormalizedReceipt``."""
    clean_metrics: dict[str, float | int | str | bool] = {}
    for k, v in sorted(metrics.items()):
        if not isinstance(k, str) or not k:
            raise ContractValidationError("metric keys must be non-empty strings")
        if isinstance(v, (bool, str)) or is_exact_int(v):
            clean_metrics[k] = v
        elif is_finite_number(v):
            clean_metrics[k] = float(v)
        else:
            raise ContractValidationError(
                f"metric {k!r} has invalid non-finite or unsupported value"
            )

    body: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "receipt_id": receipt_id,
        "producer": producer,
        "workload_id": workload_id,
        "source_schema": source_schema,
        "schema_generation": schema_generation,
        "legacy_adapted": legacy_adapted,
        "status": status,
        "synthetic": synthetic,
        "execution_mode": execution_mode,
        "timestamp_utc": timestamp_utc,
        "metrics": clean_metrics,
        "power_provenance": [p.to_dict() for p in power_provenance],
        "notes": notes,
    }
    digest = canonical_sha256(body)
    body["payload_sha256"] = digest
    return validate_receipt(body)


def validate_receipt(
    obj: NormalizedReceipt | Mapping[str, Any] | str | bytes,
    *,
    verify_digest: bool = True,
) -> NormalizedReceipt:
    """Validate a normalized receipt against receipt.v1, power provenance, and OPSEC."""
    schema = load_receipt_schema()
    if (
        schema.get("properties", {}).get("schema_version", {}).get("const")
        != RECEIPT_SCHEMA_VERSION
    ):
        raise ContractValidationError("bundled receipt schema version mismatch")

    data = obj.to_dict() if isinstance(obj, NormalizedReceipt) else dict(_unwrap_payload(obj))
    if set(data.keys()) != _RECEIPT_KEYS:
        raise ContractValidationError("receipt keys do not match exact v1 schema")

    assert_opsec_clean(data, label="receipt")

    if data["schema_version"] != RECEIPT_SCHEMA_VERSION or not isinstance(
        data["schema_version"], str
    ):
        raise ContractValidationError("unsupported receipt schema_version")

    receipt_id = data["receipt_id"]
    if not isinstance(receipt_id, str) or not _RECEIPT_ID_RE.fullmatch(receipt_id):
        raise ContractValidationError(f"invalid receipt_id: {receipt_id!r}")

    producer = data["producer"]
    if not isinstance(producer, str) or not _PROJECT_ID_RE.fullmatch(producer):
        raise ContractValidationError(f"invalid producer: {producer!r}")

    workload_id = data["workload_id"]
    if not isinstance(workload_id, str) or not _WORKLOAD_ID_RE.fullmatch(workload_id):
        raise ContractValidationError(f"invalid workload_id: {workload_id!r}")

    source_schema = data["source_schema"]
    if not isinstance(source_schema, str) or not source_schema or len(source_schema) > 128:
        raise ContractValidationError("invalid source_schema")

    schema_generation = data["schema_generation"]
    if not isinstance(schema_generation, str) or schema_generation not in ALLOWED_GENERATIONS:
        raise ContractValidationError(f"invalid schema_generation: {schema_generation!r}")

    legacy_adapted = _require_bool(data["legacy_adapted"], "legacy_adapted")
    if schema_generation == "previous_v0_legacy" and not legacy_adapted:
        raise ContractValidationError("previous_v0_legacy receipts must set legacy_adapted=True")

    status = data["status"]
    if not isinstance(status, str) or status not in ALLOWED_RECEIPT_STATUSES:
        raise ContractValidationError(f"invalid receipt status: {status!r}")

    synthetic = _require_bool(data["synthetic"], "synthetic")
    execution_mode = data["execution_mode"]
    if not isinstance(execution_mode, str) or execution_mode not in ALLOWED_EXECUTION_MODES:
        raise ContractValidationError(f"invalid execution_mode: {execution_mode!r}")

    if producer in {"boylenet-grid", "boylenet-ups-thermal-safety"} and (
        execution_mode != "simulation_only"
    ):
        raise SafetyViolationError(
            f"{producer} receipts must have execution_mode='simulation_only'"
        )

    timestamp_utc = data["timestamp_utc"]
    if timestamp_utc is not None:
        timestamp_utc = _validate_utc_timestamp(timestamp_utc)

    raw_metrics = data["metrics"]
    if not isinstance(raw_metrics, Mapping):
        raise ContractValidationError("metrics must be an object")
    metrics: dict[str, float | int | str | bool] = {}
    for k, v in raw_metrics.items():
        if not isinstance(k, str) or not k:
            raise ContractValidationError("metric keys must be non-empty strings")
        if isinstance(v, (bool, str)) or is_exact_int(v):
            metrics[k] = v
        elif is_finite_number(v):
            metrics[k] = float(v)
        else:
            raise ContractValidationError(f"metric {k!r} must be finite number, int, str, or bool")

    raw_power = data["power_provenance"]
    if not isinstance(raw_power, (list, tuple)):
        raise ContractValidationError("power_provenance must be an array")
    power_entries: list[PowerProvenance] = []
    for idx, entry in enumerate(raw_power):
        if not isinstance(entry, Mapping) or set(entry.keys()) != _POWER_KEYS:
            raise ContractValidationError(f"power_provenance[{idx}] keys mismatch")
        includes_wall = _require_bool(
            entry["includes_wall_overhead"],
            f"power_provenance[{idx}].includes_wall_overhead",
        )
        prov = build_power_provenance(
            entry["meter_source"],
            includes_wall_overhead=includes_wall,
            power_w=entry["power_w"],
            energy_j=entry["energy_j"],
            duration_s=entry["duration_s"],
        )
        if entry["provenance_class"] != prov.provenance_class:
            raise ContractValidationError(f"power_provenance[{idx}] provenance_class mismatch")
        power_entries.append(prov)

    payload_sha256 = data["payload_sha256"]
    if not isinstance(payload_sha256, str) or not _SHA256_RE.fullmatch(payload_sha256):
        raise ContractValidationError("payload_sha256 must be lowercase 64-char hex")

    notes = data["notes"]
    if not isinstance(notes, str) or len(notes) > 512:
        raise ContractValidationError("notes must be a string <= 512 chars")

    if verify_digest:
        body = {k: v for k, v in data.items() if k != "payload_sha256"}
        expected_digest = canonical_sha256(body)
        if payload_sha256 != expected_digest:
            raise ContractValidationError("payload_sha256 digest verification failed")

    return NormalizedReceipt(
        receipt_id=receipt_id,
        producer=producer,
        workload_id=workload_id,
        source_schema=source_schema,
        schema_generation=schema_generation,
        legacy_adapted=legacy_adapted,
        status=status,
        synthetic=synthetic,
        execution_mode=execution_mode,
        timestamp_utc=timestamp_utc,
        metrics=metrics,
        power_provenance=tuple(power_entries),
        payload_sha256=payload_sha256,
        notes=notes,
        schema_version=RECEIPT_SCHEMA_VERSION,
    )
