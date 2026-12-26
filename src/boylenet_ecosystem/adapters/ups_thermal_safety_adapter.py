"""Fail-closed simulation-only adapter joining UPS surge, Peukert rebalance, and thermal twin plans.

Capability ID: ``boylenet.safety.ups_thermal.v1``.

Pure Python standard library with zero sibling-repository imports. Joins three
independent read-only advisory feeds into a single fail-closed safety envelope:

1. ``flight-recorder`` multi-UPS surge / runtime-cliff / power-thermal evidence
2. ``grid`` simulation-only multi-UPS Peukert rebalance plan
3. ``thermal-digital-twin`` predictive thermal admission plan (85.0 C ceiling)

Strictly enforces at validation time and inside ``UnifiedSafetyEnvelope.__post_init__``:

* ``simulation_only is True``
* ``live_actuator_writes == 0``
* ``live_clearance_granted is False``
* ``speculative_credit_w == 0.0``
* ``read_only is True``

Rejects NaN/Inf, stale or future-skewed telemetry, duplicate feeds or duplicate
entity IDs, forged clearance, non-zero actuator writes, loosened thermal ceilings,
and inconsistent feasibility with ``SafetyEnvelopeViolationError``. Never silently
passes and never weakens ``boylenet-grid``'s simulation-only safety boundary.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from boylenet_ecosystem.contracts import (
    CapabilityManifest,
    ContractValidationError,
    NormalizedReceipt,
    PowerProvenance,
    SafetyViolationError,
    SideEffectFlags,
    build_power_provenance,
    classify_schema_version,
    make_receipt,
)
from boylenet_ecosystem.discovery import PeerStatus
from boylenet_ecosystem.opsec import OpsecViolationError, assert_opsec_clean
from boylenet_ecosystem.strict_json import (
    StrictJSONError,
    canonical_sha256,
    is_exact_int,
    is_finite_number,
    strict_loads,
)

UPS_THERMAL_SAFETY_CAPABILITY_ID: Final[str] = "boylenet.safety.ups_thermal.v1"
IMMUTABLE_THERMAL_CEILING_C: Final[float] = 85.0
DEFAULT_MAX_STALENESS_S: Final[float] = 120.0
MAX_ALLOWED_STALENESS_S: Final[float] = 120.0
DEFAULT_MAX_CLOCK_SKEW_S: Final[float] = 30.0
MAX_SAFE_UPS_LOAD_PCT: Final[float] = 80.0
MIN_RUNTIME_FLOOR_S: Final[float] = 60.0
MIN_EPOCH_S: Final[float] = 1_577_836_800.0
MAX_EPOCH_S: Final[float] = 4_102_444_800.0

ALLOWED_FEED_ROLES: Final[frozenset[str]] = frozenset(
    {"flight_recorder_evidence", "grid_rebalance_plan", "thermal_admission_plan"}
)
ALLOWED_ANOMALY_SEVERITIES: Final[frozenset[str]] = frozenset(
    {"critical", "high", "warning", "info"}
)
ALWAYS_HOLD_ANOMALY_CODES: Final[frozenset[str]] = frozenset(
    {
        "THERMAL_THRESHOLD_BREACH",
        "FROZEN_TELEMETRY_SENSOR",
        "KILL_SLA_BREACH",
        "MANUAL_PWM_FAN_LOCK",
        "UPS_RUNTIME_CLIFF",
        "CROSS_DOMAIN_POWER_THERMAL_COUPLE",
    }
)
SAFE_UPS_BANK_STATUS_SETS: Final[frozenset[frozenset[str]]] = frozenset(
    {
        frozenset({"OL"}),
        frozenset({"OL", "CHRG"}),
    }
)
ALLOWED_REBALANCE_STATUSES: Final[frozenset[str]] = frozenset(
    {"ALREADY_FEASIBLE", "REBALANCED", "INFEASIBLE"}
)
ALLOWED_THERMAL_ADMISSIONS: Final[frozenset[str]] = frozenset({"ADMIT", "HOLD", "DEFER", "SHED"})
ALLOWED_ENVELOPE_DECISIONS: Final[frozenset[str]] = frozenset(
    {"ADMIT_ADVISORY_SIMULATED", "HOLD_ADVISORY_SIMULATED"}
)

_ALLOWED_BUNDLE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "schema",
        "workload_id",
        "simulation_only",
        "live_actuator_writes",
        "live_clearance_granted",
        "speculative_credit_w",
        "read_only",
        "now_epoch_s",
        "max_staleness_s",
        "flight_recorder_evidence",
        "grid_rebalance_plan",
        "thermal_admission_plan",
        "synthetic",
        "timestamp_utc",
    }
)
_ALLOWED_FR_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "bundle_id",
        "captured_epoch_s",
        "audit_chain_verified",
        "ups_banks",
        "anomalies",
        "simulation_only",
        "live_actuator_writes",
        "live_clearance_granted",
        "synthetic",
    }
)
_ALLOWED_GRID_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "plan_id",
        "captured_epoch_s",
        "simulation_only",
        "live_actuator_writes",
        "live_clearance_granted",
        "speculative_credit_w",
        "feasible",
        "status",
        "min_runtime_floor_s",
        "polling_lag_margin_s",
        "ups_projections",
        "moves",
        "synthetic",
    }
)
_ALLOWED_THERMAL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "plan_id",
        "captured_epoch_s",
        "simulation_only",
        "live_actuator_writes",
        "live_clearance_granted",
        "die_ceiling_c",
        "horizon_s",
        "host_decisions",
        "synthetic",
    }
)

UPS_THERMAL_SAFETY_CAPABILITY: Final[CapabilityManifest] = CapabilityManifest(
    project_id="boylenet-ups-thermal-safety",
    version="2.6.0",
    role="power_admission",
    execution_mode="simulation_only",
    side_effects=SideEffectFlags(
        network_egress=False,
        live_hardware_mutation=False,
        subprocess_execution=False,
    ),
    consumes_schemas=(UPS_THERMAL_SAFETY_CAPABILITY_ID, "grid.policy.1.0.0"),
    produces_schemas=(UPS_THERMAL_SAFETY_CAPABILITY_ID, "boylenet.ecosystem.receipt.v1"),
    power_meter_sources=("wall_ups",),
    legacy_adapted=False,
    source_schema=UPS_THERMAL_SAFETY_CAPABILITY_ID,
    notes=(
        "Fail-closed read-only safety envelope joining flight-recorder multi-UPS "
        "evidence, Grid Peukert rebalance plan, and thermal-digital-twin admission."
    ),
)


class SafetyEnvelopeViolationError(SafetyViolationError):
    """Typed fail-closed error raised on any UPS/thermal safety envelope violation."""


def _is_neg_zero(value: Any) -> bool:
    return isinstance(value, float) and value == 0.0 and math.copysign(1.0, value) < 0.0


def _assert_zero_actuator_simulation_boundary(
    obj: Mapping[str, Any],
    *,
    label: str,
    require_explicit: bool,
    require_speculative_credit: bool = False,
    require_read_only: bool = False,
) -> None:
    """Strictly enforce simulation_only=True, live_actuator_writes==0, live_clearance=False."""
    if (require_explicit or "simulation_only" in obj) and obj.get("simulation_only") is not True:
        raise SafetyEnvelopeViolationError(
            f"{label}: simulation_only must be strictly True "
            f"(got {obj.get('simulation_only')!r})"
        )

    if require_explicit or "live_actuator_writes" in obj:
        writes = obj.get("live_actuator_writes")
        if not is_exact_int(writes) or writes != 0:
            raise SafetyEnvelopeViolationError(
                f"{label}: live_actuator_writes must be exact integer 0 (got {writes!r})"
            )

    if (require_explicit or "live_clearance_granted" in obj) and (
        obj.get("live_clearance_granted") is not False
    ):
        raise SafetyEnvelopeViolationError(
            f"{label}: live_clearance_granted must be strictly False "
            f"(got {obj.get('live_clearance_granted')!r})"
        )

    if require_speculative_credit or "speculative_credit_w" in obj:
        if "speculative_credit_w" not in obj:
            raise SafetyEnvelopeViolationError(
                f"{label}: speculative_credit_w is required and must be exact 0.0"
            )
        credit = obj["speculative_credit_w"]
        if isinstance(credit, bool) or not is_finite_number(credit) or float(credit) != 0.0:
            raise SafetyEnvelopeViolationError(
                f"{label}: speculative_credit_w must be exact 0.0 (got {credit!r})"
            )
        if _is_neg_zero(credit):
            raise SafetyEnvelopeViolationError(f"{label}: speculative_credit_w cannot be -0.0")

    if (require_read_only or "read_only" in obj) and obj.get("read_only") is not True:
        raise SafetyEnvelopeViolationError(
            f"{label}: read_only must be strictly True (got {obj.get('read_only')!r})"
        )

    if "live_side_effects" in obj and obj["live_side_effects"] is not False:
        raise SafetyEnvelopeViolationError(
            f"{label}: live_side_effects must be strictly False "
            f"(got {obj['live_side_effects']!r})"
        )

    if "live_hardware_mutation" in obj and obj["live_hardware_mutation"] is not False:
        raise SafetyEnvelopeViolationError(
            f"{label}: live_hardware_mutation must be strictly False "
            f"(got {obj['live_hardware_mutation']!r})"
        )


def _assert_recursive_safety_boundary(
    value: Any,
    label: str,
    *,
    _depth: int = 0,
) -> None:
    """Reject forbidden live/actuator/clearance overrides anywhere in nested objects."""
    if _depth > 64:
        raise SafetyEnvelopeViolationError(f"{label}: nesting depth exceeded")
    if isinstance(value, Mapping):
        _assert_zero_actuator_simulation_boundary(
            value,
            label=label,
            require_explicit=False,
            require_speculative_credit=False,
            require_read_only=False,
        )
        for key, item in value.items():
            if not isinstance(key, str):
                raise SafetyEnvelopeViolationError(f"{label}: object keys must be strings")
            _assert_recursive_safety_boundary(item, f"{label}.{key}", _depth=_depth + 1)
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_recursive_safety_boundary(item, f"{label}[{idx}]", _depth=_depth + 1)


def _assert_all_numbers_finite(value: Any, label: str, *, _depth: int = 0) -> None:
    if _depth > 64:
        raise SafetyEnvelopeViolationError(f"{label}: nesting depth exceeded")
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not is_finite_number(value):
            raise SafetyEnvelopeViolationError(f"{label}: non-finite numeric value rejected")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_all_numbers_finite(item, f"{label}[{idx}]", _depth=_depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SafetyEnvelopeViolationError(f"{label}: object keys must be strings")
            _assert_all_numbers_finite(item, f"{label}.{key}", _depth=_depth + 1)
        return
    raise SafetyEnvelopeViolationError(
        f"{label}: unsupported value type {type(value).__name__}"
    )


def _decode(raw: Mapping[str, Any] | str | bytes, label: str) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        try:
            parsed = strict_loads(raw)
        except StrictJSONError as exc:
            raise SafetyEnvelopeViolationError(f"{label}: strict JSON rejected: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise SafetyEnvelopeViolationError(f"{label}: root must be a JSON object")
        return parsed
    if isinstance(raw, Mapping):
        return raw
    raise SafetyEnvelopeViolationError(f"{label}: must be a mapping or strict JSON")


def _require_non_empty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise SafetyEnvelopeViolationError(f"{field} must be a non-empty string <= 128 chars")
    return value


def _require_non_neg_float(value: Any, field: str) -> float:
    if not is_finite_number(value) or float(value) < 0.0:
        raise SafetyEnvelopeViolationError(f"{field} must be a non-negative finite number")
    return float(value)


def _require_pos_float(value: Any, field: str) -> float:
    if not is_finite_number(value) or float(value) <= 0.0:
        raise SafetyEnvelopeViolationError(f"{field} must be a positive finite number")
    return float(value)


def _require_bounded_staleness(value: Any, field: str = "max_staleness_s") -> float:
    staleness_f = _require_pos_float(value, field)
    if staleness_f > MAX_ALLOWED_STALENESS_S:
        raise SafetyEnvelopeViolationError(
            f"{field} ({staleness_f}) exceeds immutable freshness ceiling "
            f"{MAX_ALLOWED_STALENESS_S} s"
        )
    return staleness_f


def _require_bounded_clock_skew(value: Any, field: str = "max_clock_skew_s") -> float:
    skew_f = _require_non_neg_float(value, field)
    if skew_f > DEFAULT_MAX_CLOCK_SKEW_S:
        raise SafetyEnvelopeViolationError(
            f"{field} ({skew_f}) exceeds immutable clock skew ceiling "
            f"{DEFAULT_MAX_CLOCK_SKEW_S} s"
        )
    return skew_f


def _require_valid_epoch(value: Any, field: str) -> float:
    epoch_f = _require_non_neg_float(value, field)
    if epoch_f < MIN_EPOCH_S or epoch_f > MAX_EPOCH_S:
        raise SafetyEnvelopeViolationError(
            f"{field} ({epoch_f}) out of valid epoch bounds [{MIN_EPOCH_S}, {MAX_EPOCH_S}]"
        )
    return epoch_f


def _check_freshness(
    captured_epoch_s: Any,
    *,
    now_epoch_s: float,
    max_staleness_s: float,
    max_clock_skew_s: float,
    label: str,
) -> float:
    captured = _require_valid_epoch(captured_epoch_s, f"{label}.captured_epoch_s")
    age_s = now_epoch_s - captured
    if age_s > max_staleness_s:
        raise SafetyEnvelopeViolationError(
            f"{label}: stale telemetry rejected (age_s={age_s:.3f} > max={max_staleness_s:.3f})"
        )
    if age_s < -max_clock_skew_s:
        raise SafetyEnvelopeViolationError(
            f"{label}: future-skewed telemetry rejected "
            f"(skew_s={-age_s:.3f} > max={max_clock_skew_s:.3f})"
        )
    return max(0.0, age_s)


@dataclass(frozen=True, slots=True)
class UnifiedSafetyEnvelope:
    """Immutable fail-closed read-only safety envelope across UPS, Grid, and Thermal Twin."""

    schema_version: str
    workload_id: str
    decision: str
    decision_reasons: tuple[str, ...]
    simulation_only: bool = True
    live_actuator_writes: int = 0
    live_clearance_granted: bool = False
    speculative_credit_w: float = 0.0
    read_only: bool = True
    now_epoch_s: float = 0.0
    max_staleness_s: float = DEFAULT_MAX_STALENESS_S
    max_feed_age_s: float = 0.0
    ups_bank_count: int = 0
    total_ups_realpower_w: float = 0.0
    max_ups_load_pct: float = 0.0
    unsafe_ups_bank_count: int = 0
    min_observed_ups_runtime_s: float = 0.0
    min_peukert_runtime_after_s: float = 0.0
    required_runtime_floor_s: float = 0.0
    grid_feasible: bool = False
    grid_status: str = "INFEASIBLE"
    advisory_move_count: int = 0
    critical_anomaly_count: int = 0
    uncontained_surge_count: int = 0
    runtime_cliff_count: int = 0
    audit_chain_verified: bool = False
    thermal_die_ceiling_c: float = IMMUTABLE_THERMAL_CEILING_C
    max_predicted_die_c: float = 0.0
    min_thermal_headroom_c: float = 0.0
    thermal_host_count: int = 0
    admitted_thermal_hosts: int = 0
    total_admitted_slots: int = 0
    envelope_sha256: str = ""
    receipt: NormalizedReceipt | None = None

    def __post_init__(self) -> None:
        if self.simulation_only is not True:
            raise SafetyEnvelopeViolationError(
                "UnifiedSafetyEnvelope requires simulation_only is True"
            )
        if not is_exact_int(self.live_actuator_writes) or self.live_actuator_writes != 0:
            raise SafetyEnvelopeViolationError(
                "UnifiedSafetyEnvelope requires live_actuator_writes == 0"
            )
        if self.live_clearance_granted is not False:
            raise SafetyEnvelopeViolationError(
                "UnifiedSafetyEnvelope requires live_clearance_granted is False"
            )
        if (
            isinstance(self.speculative_credit_w, bool)
            or not is_finite_number(self.speculative_credit_w)
            or float(self.speculative_credit_w) != 0.0
            or _is_neg_zero(self.speculative_credit_w)
        ):
            raise SafetyEnvelopeViolationError(
                "UnifiedSafetyEnvelope requires speculative_credit_w == 0.0"
            )
        if self.read_only is not True:
            raise SafetyEnvelopeViolationError("UnifiedSafetyEnvelope requires read_only is True")
        if (
            not isinstance(self.schema_version, str)
            or self.schema_version != UPS_THERMAL_SAFETY_CAPABILITY_ID
        ):
            raise SafetyEnvelopeViolationError(
                f"invalid envelope schema_version: {self.schema_version!r}"
            )
        _require_non_empty_str(self.workload_id, "workload_id")
        if self.decision not in ALLOWED_ENVELOPE_DECISIONS:
            raise SafetyEnvelopeViolationError(f"invalid envelope decision: {self.decision!r}")
        if (
            not isinstance(self.decision_reasons, tuple)
            or not self.decision_reasons
            or not all(isinstance(r, str) and r.strip() for r in self.decision_reasons)
        ):
            raise SafetyEnvelopeViolationError(
                "decision_reasons must be a non-empty tuple of non-empty strings"
            )
        if not isinstance(self.grid_feasible, bool):
            raise SafetyEnvelopeViolationError("grid_feasible must be a boolean")
        if not isinstance(self.grid_status, str) or self.grid_status not in (
            ALLOWED_REBALANCE_STATUSES
        ):
            raise SafetyEnvelopeViolationError(f"invalid grid_status: {self.grid_status!r}")
        if not isinstance(self.audit_chain_verified, bool):
            raise SafetyEnvelopeViolationError("audit_chain_verified must be a boolean")
        if not isinstance(self.envelope_sha256, str):
            raise SafetyEnvelopeViolationError("envelope_sha256 must be a string")
        if self.receipt is not None and self.receipt.execution_mode != "simulation_only":
            raise SafetyEnvelopeViolationError(
                "UnifiedSafetyEnvelope receipt must have execution_mode='simulation_only'"
            )

        for count_name, count_val in (
            ("ups_bank_count", self.ups_bank_count),
            ("unsafe_ups_bank_count", self.unsafe_ups_bank_count),
            ("advisory_move_count", self.advisory_move_count),
            ("critical_anomaly_count", self.critical_anomaly_count),
            ("uncontained_surge_count", self.uncontained_surge_count),
            ("runtime_cliff_count", self.runtime_cliff_count),
            ("thermal_host_count", self.thermal_host_count),
            ("admitted_thermal_hosts", self.admitted_thermal_hosts),
            ("total_admitted_slots", self.total_admitted_slots),
        ):
            if not is_exact_int(count_val) or count_val < 0:
                raise SafetyEnvelopeViolationError(
                    f"{count_name} must be a non-negative integer (got {count_val!r})"
                )

        if (
            not is_finite_number(self.thermal_die_ceiling_c)
            or float(self.thermal_die_ceiling_c) <= 0.0
            or float(self.thermal_die_ceiling_c) > IMMUTABLE_THERMAL_CEILING_C
        ):
            raise SafetyEnvelopeViolationError(
                f"thermal_die_ceiling_c must be in (0.0, {IMMUTABLE_THERMAL_CEILING_C}] C"
            )
        for field_name, val in (
            ("now_epoch_s", self.now_epoch_s),
            ("max_staleness_s", self.max_staleness_s),
            ("max_feed_age_s", self.max_feed_age_s),
            ("total_ups_realpower_w", self.total_ups_realpower_w),
            ("max_ups_load_pct", self.max_ups_load_pct),
            ("min_observed_ups_runtime_s", self.min_observed_ups_runtime_s),
            ("min_peukert_runtime_after_s", self.min_peukert_runtime_after_s),
            ("required_runtime_floor_s", self.required_runtime_floor_s),
            ("max_predicted_die_c", self.max_predicted_die_c),
            ("min_thermal_headroom_c", self.min_thermal_headroom_c),
        ):
            if not is_finite_number(val):
                raise SafetyEnvelopeViolationError(f"{field_name} must be finite")

        for non_neg_name, non_neg_val in (
            ("now_epoch_s", self.now_epoch_s),
            ("max_feed_age_s", self.max_feed_age_s),
            ("total_ups_realpower_w", self.total_ups_realpower_w),
            ("max_ups_load_pct", self.max_ups_load_pct),
            ("min_observed_ups_runtime_s", self.min_observed_ups_runtime_s),
            ("min_peukert_runtime_after_s", self.min_peukert_runtime_after_s),
            ("required_runtime_floor_s", self.required_runtime_floor_s),
            ("max_predicted_die_c", self.max_predicted_die_c),
        ):
            if float(non_neg_val) < 0.0:
                raise SafetyEnvelopeViolationError(f"{non_neg_name} cannot be negative")

        if float(self.now_epoch_s) < MIN_EPOCH_S or float(self.now_epoch_s) > MAX_EPOCH_S:
            raise SafetyEnvelopeViolationError(
                f"now_epoch_s ({self.now_epoch_s}) out of valid epoch bounds "
                f"[{MIN_EPOCH_S}, {MAX_EPOCH_S}]"
            )
        if float(self.required_runtime_floor_s) < MIN_RUNTIME_FLOOR_S:
            raise SafetyEnvelopeViolationError(
                f"required_runtime_floor_s ({self.required_runtime_floor_s}) below immutable "
                f"minimum floor {MIN_RUNTIME_FLOOR_S} s"
            )
        if float(self.max_staleness_s) <= 0.0 or float(self.max_staleness_s) > (
            MAX_ALLOWED_STALENESS_S
        ):
            raise SafetyEnvelopeViolationError(
                f"max_staleness_s must be in (0.0, {MAX_ALLOWED_STALENESS_S}] s"
            )
        if float(self.max_feed_age_s) > float(self.max_staleness_s):
            raise SafetyEnvelopeViolationError(
                f"max_feed_age_s ({self.max_feed_age_s}) exceeds "
                f"max_staleness_s ({self.max_staleness_s})"
            )
        if float(self.max_ups_load_pct) > 200.0:
            raise SafetyEnvelopeViolationError("max_ups_load_pct out of range [0, 200]")

        # Reject contradictory field pairs unconditionally.
        if self.grid_feasible and self.grid_status == "INFEASIBLE":
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: grid_feasible=True with grid_status='INFEASIBLE'"
            )
        if not self.grid_feasible and self.grid_status != "INFEASIBLE":
            raise SafetyEnvelopeViolationError(
                f"contradictory envelope: grid_feasible=False with grid_status={self.grid_status!r}"
            )
        if not self.grid_feasible and self.advisory_move_count > 0:
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: grid_feasible=False with advisory_move_count > 0"
            )
        if self.grid_feasible and float(self.required_runtime_floor_s) <= 0.0:
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: grid_feasible=True requires required_runtime_floor_s > 0"
            )
        if self.grid_feasible and (
            float(self.min_peukert_runtime_after_s) < float(self.required_runtime_floor_s) - 1e-6
        ):
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: grid_feasible=True with "
                "min_peukert_runtime_after_s < required_runtime_floor_s"
            )
        if self.unsafe_ups_bank_count > self.ups_bank_count:
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: unsafe_ups_bank_count > ups_bank_count"
            )
        if (
            self.ups_bank_count > 0
            and float(self.max_ups_load_pct) >= MAX_SAFE_UPS_LOAD_PCT
            and self.unsafe_ups_bank_count == 0
        ):
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: max_ups_load_pct >= 80.0 with unsafe_ups_bank_count == 0"
            )
        if self.admitted_thermal_hosts > self.thermal_host_count:
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: admitted_thermal_hosts > thermal_host_count"
            )
        if self.admitted_thermal_hosts == 0 and self.total_admitted_slots > 0:
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: admitted_thermal_hosts == 0 with total_admitted_slots > 0"
            )
        if self.admitted_thermal_hosts > 0 and self.total_admitted_slots == 0:
            raise SafetyEnvelopeViolationError(
                "contradictory envelope: admitted_thermal_hosts > 0 with total_admitted_slots == 0"
            )
        if self.thermal_host_count > 0:
            expected_headroom = float(self.thermal_die_ceiling_c) - float(self.max_predicted_die_c)
            if abs(float(self.min_thermal_headroom_c) - expected_headroom) > 0.06:
                raise SafetyEnvelopeViolationError(
                    "contradictory envelope: min_thermal_headroom_c disagrees with "
                    "thermal_die_ceiling_c - max_predicted_die_c"
                )

        # Re-derive required hold conditions and expected decision from envelope state so
        # dataclasses.replace() cannot forge ADMIT_ADVISORY_SIMULATED on unsafe state.
        required_holds: list[str] = []
        if not self.audit_chain_verified:
            required_holds.append("audit_chain_unverified")
        if self.ups_bank_count <= 0:
            required_holds.append("no_ups_banks")
        if self.critical_anomaly_count > 0:
            required_holds.append("critical_anomaly_detected")
        if self.uncontained_surge_count > 0:
            required_holds.append("uncontained_ups_load_surge")
        if self.runtime_cliff_count > 0:
            required_holds.append("ups_runtime_cliff_detected")
        if (
            self.unsafe_ups_bank_count > 0
            or float(self.max_ups_load_pct) >= MAX_SAFE_UPS_LOAD_PCT
        ):
            required_holds.append("unsafe_ups_bank_state")
        if (
            float(self.required_runtime_floor_s) <= 0.0
            or float(self.min_observed_ups_runtime_s) <= 0.0
            or float(self.min_observed_ups_runtime_s)
            < float(self.required_runtime_floor_s) - 1e-6
        ):
            required_holds.append("ups_bank_runtime_below_floor")
        if not self.grid_feasible:
            required_holds.append("grid_rebalance_infeasible")
        if float(self.min_peukert_runtime_after_s) < float(self.required_runtime_floor_s) - 1e-6:
            required_holds.append("peukert_runtime_below_floor")
        if (
            self.thermal_host_count <= 0
            or self.admitted_thermal_hosts == 0
            or self.total_admitted_slots == 0
        ):
            required_holds.append("thermal_zero_admitted_slots")
        if (
            float(self.max_predicted_die_c) >= float(self.thermal_die_ceiling_c)
            or float(self.min_thermal_headroom_c) <= 0.0
        ):
            required_holds.append("thermal_ceiling_exceeded")

        expected_decision = (
            "HOLD_ADVISORY_SIMULATED" if required_holds else "ADMIT_ADVISORY_SIMULATED"
        )
        if self.decision != expected_decision:
            raise SafetyEnvelopeViolationError(
                f"UnifiedSafetyEnvelope decision {self.decision!r} contradicts envelope state "
                f"(expected {expected_decision!r}; required_holds={required_holds})"
            )
        if expected_decision == "HOLD_ADVISORY_SIMULATED" and any(
            r.strip() == "all_safety_gates_satisfied" for r in self.decision_reasons
        ):
            raise SafetyEnvelopeViolationError(
                "HOLD_ADVISORY_SIMULATED envelope cannot claim 'all_safety_gates_satisfied'"
            )
        if expected_decision == "ADMIT_ADVISORY_SIMULATED" and (
            self.decision_reasons != ("all_safety_gates_satisfied",)
        ):
            raise SafetyEnvelopeViolationError(
                "ADMIT_ADVISORY_SIMULATED envelope cannot carry hold reasons and must have "
                "decision_reasons=('all_safety_gates_satisfied',)"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workload_id": self.workload_id,
            "decision": self.decision,
            "decision_reasons": list(self.decision_reasons),
            "safety": {
                "simulation_only": self.simulation_only,
                "live_actuator_writes": self.live_actuator_writes,
                "live_clearance_granted": self.live_clearance_granted,
                "speculative_credit_w": self.speculative_credit_w,
                "read_only": self.read_only,
            },
            "now_epoch_s": round(self.now_epoch_s, 3),
            "max_staleness_s": round(self.max_staleness_s, 3),
            "max_feed_age_s": round(self.max_feed_age_s, 3),
            "ups_bank_count": self.ups_bank_count,
            "total_ups_realpower_w": round(self.total_ups_realpower_w, 3),
            "max_ups_load_pct": round(self.max_ups_load_pct, 3),
            "unsafe_ups_bank_count": self.unsafe_ups_bank_count,
            "min_observed_ups_runtime_s": round(self.min_observed_ups_runtime_s, 3),
            "min_peukert_runtime_after_s": round(self.min_peukert_runtime_after_s, 3),
            "required_runtime_floor_s": round(self.required_runtime_floor_s, 3),
            "grid_feasible": self.grid_feasible,
            "grid_status": self.grid_status,
            "advisory_move_count": self.advisory_move_count,
            "critical_anomaly_count": self.critical_anomaly_count,
            "uncontained_surge_count": self.uncontained_surge_count,
            "runtime_cliff_count": self.runtime_cliff_count,
            "audit_chain_verified": self.audit_chain_verified,
            "thermal_die_ceiling_c": round(self.thermal_die_ceiling_c, 3),
            "max_predicted_die_c": round(self.max_predicted_die_c, 3),
            "min_thermal_headroom_c": round(self.min_thermal_headroom_c, 3),
            "thermal_host_count": self.thermal_host_count,
            "admitted_thermal_hosts": self.admitted_thermal_hosts,
            "total_admitted_slots": self.total_admitted_slots,
            "envelope_sha256": self.envelope_sha256,
            "receipt": None if self.receipt is None else self.receipt.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class UpsThermalSafetyOutcome:
    """Optional capability resolution result for ``boylenet.safety.ups_thermal.v1``."""

    capability_id: str
    peer_status: PeerStatus
    available: bool
    envelope: UnifiedSafetyEnvelope | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "peer_status": str(self.peer_status),
            "available": self.available,
            "envelope": None if self.envelope is None else self.envelope.to_dict(),
            "reason": self.reason,
        }


def _validate_flight_recorder_feed(
    fr: Mapping[str, Any],
    *,
    now_epoch_s: float,
    max_staleness_s: float,
    max_clock_skew_s: float,
) -> tuple[
    float,
    dict[str, float],
    dict[str, float],
    dict[str, str],
    float,
    int,
    int,
    int,
    bool,
    int,
    int,
    int,
    int,
]:
    unknown = set(fr.keys()) - _ALLOWED_FR_KEYS
    if unknown:
        raise SafetyEnvelopeViolationError(
            f"flight_recorder_evidence unexpected keys: {sorted(unknown)}"
        )
    _assert_all_numbers_finite(fr, "flight_recorder_evidence")
    _assert_zero_actuator_simulation_boundary(
        fr, label="flight_recorder_evidence", require_explicit=True
    )
    _assert_recursive_safety_boundary(fr, "flight_recorder_evidence")
    age_s = _check_freshness(
        fr.get("captured_epoch_s"),
        now_epoch_s=now_epoch_s,
        max_staleness_s=max_staleness_s,
        max_clock_skew_s=max_clock_skew_s,
        label="flight_recorder_evidence",
    )
    audit_verified = fr.get("audit_chain_verified")
    if not isinstance(audit_verified, bool):
        raise SafetyEnvelopeViolationError(
            "flight_recorder_evidence.audit_chain_verified must be a boolean"
        )

    raw_banks = fr.get("ups_banks")
    if not isinstance(raw_banks, list) or not raw_banks:
        raise SafetyEnvelopeViolationError(
            "flight_recorder_evidence.ups_banks must be a non-empty list"
        )
    ups_power_by_id: dict[str, float] = {}
    ups_runtime_by_id: dict[str, float] = {}
    ups_circuit_by_id: dict[str, str] = {}
    low_battery_banks = 0
    unsafe_status_banks = 0
    overloaded_banks = 0
    unsafe_ups_bank_count = 0
    max_ups_load_pct = 0.0
    for idx, bank in enumerate(raw_banks):
        if not isinstance(bank, Mapping):
            raise SafetyEnvelopeViolationError(f"ups_banks[{idx}] must be an object")
        ups_id = _require_non_empty_str(bank.get("ups_id"), f"ups_banks[{idx}].ups_id").strip()
        if ups_id in ups_power_by_id:
            raise SafetyEnvelopeViolationError(
                f"duplicate ups_id feed in flight_recorder_evidence: {ups_id!r}"
            )
        circuit_id = _require_non_empty_str(
            bank.get("circuit_id"), f"ups_banks[{idx}].circuit_id"
        ).strip()
        realpower_w = _require_non_neg_float(
            bank.get("realpower_w"), f"ups_banks[{idx}].realpower_w"
        )
        load_pct = _require_non_neg_float(bank.get("load_pct"), f"ups_banks[{idx}].load_pct")
        if load_pct > 200.0:
            raise SafetyEnvelopeViolationError(f"ups_banks[{idx}].load_pct out of range [0, 200]")
        runtime_s = _require_non_neg_float(bank.get("runtime_s"), f"ups_banks[{idx}].runtime_s")
        bank_status = _require_non_empty_str(bank.get("status"), f"ups_banks[{idx}].status")
        raw_tokens = bank_status.strip().upper().split()
        token_set = frozenset(raw_tokens)
        status_safe = token_set in SAFE_UPS_BANK_STATUS_SETS and len(raw_tokens) == len(token_set)
        load_safe = load_pct < MAX_SAFE_UPS_LOAD_PCT

        ups_power_by_id[ups_id] = realpower_w
        ups_runtime_by_id[ups_id] = runtime_s
        ups_circuit_by_id[ups_id] = circuit_id
        max_ups_load_pct = max(max_ups_load_pct, load_pct)
        if "LB" in token_set:
            low_battery_banks += 1
        if not status_safe:
            unsafe_status_banks += 1
        if not load_safe:
            overloaded_banks += 1
        if not status_safe or not load_safe:
            unsafe_ups_bank_count += 1

    if "anomalies" not in fr or not isinstance(fr["anomalies"], list):
        raise SafetyEnvelopeViolationError(
            "flight_recorder_evidence.anomalies is required and must be a list"
        )
    raw_anomalies = fr["anomalies"]
    seen_anomalies: set[str] = set()
    critical_count = 0
    uncontained_surges = 0
    runtime_cliffs = low_battery_banks
    power_thermal_couples = 0
    for idx, anom in enumerate(raw_anomalies):
        if not isinstance(anom, Mapping):
            raise SafetyEnvelopeViolationError(f"anomalies[{idx}] must be an object")
        aid = _require_non_empty_str(
            anom.get("anomaly_id"), f"anomalies[{idx}].anomaly_id"
        ).strip()
        if aid in seen_anomalies:
            raise SafetyEnvelopeViolationError(
                f"duplicate anomaly_id in flight_recorder_evidence: {aid!r}"
            )
        seen_anomalies.add(aid)
        code = _require_non_empty_str(anom.get("code"), f"anomalies[{idx}].code").strip().upper()
        severity = anom.get("severity")
        if not isinstance(severity, str) or severity not in ALLOWED_ANOMALY_SEVERITIES:
            raise SafetyEnvelopeViolationError(f"anomalies[{idx}].severity invalid: {severity!r}")
        _require_non_empty_str(anom.get("target"), f"anomalies[{idx}].target")
        if severity in {"critical", "high"} or code in ALWAYS_HOLD_ANOMALY_CODES:
            critical_count += 1
        if code == "UPS_RUNTIME_CLIFF":
            runtime_cliffs += 1
        if code == "CROSS_DOMAIN_POWER_THERMAL_COUPLE":
            power_thermal_couples += 1
        if code == "UPS_LOAD_SURGE_ABORT":
            abort_verified = anom.get("abort_verified", False)
            if not isinstance(abort_verified, bool):
                raise SafetyEnvelopeViolationError(
                    f"anomalies[{idx}].abort_verified must be a boolean"
                )
            if not abort_verified:
                uncontained_surges += 1

    return (
        age_s,
        ups_power_by_id,
        ups_runtime_by_id,
        ups_circuit_by_id,
        max_ups_load_pct,
        unsafe_status_banks,
        overloaded_banks,
        unsafe_ups_bank_count,
        audit_verified,
        critical_count,
        uncontained_surges,
        runtime_cliffs,
        power_thermal_couples,
    )


def _validate_grid_rebalance_feed(
    grid: Mapping[str, Any],
    *,
    now_epoch_s: float,
    max_staleness_s: float,
    max_clock_skew_s: float,
    expected_ups_circuits: Mapping[str, str],
) -> tuple[float, bool, str, float, float, int]:
    unknown = set(grid.keys()) - _ALLOWED_GRID_KEYS
    if unknown:
        raise SafetyEnvelopeViolationError(
            f"grid_rebalance_plan unexpected keys: {sorted(unknown)}"
        )
    _assert_all_numbers_finite(grid, "grid_rebalance_plan")
    _assert_zero_actuator_simulation_boundary(
        grid,
        label="grid_rebalance_plan",
        require_explicit=True,
        require_speculative_credit=True,
    )
    _assert_recursive_safety_boundary(grid, "grid_rebalance_plan")
    age_s = _check_freshness(
        grid.get("captured_epoch_s"),
        now_epoch_s=now_epoch_s,
        max_staleness_s=max_staleness_s,
        max_clock_skew_s=max_clock_skew_s,
        label="grid_rebalance_plan",
    )

    feasible = grid.get("feasible")
    if not isinstance(feasible, bool):
        raise SafetyEnvelopeViolationError("grid_rebalance_plan.feasible must be a boolean")
    status = grid.get("status")
    if not isinstance(status, str) or status not in ALLOWED_REBALANCE_STATUSES:
        raise SafetyEnvelopeViolationError(f"grid_rebalance_plan.status invalid: {status!r}")
    if feasible and status == "INFEASIBLE":
        raise SafetyEnvelopeViolationError(
            "grid_rebalance_plan contradicts feasible=True with status='INFEASIBLE'"
        )
    if not feasible and status != "INFEASIBLE":
        raise SafetyEnvelopeViolationError(
            f"grid_rebalance_plan contradicts feasible=False with status={status!r}"
        )

    min_floor_s = _require_pos_float(
        grid.get("min_runtime_floor_s"), "grid_rebalance_plan.min_runtime_floor_s"
    )
    if min_floor_s < MIN_RUNTIME_FLOOR_S:
        raise SafetyEnvelopeViolationError(
            f"grid_rebalance_plan.min_runtime_floor_s ({min_floor_s}) below immutable "
            f"minimum floor {MIN_RUNTIME_FLOOR_S} s"
        )
    lag_margin_s = _require_non_neg_float(
        grid.get("polling_lag_margin_s"), "grid_rebalance_plan.polling_lag_margin_s"
    )
    required_runtime_s = min_floor_s + lag_margin_s

    raw_projs = grid.get("ups_projections")
    if not isinstance(raw_projs, list) or not raw_projs:
        raise SafetyEnvelopeViolationError(
            "grid_rebalance_plan.ups_projections must be a non-empty list"
        )
    seen_ups: set[str] = set()
    min_peukert_after_s = math.inf
    for idx, proj in enumerate(raw_projs):
        if not isinstance(proj, Mapping):
            raise SafetyEnvelopeViolationError(f"ups_projections[{idx}] must be an object")
        ups_id = _require_non_empty_str(
            proj.get("ups_id"), f"ups_projections[{idx}].ups_id"
        ).strip()
        if ups_id in seen_ups:
            raise SafetyEnvelopeViolationError(
                f"duplicate ups_id feed in grid_rebalance_plan: {ups_id!r}"
            )
        seen_ups.add(ups_id)
        circuit_id = _require_non_empty_str(
            proj.get("circuit_id"), f"ups_projections[{idx}].circuit_id"
        ).strip()
        if ups_id in expected_ups_circuits and circuit_id != expected_ups_circuits[ups_id]:
            raise SafetyEnvelopeViolationError(
                f"grid_rebalance_plan ups_projections[{idx}] circuit_id mismatch for "
                f"{ups_id!r}: grid={circuit_id!r} != flight_recorder="
                f"{expected_ups_circuits[ups_id]!r}"
            )
        _require_non_neg_float(proj.get("before_w"), f"ups_projections[{idx}].before_w")
        after_w = _require_non_neg_float(proj.get("after_w"), f"ups_projections[{idx}].after_w")
        cap_w = _require_pos_float(
            proj.get("voltage_sag_derated_cap_w"),
            f"ups_projections[{idx}].voltage_sag_derated_cap_w",
        )
        runtime_after_s = _require_non_neg_float(
            proj.get("peukert_runtime_after_s"),
            f"ups_projections[{idx}].peukert_runtime_after_s",
        )
        if feasible and after_w > cap_w + 1e-6:
            raise SafetyEnvelopeViolationError(
                f"grid_rebalance_plan forged feasible=True: {ups_id!r} after_w ({after_w}) "
                f"> voltage_sag_derated_cap_w ({cap_w})"
            )
        if feasible and runtime_after_s < required_runtime_s - 1e-6:
            raise SafetyEnvelopeViolationError(
                f"grid_rebalance_plan forged feasible=True: {ups_id!r} peukert_runtime_after_s "
                f"({runtime_after_s}) < required floor ({required_runtime_s})"
            )
        min_peukert_after_s = min(min_peukert_after_s, runtime_after_s)

    missing_ups = sorted(set(expected_ups_circuits) - seen_ups)
    if missing_ups:
        raise SafetyEnvelopeViolationError(
            f"grid_rebalance_plan omits flight-recorder UPS bank(s): {missing_ups}"
        )

    raw_moves = grid.get("moves", [])
    if not isinstance(raw_moves, list):
        raise SafetyEnvelopeViolationError("grid_rebalance_plan.moves must be a list")
    if not feasible and raw_moves:
        raise SafetyEnvelopeViolationError(
            "grid_rebalance_plan with feasible=False must not propose moves"
        )
    seen_loads: set[str] = set()
    for idx, move in enumerate(raw_moves):
        if not isinstance(move, Mapping):
            raise SafetyEnvelopeViolationError(f"moves[{idx}] must be an object")
        load_id = _require_non_empty_str(move.get("load_id"), f"moves[{idx}].load_id").strip()
        if load_id in seen_loads:
            raise SafetyEnvelopeViolationError(
                f"duplicate load_id in grid_rebalance_plan.moves: {load_id!r}"
            )
        seen_loads.add(load_id)
        from_ups = _require_non_empty_str(
            move.get("from_ups_id"), f"moves[{idx}].from_ups_id"
        ).strip()
        to_ups = _require_non_empty_str(
            move.get("to_ups_id"), f"moves[{idx}].to_ups_id"
        ).strip()
        if from_ups not in seen_ups or to_ups not in seen_ups:
            raise SafetyEnvelopeViolationError(
                f"moves[{idx}] references unknown UPS id ({from_ups!r} -> {to_ups!r})"
            )

    return age_s, feasible, status, min_peukert_after_s, required_runtime_s, len(raw_moves)


def _validate_thermal_admission_feed(
    thermal: Mapping[str, Any],
    *,
    now_epoch_s: float,
    max_staleness_s: float,
    max_clock_skew_s: float,
) -> tuple[float, float, float, float, int, int, int]:
    unknown = set(thermal.keys()) - _ALLOWED_THERMAL_KEYS
    if unknown:
        raise SafetyEnvelopeViolationError(
            f"thermal_admission_plan unexpected keys: {sorted(unknown)}"
        )
    _assert_all_numbers_finite(thermal, "thermal_admission_plan")
    _assert_zero_actuator_simulation_boundary(
        thermal, label="thermal_admission_plan", require_explicit=True
    )
    _assert_recursive_safety_boundary(thermal, "thermal_admission_plan")
    age_s = _check_freshness(
        thermal.get("captured_epoch_s"),
        now_epoch_s=now_epoch_s,
        max_staleness_s=max_staleness_s,
        max_clock_skew_s=max_clock_skew_s,
        label="thermal_admission_plan",
    )

    die_ceiling_c = _require_pos_float(
        thermal.get("die_ceiling_c"), "thermal_admission_plan.die_ceiling_c"
    )
    if die_ceiling_c > IMMUTABLE_THERMAL_CEILING_C:
        raise SafetyEnvelopeViolationError(
            f"thermal_admission_plan.die_ceiling_c ({die_ceiling_c}) exceeds immutable "
            f"{IMMUTABLE_THERMAL_CEILING_C} C safety ceiling"
        )
    _require_pos_float(thermal.get("horizon_s"), "thermal_admission_plan.horizon_s")

    raw_decisions = thermal.get("host_decisions")
    if not isinstance(raw_decisions, list) or not raw_decisions:
        raise SafetyEnvelopeViolationError(
            "thermal_admission_plan.host_decisions must be a non-empty list"
        )
    seen_hosts: set[str] = set()
    max_die_c = -math.inf
    min_headroom_c = math.inf
    admitted_hosts = 0
    total_admitted_slots = 0
    max_host_age_s = age_s

    for idx, dec in enumerate(raw_decisions):
        if not isinstance(dec, Mapping):
            raise SafetyEnvelopeViolationError(f"host_decisions[{idx}] must be an object")
        host_id = _require_non_empty_str(
            dec.get("host_id"), f"host_decisions[{idx}].host_id"
        ).strip()
        if host_id in seen_hosts:
            raise SafetyEnvelopeViolationError(
                f"duplicate host_id feed in thermal_admission_plan: {host_id!r}"
            )
        seen_hosts.add(host_id)
        admission = dec.get("admission")
        if not isinstance(admission, str) or admission not in ALLOWED_THERMAL_ADMISSIONS:
            raise SafetyEnvelopeViolationError(
                f"host_decisions[{idx}].admission invalid: {admission!r}"
            )
        admitted_slots = dec.get("admitted_slots")
        max_slots = dec.get("max_slots")
        if not is_exact_int(max_slots) or max_slots <= 0 or max_slots > 1024:
            raise SafetyEnvelopeViolationError(
                f"host_decisions[{idx}].max_slots must be int in [1, 1024]"
            )
        if not is_exact_int(admitted_slots) or admitted_slots < 0 or admitted_slots > max_slots:
            raise SafetyEnvelopeViolationError(
                f"host_decisions[{idx}].admitted_slots must be int in [0, {max_slots}]"
            )
        sample_age_s = _require_non_neg_float(
            dec.get("sample_age_s"), f"host_decisions[{idx}].sample_age_s"
        )
        effective_sample_age_s = age_s + sample_age_s
        if sample_age_s > max_staleness_s or effective_sample_age_s > max_staleness_s:
            raise SafetyEnvelopeViolationError(
                f"thermal_admission_plan host {host_id!r} stale sample rejected "
                f"(plan_age_s={age_s:.3f} + sample_age_s={sample_age_s:.3f} = "
                f"{effective_sample_age_s:.3f} > max={max_staleness_s:.3f})"
            )
        max_host_age_s = max(max_host_age_s, effective_sample_age_s)

        pred_die_c = _require_non_neg_float(
            dec.get("predicted_peak_die_c"), f"host_decisions[{idx}].predicted_peak_die_c"
        )
        headroom_c = dec.get("headroom_c")
        if not is_finite_number(headroom_c):
            raise SafetyEnvelopeViolationError(
                f"host_decisions[{idx}].headroom_c must be a finite number"
            )
        headroom_f = float(headroom_c)
        expected_headroom = die_ceiling_c - pred_die_c
        if abs(headroom_f - expected_headroom) > 0.05:
            raise SafetyEnvelopeViolationError(
                f"host_decisions[{idx}] headroom_c ({headroom_f}) disagrees with "
                f"die_ceiling_c - predicted_peak_die_c ({expected_headroom:.3f})"
            )
        if admission == "ADMIT":
            if pred_die_c >= die_ceiling_c or headroom_f <= 0.0:
                raise SafetyEnvelopeViolationError(
                    f"thermal_admission_plan forged ADMIT for {host_id!r}: "
                    f"predicted_peak_die_c ({pred_die_c}) >= ceiling ({die_ceiling_c}) "
                    f"or non-positive headroom ({headroom_f})"
                )
            if admitted_slots <= 0:
                raise SafetyEnvelopeViolationError(
                    f"thermal_admission_plan forged ADMIT for {host_id!r} with 0 admitted_slots"
                )
            admitted_hosts += 1
            total_admitted_slots += admitted_slots
        elif admitted_slots > 0:
            raise SafetyEnvelopeViolationError(
                f"thermal_admission_plan forged {admission} for {host_id!r} with "
                f"non-zero admitted_slots ({admitted_slots})"
            )
        max_die_c = max(max_die_c, pred_die_c)
        min_headroom_c = min(min_headroom_c, headroom_f)

    return (
        max_host_age_s,
        die_ceiling_c,
        max_die_c,
        min_headroom_c,
        len(seen_hosts),
        admitted_hosts,
        total_admitted_slots,
    )


def join_ups_thermal_safety_envelope(
    flight_recorder_evidence: Mapping[str, Any] | str | bytes,
    grid_rebalance_plan: Mapping[str, Any] | str | bytes,
    thermal_admission_plan: Mapping[str, Any] | str | bytes,
    *,
    now_epoch_s: float,
    max_staleness_s: float = DEFAULT_MAX_STALENESS_S,
    max_clock_skew_s: float = DEFAULT_MAX_CLOCK_SKEW_S,
    workload_id: str = "ups-thermal-safety-envelope",
    timestamp_utc: str | None = None,
) -> UnifiedSafetyEnvelope:
    """Join flight-recorder, Grid Peukert rebalance, and Thermal Twin plans fail-closed."""
    now_f = _require_valid_epoch(now_epoch_s, "now_epoch_s")
    staleness_f = _require_bounded_staleness(max_staleness_s, "max_staleness_s")
    skew_f = _require_bounded_clock_skew(max_clock_skew_s, "max_clock_skew_s")
    wl_id = _require_non_empty_str(workload_id, "workload_id")

    fr = _decode(flight_recorder_evidence, "flight_recorder_evidence")
    grid = _decode(grid_rebalance_plan, "grid_rebalance_plan")
    thermal = _decode(thermal_admission_plan, "thermal_admission_plan")

    assert_opsec_clean(fr, label="flight_recorder_evidence")
    assert_opsec_clean(grid, label="grid_rebalance_plan")
    assert_opsec_clean(thermal, label="thermal_admission_plan")

    (
        fr_age_s,
        ups_power_by_id,
        ups_runtime_by_id,
        ups_circuit_by_id,
        max_ups_load_pct,
        unsafe_status_banks,
        overloaded_banks,
        unsafe_ups_bank_count,
        audit_verified,
        critical_count,
        uncontained_surges,
        runtime_cliffs,
        power_thermal_couples,
    ) = _validate_flight_recorder_feed(
        fr,
        now_epoch_s=now_f,
        max_staleness_s=staleness_f,
        max_clock_skew_s=skew_f,
    )
    (
        grid_age_s,
        grid_feasible,
        grid_status,
        min_peukert_after_s,
        required_runtime_s,
        advisory_move_count,
    ) = _validate_grid_rebalance_feed(
        grid,
        now_epoch_s=now_f,
        max_staleness_s=staleness_f,
        max_clock_skew_s=skew_f,
        expected_ups_circuits=ups_circuit_by_id,
    )
    (
        thermal_age_s,
        die_ceiling_c,
        max_die_c,
        min_headroom_c,
        thermal_host_count,
        admitted_thermal_hosts,
        total_admitted_slots,
    ) = _validate_thermal_admission_feed(
        thermal,
        now_epoch_s=now_f,
        max_staleness_s=staleness_f,
        max_clock_skew_s=skew_f,
    )

    min_observed_ups_runtime_s = min(ups_runtime_by_id.values())

    hold_reasons: list[str] = []
    if not audit_verified:
        hold_reasons.append("audit_chain_unverified")
    if critical_count > 0:
        hold_reasons.append("critical_anomaly_detected")
    if uncontained_surges > 0:
        hold_reasons.append("uncontained_ups_load_surge")
    if runtime_cliffs > 0:
        hold_reasons.append("ups_runtime_cliff_detected")
    if power_thermal_couples > 0:
        hold_reasons.append("cross_domain_power_thermal_couple")
    if unsafe_status_banks > 0:
        hold_reasons.append("unsafe_ups_bank_status")
    if overloaded_banks > 0:
        hold_reasons.append("ups_bank_load_exceeds_safe_threshold")
    if (
        min_observed_ups_runtime_s <= 0.0
        or min_observed_ups_runtime_s < required_runtime_s - 1e-6
    ):
        hold_reasons.append("ups_bank_runtime_below_floor")
    if not grid_feasible:
        hold_reasons.append("grid_rebalance_infeasible")
    if min_peukert_after_s < required_runtime_s - 1e-6:
        hold_reasons.append("peukert_runtime_below_floor")
    if admitted_thermal_hosts == 0 or total_admitted_slots == 0:
        hold_reasons.append("thermal_zero_admitted_slots")
    if max_die_c >= die_ceiling_c or min_headroom_c <= 0.0:
        hold_reasons.append("thermal_ceiling_exceeded")

    decision = "HOLD_ADVISORY_SIMULATED" if hold_reasons else "ADMIT_ADVISORY_SIMULATED"
    reasons = tuple(hold_reasons) if hold_reasons else ("all_safety_gates_satisfied",)
    max_feed_age_s = max(fr_age_s, grid_age_s, thermal_age_s)
    total_ups_w = sum(ups_power_by_id.values())

    power_entries: tuple[PowerProvenance, ...] = tuple(
        build_power_provenance(
            "wall_ups",
            includes_wall_overhead=True,
            power_w=ups_power_by_id[ups_id],
        )
        for ups_id in sorted(ups_power_by_id)
    )

    receipt = make_receipt(
        receipt_id=f"ups-thermal:{wl_id}",
        producer="boylenet-ups-thermal-safety",
        workload_id=wl_id,
        source_schema=UPS_THERMAL_SAFETY_CAPABILITY_ID,
        schema_generation="current_v1",
        legacy_adapted=False,
        status="simulated",
        synthetic=True,
        execution_mode="simulation_only",
        timestamp_utc=timestamp_utc,
        metrics={
            "decision": decision,
            "simulation_only": True,
            "live_actuator_writes": 0,
            "live_clearance_granted": False,
            "speculative_credit_w": 0.0,
            "read_only": True,
            "ups_bank_count": len(ups_power_by_id),
            "total_ups_realpower_w": round(total_ups_w, 3),
            "max_ups_load_pct": round(max_ups_load_pct, 3),
            "unsafe_ups_bank_count": unsafe_ups_bank_count,
            "min_observed_ups_runtime_s": round(min_observed_ups_runtime_s, 3),
            "min_peukert_runtime_after_s": round(min_peukert_after_s, 3),
            "required_runtime_floor_s": round(required_runtime_s, 3),
            "grid_feasible": grid_feasible,
            "advisory_move_count": advisory_move_count,
            "critical_anomaly_count": critical_count,
            "audit_chain_verified": audit_verified,
            "thermal_die_ceiling_c": round(die_ceiling_c, 3),
            "max_predicted_die_c": round(max_die_c, 3),
            "total_admitted_slots": total_admitted_slots,
        },
        power_provenance=power_entries,
        notes=(
            "Fail-closed read-only UPS+Grid+Thermal safety envelope "
            "(simulation_only=True, live_actuator_writes=0, live_clearance_granted=False)."
        ),
    )

    envelope_body = {
        "schema_version": UPS_THERMAL_SAFETY_CAPABILITY_ID,
        "workload_id": wl_id,
        "decision": decision,
        "decision_reasons": list(reasons),
        "simulation_only": True,
        "live_actuator_writes": 0,
        "live_clearance_granted": False,
        "speculative_credit_w": 0.0,
        "read_only": True,
        "fr_sha256": canonical_sha256(fr),
        "grid_sha256": canonical_sha256(grid),
        "thermal_sha256": canonical_sha256(thermal),
        "receipt_sha256": receipt.payload_sha256,
    }
    envelope_sha256 = canonical_sha256(envelope_body)

    return UnifiedSafetyEnvelope(
        schema_version=UPS_THERMAL_SAFETY_CAPABILITY_ID,
        workload_id=wl_id,
        decision=decision,
        decision_reasons=reasons,
        simulation_only=True,
        live_actuator_writes=0,
        live_clearance_granted=False,
        speculative_credit_w=0.0,
        read_only=True,
        now_epoch_s=now_f,
        max_staleness_s=staleness_f,
        max_feed_age_s=max_feed_age_s,
        ups_bank_count=len(ups_power_by_id),
        total_ups_realpower_w=total_ups_w,
        max_ups_load_pct=max_ups_load_pct,
        unsafe_ups_bank_count=unsafe_ups_bank_count,
        min_observed_ups_runtime_s=min_observed_ups_runtime_s,
        min_peukert_runtime_after_s=min_peukert_after_s,
        required_runtime_floor_s=required_runtime_s,
        grid_feasible=grid_feasible,
        grid_status=grid_status,
        advisory_move_count=advisory_move_count,
        critical_anomaly_count=critical_count,
        uncontained_surge_count=uncontained_surges,
        runtime_cliff_count=runtime_cliffs,
        audit_chain_verified=audit_verified,
        thermal_die_ceiling_c=die_ceiling_c,
        max_predicted_die_c=max_die_c,
        min_thermal_headroom_c=min_headroom_c,
        thermal_host_count=thermal_host_count,
        admitted_thermal_hosts=admitted_thermal_hosts,
        total_admitted_slots=total_admitted_slots,
        envelope_sha256=envelope_sha256,
        receipt=receipt,
    )


def join_tagged_safety_feeds(
    feeds: Sequence[Mapping[str, Any]],
    *,
    now_epoch_s: float,
    max_staleness_s: float = DEFAULT_MAX_STALENESS_S,
    max_clock_skew_s: float = DEFAULT_MAX_CLOCK_SKEW_S,
    workload_id: str = "ups-thermal-safety-envelope",
    timestamp_utc: str | None = None,
) -> UnifiedSafetyEnvelope:
    """Join tagged ``(feed_role, payload)`` records, failing closed on duplicates or omissions."""
    if isinstance(feeds, (str, bytes)) or not isinstance(feeds, Sequence):
        raise SafetyEnvelopeViolationError("feeds must be a sequence of tagged feed objects")
    by_role: dict[str, Mapping[str, Any]] = {}
    for idx, entry in enumerate(feeds):
        if not isinstance(entry, Mapping):
            raise SafetyEnvelopeViolationError(f"feeds[{idx}] must be a mapping")
        role = entry.get("feed_role")
        if not isinstance(role, str) or role not in ALLOWED_FEED_ROLES:
            raise SafetyEnvelopeViolationError(f"feeds[{idx}].feed_role invalid: {role!r}")
        if role in by_role:
            raise SafetyEnvelopeViolationError(f"duplicate safety feed rejected: {role!r}")
        payload = entry.get("payload")
        if not isinstance(payload, Mapping):
            raise SafetyEnvelopeViolationError(f"feeds[{idx}].payload must be a mapping")
        by_role[role] = payload

    missing = sorted(ALLOWED_FEED_ROLES - set(by_role))
    if missing:
        raise SafetyEnvelopeViolationError(f"missing required safety feed(s): {missing}")

    return join_ups_thermal_safety_envelope(
        by_role["flight_recorder_evidence"],
        by_role["grid_rebalance_plan"],
        by_role["thermal_admission_plan"],
        now_epoch_s=now_epoch_s,
        max_staleness_s=max_staleness_s,
        max_clock_skew_s=max_clock_skew_s,
        workload_id=workload_id,
        timestamp_utc=timestamp_utc,
    )


def adapt_ups_thermal_safety_bundle(
    raw: Mapping[str, Any] | str | bytes,
    *,
    now_epoch_s: float | None = None,
    max_staleness_s: float | None = None,
) -> UnifiedSafetyEnvelope:
    """Validate a combined ``boylenet.safety.ups_thermal.v1`` bundle fail-closed."""
    data = _decode(raw, "ups_thermal_safety_bundle")
    assert_opsec_clean(data, label="ups_thermal_safety_bundle")
    unknown = set(data.keys()) - _ALLOWED_BUNDLE_KEYS
    if unknown:
        raise SafetyEnvelopeViolationError(
            f"ups_thermal_safety_bundle unexpected keys: {sorted(unknown)}"
        )
    classify_schema_version(data, family_hint="safety.ups_thermal")
    _assert_zero_actuator_simulation_boundary(
        data,
        label="ups_thermal_safety_bundle",
        require_explicit=True,
        require_speculative_credit=True,
        require_read_only=True,
    )
    _assert_recursive_safety_boundary(data, "ups_thermal_safety_bundle")

    if "now_epoch_s" in data:
        _require_valid_epoch(data["now_epoch_s"], "ups_thermal_safety_bundle.now_epoch_s")
    resolved_now = data.get("now_epoch_s") if now_epoch_s is None else now_epoch_s
    payload_stale: float | None = None
    if "max_staleness_s" in data:
        payload_stale = _require_bounded_staleness(
            data["max_staleness_s"], "ups_thermal_safety_bundle.max_staleness_s"
        )
    if max_staleness_s is not None:
        caller_stale = _require_bounded_staleness(max_staleness_s, "max_staleness_s")
        resolved_stale = (
            min(caller_stale, payload_stale) if payload_stale is not None else caller_stale
        )
    else:
        resolved_stale = DEFAULT_MAX_STALENESS_S if payload_stale is None else payload_stale
    if resolved_now is None:
        raise SafetyEnvelopeViolationError("ups_thermal_safety_bundle requires now_epoch_s")
    if "flight_recorder_evidence" not in data:
        raise SafetyEnvelopeViolationError("missing flight_recorder_evidence")
    if "grid_rebalance_plan" not in data:
        raise SafetyEnvelopeViolationError("missing grid_rebalance_plan")
    if "thermal_admission_plan" not in data:
        raise SafetyEnvelopeViolationError("missing thermal_admission_plan")

    raw_ts = data.get("timestamp_utc")
    if raw_ts is not None and not isinstance(raw_ts, str):
        raise SafetyEnvelopeViolationError("timestamp_utc must be a string or null")

    return join_ups_thermal_safety_envelope(
        data["flight_recorder_evidence"],
        data["grid_rebalance_plan"],
        data["thermal_admission_plan"],
        now_epoch_s=_require_valid_epoch(resolved_now, "now_epoch_s"),
        max_staleness_s=resolved_stale,
        workload_id=_require_non_empty_str(
            data.get("workload_id", "ups-thermal-safety-envelope"),
            "workload_id",
        ),
        timestamp_utc=raw_ts,
    )


def consume_optional_ups_thermal_safety(
    flight_recorder_evidence: Mapping[str, Any] | str | bytes | None,
    grid_rebalance_plan: Mapping[str, Any] | str | bytes | None,
    thermal_admission_plan: Mapping[str, Any] | str | bytes | None,
    *,
    now_epoch_s: float,
    max_staleness_s: float = DEFAULT_MAX_STALENESS_S,
    workload_id: str = "ups-thermal-safety-envelope",
) -> UpsThermalSafetyOutcome:
    """Optionally consume UPS+Grid+Thermal feeds, degrading cleanly only when all are absent."""
    present = {
        "flight_recorder_evidence": flight_recorder_evidence is not None,
        "grid_rebalance_plan": grid_rebalance_plan is not None,
        "thermal_admission_plan": thermal_admission_plan is not None,
    }
    if not any(present.values()):
        return UpsThermalSafetyOutcome(
            capability_id=UPS_THERMAL_SAFETY_CAPABILITY_ID,
            peer_status=PeerStatus.COULD_NOT_LOOK,
            available=False,
            envelope=None,
            reason="safety_peers_absent",
        )
    if not all(present.values()):
        missing = ",".join(sorted(name for name, ok in present.items() if not ok))
        return UpsThermalSafetyOutcome(
            capability_id=UPS_THERMAL_SAFETY_CAPABILITY_ID,
            peer_status=PeerStatus.REJECTED,
            available=False,
            envelope=None,
            reason=f"incomplete_safety_feeds:{missing}",
        )
    if (
        flight_recorder_evidence is None
        or grid_rebalance_plan is None
        or thermal_admission_plan is None
    ):
        return UpsThermalSafetyOutcome(
            capability_id=UPS_THERMAL_SAFETY_CAPABILITY_ID,
            peer_status=PeerStatus.REJECTED,
            available=False,
            envelope=None,
            reason="incomplete_safety_feeds",
        )
    try:
        envelope = join_ups_thermal_safety_envelope(
            flight_recorder_evidence,
            grid_rebalance_plan,
            thermal_admission_plan,
            now_epoch_s=now_epoch_s,
            max_staleness_s=max_staleness_s,
            workload_id=workload_id,
        )
    except OpsecViolationError:
        return UpsThermalSafetyOutcome(
            capability_id=UPS_THERMAL_SAFETY_CAPABILITY_ID,
            peer_status=PeerStatus.REJECTED,
            available=False,
            envelope=None,
            reason="opsec_gate_rejected",
        )
    except (SafetyViolationError, ContractValidationError, StrictJSONError) as exc:
        return UpsThermalSafetyOutcome(
            capability_id=UPS_THERMAL_SAFETY_CAPABILITY_ID,
            peer_status=PeerStatus.REJECTED,
            available=False,
            envelope=None,
            reason=f"safety_envelope_rejected:{type(exc).__name__}",
        )
    return UpsThermalSafetyOutcome(
        capability_id=UPS_THERMAL_SAFETY_CAPABILITY_ID,
        peer_status=PeerStatus.DISCOVERED,
        available=True,
        envelope=envelope,
        reason="ok",
    )


def ups_thermal_synthetic_fixtures(
    *,
    now_epoch_s: float = 1_798_174_860.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return OPSEC-clean synthetic ``(flight_recorder, grid_rebalance, thermal_twin)`` fixtures."""
    captured = now_epoch_s - 15.0
    flight_recorder: dict[str, Any] = {
        "schema_version": "boylenet.flight_recorder.ups_evidence.v1",
        "bundle_id": "synthetic-multi-ups-replay",
        "captured_epoch_s": captured,
        "audit_chain_verified": True,
        "simulation_only": True,
        "live_actuator_writes": 0,
        "live_clearance_granted": False,
        "ups_banks": [
            {
                "ups_id": "ups-bank-a",
                "circuit_id": "circuit-15a",
                "load_pct": 38.0,
                "realpower_w": 342.0,
                "runtime_s": 960.0,
                "status": "OL",
            },
            {
                "ups_id": "ups-bank-b",
                "circuit_id": "circuit-20a",
                "load_pct": 44.0,
                "realpower_w": 528.0,
                "runtime_s": 780.0,
                "status": "OL",
            },
        ],
        "anomalies": [
            {
                "anomaly_id": "anom-surge-contained",
                "code": "UPS_LOAD_SURGE_ABORT",
                "severity": "warning",
                "target": "ups-bank-b",
                "offset_s": 120,
                "abort_verified": True,
            }
        ],
        "synthetic": True,
    }
    grid_rebalance: dict[str, Any] = {
        "schema_version": "boylenet.grid.rebalance_plan.v1",
        "plan_id": "synthetic-peukert-plan",
        "captured_epoch_s": captured,
        "simulation_only": True,
        "live_actuator_writes": 0,
        "live_clearance_granted": False,
        "speculative_credit_w": 0.0,
        "feasible": True,
        "status": "REBALANCED",
        "min_runtime_floor_s": 300.0,
        "polling_lag_margin_s": 15.0,
        "ups_projections": [
            {
                "ups_id": "ups-bank-a",
                "circuit_id": "circuit-15a",
                "before_w": 342.0,
                "after_w": 462.0,
                "voltage_sag_derated_cap_w": 1_368.0,
                "peukert_runtime_after_s": 680.0,
            },
            {
                "ups_id": "ups-bank-b",
                "circuit_id": "circuit-20a",
                "before_w": 528.0,
                "after_w": 408.0,
                "voltage_sag_derated_cap_w": 1_824.0,
                "peukert_runtime_after_s": 940.0,
            },
        ],
        "moves": [
            {
                "load_id": "wl-01",
                "from_ups_id": "ups-bank-b",
                "to_ups_id": "ups-bank-a",
                "mode": "LIVE_REDUNDANT_PSU",
            }
        ],
        "synthetic": True,
    }
    thermal_plan: dict[str, Any] = {
        "schema_version": "boylenet.thermal_twin.admission_plan.v1",
        "plan_id": "synthetic-predictive-recovery",
        "captured_epoch_s": captured,
        "simulation_only": True,
        "live_actuator_writes": 0,
        "live_clearance_granted": False,
        "die_ceiling_c": IMMUTABLE_THERMAL_CEILING_C,
        "horizon_s": 120.0,
        "host_decisions": [
            {
                "host_id": "node-01",
                "admission": "ADMIT",
                "admitted_slots": 2,
                "max_slots": 4,
                "predicted_peak_die_c": 74.5,
                "headroom_c": 10.5,
                "sample_age_s": 15.0,
                "reason": "predictive_headroom_ok",
            },
            {
                "host_id": "node-02",
                "admission": "ADMIT",
                "admitted_slots": 3,
                "max_slots": 4,
                "predicted_peak_die_c": 71.0,
                "headroom_c": 14.0,
                "sample_age_s": 15.0,
                "reason": "predictive_headroom_ok",
            },
        ],
        "synthetic": True,
    }
    return flight_recorder, grid_rebalance, thermal_plan


__all__ = [
    "ALLOWED_ANOMALY_SEVERITIES",
    "ALLOWED_ENVELOPE_DECISIONS",
    "ALLOWED_FEED_ROLES",
    "ALLOWED_REBALANCE_STATUSES",
    "ALLOWED_THERMAL_ADMISSIONS",
    "ALWAYS_HOLD_ANOMALY_CODES",
    "DEFAULT_MAX_CLOCK_SKEW_S",
    "DEFAULT_MAX_STALENESS_S",
    "IMMUTABLE_THERMAL_CEILING_C",
    "MAX_ALLOWED_STALENESS_S",
    "MAX_EPOCH_S",
    "MAX_SAFE_UPS_LOAD_PCT",
    "MIN_EPOCH_S",
    "MIN_RUNTIME_FLOOR_S",
    "SAFE_UPS_BANK_STATUS_SETS",
    "UPS_THERMAL_SAFETY_CAPABILITY",
    "UPS_THERMAL_SAFETY_CAPABILITY_ID",
    "SafetyEnvelopeViolationError",
    "UnifiedSafetyEnvelope",
    "UpsThermalSafetyOutcome",
    "adapt_ups_thermal_safety_bundle",
    "consume_optional_ups_thermal_safety",
    "join_tagged_safety_feeds",
    "join_ups_thermal_safety_envelope",
    "ups_thermal_synthetic_fixtures",
]
