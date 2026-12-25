"""Standalone simulation-only adapter for ``boylenet-grid`` policies and dry-run admission."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

from boylenet_ecosystem.contracts import (
    CapabilityManifest,
    ContractValidationError,
    NormalizedReceipt,
    SafetyViolationError,
    SideEffectFlags,
    build_power_provenance,
    classify_schema_version,
    make_receipt,
)
from boylenet_ecosystem.opsec import assert_opsec_clean
from boylenet_ecosystem.strict_json import is_exact_int, is_finite_number, strict_loads

GRID_CAPABILITY: Final[CapabilityManifest] = CapabilityManifest(
    project_id="boylenet-grid",
    version="0.1.0",
    role="power_admission",
    execution_mode="simulation_only",
    side_effects=SideEffectFlags(
        network_egress=False,
        live_hardware_mutation=False,
        subprocess_execution=False,
    ),
    consumes_schemas=("atlas.v1", "grid.policy.1.0.0"),
    produces_schemas=("boylenet.ecosystem.receipt.v1",),
    power_meter_sources=("wall_ups", "redfish_psu", "rapl_psys", "rapl_pkg", "nvml_board"),
    legacy_adapted=False,
    source_schema="grid.policy.1.0.0",
    notes=(
        "Strictly simulation_only dry-run power admission; rejects live broker/enforced hooks."
    ),
)


@dataclass(frozen=True, slots=True)
class GridAdmissionResult:
    """Pure dry-run power admission outcome."""

    decision: str
    policy_id: str
    job_id: str
    circuit_id: str | None
    projected_w: float
    effective_cap_w: float
    receipt: NormalizedReceipt


def _decode(raw: Mapping[str, Any] | str | bytes, label: str) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        parsed = strict_loads(raw)
        if not isinstance(parsed, Mapping):
            raise ContractValidationError(f"{label} root must be an object")
        return parsed
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError(f"{label} must be a mapping or strict JSON")


ALLOWED_GRID_INTEGRATIONS: Final[frozenset[str]] = frozenset(
    {
        "prometheus",
        "alertmanager",
        "nut_notify",
        "kubernetes_webhook",
        "systemd_broker",
        "relay_hook",
    }
)
ALLOWED_RELAY_HOOK_SAFE_MODES: Final[frozenset[str]] = frozenset({"disabled", "advisory"})


def _assert_simulation_policy_safe(policy: Mapping[str, Any]) -> bool:
    if "execution_mode" in policy and policy["execution_mode"] != "simulation_only":
        raise SafetyViolationError(
            f"boylenet-grid policy forbids execution_mode={policy['execution_mode']!r}; "
            "must be 'simulation_only'"
        )

    defaults = policy.get("defaults")
    if not isinstance(defaults, Mapping):
        raise SafetyViolationError(
            "boylenet-grid policy requires defaults object with shadow_mode=True"
        )
    shadow_mode = defaults.get("shadow_mode")
    if shadow_mode is not True:
        raise SafetyViolationError(
            f"boylenet-grid policy requires defaults.shadow_mode=True strictly; got {shadow_mode!r}"
        )

    if "chaos_profile" in policy:
        chaos = policy["chaos_profile"]
        if not isinstance(chaos, Mapping):
            raise SafetyViolationError("boylenet-grid policy chaos_profile must be an object")
        if chaos.get("shadow_mode_only") is not True:
            raise SafetyViolationError(
                "boylenet-grid policy requires chaos_profile.shadow_mode_only=True"
            )

    if "integrations" in policy:
        integrations = policy["integrations"]
        if not isinstance(integrations, Mapping):
            raise SafetyViolationError(
                "boylenet-grid policy integrations must be an object mapping"
            )
        for name, cfg in integrations.items():
            if not isinstance(name, str) or name not in ALLOWED_GRID_INTEGRATIONS:
                raise SafetyViolationError(
                    f"boylenet-grid simulation adapter rejects unknown integration {name!r}"
                )
            if not isinstance(cfg, Mapping):
                raise SafetyViolationError(
                    f"boylenet-grid integration {name!r} config must be an object"
                )
            enabled = cfg.get("enabled")
            if enabled is not False:
                raise SafetyViolationError(
                    f"boylenet-grid simulation adapter requires integrations.{name}.enabled=False; "
                    f"got {enabled!r}"
                )
            if name == "relay_hook" and "mode" in cfg:
                mode = cfg["mode"]
                if not isinstance(mode, str):
                    raise SafetyViolationError(
                        f"boylenet-grid relay_hook.mode must be a string; got {mode!r}"
                    )
                mode_norm = mode.strip().lower()
                if mode_norm == "enforced":
                    raise SafetyViolationError(
                        "boylenet-grid simulation adapter rejects enforced relay_hook.mode"
                    )
                if mode_norm not in ALLOWED_RELAY_HOOK_SAFE_MODES:
                    raise SafetyViolationError(
                        f"boylenet-grid simulation adapter rejects relay_hook.mode={mode!r}"
                    )

    return shadow_mode


@dataclass(frozen=True, slots=True)
class _ValidatedCircuit:
    circuit_id: str
    effective_cap_w: float
    unmeasured_allowance_w: float


@dataclass(frozen=True, slots=True)
class _ValidatedUPS:
    ups_id: str
    circuit_id: str
    parent_ups_id: str | None


@dataclass(frozen=True, slots=True)
class _ResolvedFeed:
    circuit_id: str
    ups_id: str | None
    feed_share: float


@dataclass(frozen=True, slots=True)
class _CircuitEvaluation:
    circuit_id: str
    projected_w: float
    effective_cap_w: float
    headroom_w: float


def _require_positive_finite(value: Any, label: str) -> float:
    if not is_finite_number(value) or float(value) <= 0.0:
        raise ContractValidationError(f"{label} must be positive finite number")
    return float(value)


def _require_non_neg_finite(value: Any, label: str) -> float:
    if not is_finite_number(value) or float(value) < 0.0:
        raise ContractValidationError(f"{label} must be non-negative finite number")
    return float(value)


def _validate_policy_id(policy: Mapping[str, Any]) -> str:
    policy_id = policy.get("policy_id")
    if not isinstance(policy_id, str) or not policy_id:
        raise ContractValidationError("grid policy requires non-empty policy_id")
    return policy_id


def _validate_circuits(policy: Mapping[str, Any]) -> dict[str, _ValidatedCircuit]:
    circuits = policy.get("circuits")
    if not isinstance(circuits, list) or not circuits:
        raise ContractValidationError("grid policy requires non-empty circuits list")

    validated: dict[str, _ValidatedCircuit] = {}
    for circ in circuits:
        if not isinstance(circ, Mapping):
            raise ContractValidationError("each circuit entry must be an object")
        cid = circ.get("id")
        if not isinstance(cid, str) or not cid:
            raise ContractValidationError("each circuit entry requires non-empty string id")
        if cid in validated:
            raise ContractValidationError(f"duplicate circuit id in grid policy: {cid!r}")

        amps = _require_positive_finite(circ.get("rated_amps"), f"circuit {cid!r} rated_amps")
        volts = _require_positive_finite(
            circ.get("nominal_voltage_v", 120.0), f"circuit {cid!r} nominal_voltage_v"
        )
        pf = _require_positive_finite(
            circ.get("power_factor", 1.0), f"circuit {cid!r} power_factor"
        )
        clf = _require_positive_finite(
            circ.get("continuous_load_factor", 0.80),
            f"circuit {cid!r} continuous_load_factor",
        )
        derate = _require_positive_finite(
            circ.get("ambient_derate_factor", 1.0),
            f"circuit {cid!r} ambient_derate_factor",
        )
        if clf > 1.0 or pf > 1.0 or derate > 1.0:
            raise ContractValidationError(
                "circuit factors (power_factor/continuous_load_factor/derate) must be <= 1.0"
            )
        unmeasured = _require_non_neg_finite(
            circ.get("unmeasured_allowance_w", 0.0),
            f"circuit {cid!r} unmeasured_allowance_w",
        )
        effective_cap_w = amps * volts * pf * clf * derate
        if not is_finite_number(effective_cap_w):
            raise ContractValidationError(f"circuit {cid!r} effective_cap_w overflowed")
        validated[cid] = _ValidatedCircuit(
            circuit_id=cid,
            effective_cap_w=effective_cap_w,
            unmeasured_allowance_w=unmeasured,
        )
    return validated


def _validate_nodes(policy: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw_nodes = policy.get("nodes", [])
    if not isinstance(raw_nodes, list):
        raise ContractValidationError("grid policy nodes must be a list")
    nodes: dict[str, Mapping[str, Any]] = {}
    for node in raw_nodes:
        if not isinstance(node, Mapping):
            raise ContractValidationError("each grid policy node entry must be an object")
        nid = node.get("id")
        if not isinstance(nid, str) or not nid:
            raise ContractValidationError("each grid policy node requires non-empty string id")
        if nid in nodes:
            raise ContractValidationError(f"duplicate node id in grid policy: {nid!r}")
        nodes[nid] = node
    return nodes


def _validate_ups_units(
    policy: Mapping[str, Any],
    circuits: Mapping[str, _ValidatedCircuit],
) -> dict[str, _ValidatedUPS]:
    if "ups_units" not in policy:
        return {}
    raw_units = policy["ups_units"]
    if not isinstance(raw_units, list):
        raise ContractValidationError("grid policy ups_units must be a list")
    ups_units: dict[str, _ValidatedUPS] = {}
    for entry in raw_units:
        if not isinstance(entry, Mapping):
            raise ContractValidationError("each grid policy ups_units entry must be an object")
        uid = entry.get("id")
        if not isinstance(uid, str) or not uid:
            raise ContractValidationError("each ups_units entry requires non-empty string id")
        if uid in ups_units:
            raise ContractValidationError(f"duplicate ups id in grid policy: {uid!r}")
        cid = entry.get("circuit_id")
        if not isinstance(cid, str) or not cid:
            raise ContractValidationError(
                f"ups_units entry {uid!r} requires non-empty string circuit_id"
            )
        if cid not in circuits:
            raise ContractValidationError(
                f"ups_units entry {uid!r} references unknown circuit_id {cid!r}"
            )
        parent_id = entry.get("parent_ups_id")
        if parent_id is not None and (not isinstance(parent_id, str) or not parent_id):
            raise ContractValidationError(
                f"ups_units entry {uid!r} parent_ups_id must be a non-empty string or null"
            )
        ups_units[uid] = _ValidatedUPS(ups_id=uid, circuit_id=cid, parent_ups_id=parent_id)

    for ups in ups_units.values():
        if ups.parent_ups_id is not None and ups.parent_ups_id not in ups_units:
            raise ContractValidationError(
                f"ups_units entry {ups.ups_id!r} references unknown parent_ups_id "
                f"{ups.parent_ups_id!r}"
            )
    for uid in ups_units:
        _root_ups_id(uid, ups_units)
    return ups_units


def _root_ups_id(uid: str, ups_units: Mapping[str, _ValidatedUPS]) -> str:
    curr = uid
    seen: set[str] = set()
    while curr in ups_units:
        if curr in seen:
            raise ContractValidationError(f"cycle detected in ups_units parent chain: {curr!r}")
        seen.add(curr)
        parent = ups_units[curr].parent_ups_id
        if parent is None:
            return curr
        curr = parent
    return curr


def _extract_workload_delta_w(class_name: str, class_cfg: Mapping[str, Any]) -> float:
    has_est = "estimated_delta_w" in class_cfg
    has_base = "base_delta_w" in class_cfg
    if has_est and has_base:
        est = _require_non_neg_finite(
            class_cfg["estimated_delta_w"],
            f"workload_class {class_name!r} estimated_delta_w",
        )
        base = _require_non_neg_finite(
            class_cfg["base_delta_w"],
            f"workload_class {class_name!r} base_delta_w",
        )
        if est != base:
            raise ContractValidationError(
                f"workload_class {class_name!r} has conflicting estimated_delta_w and base_delta_w"
            )
        return est
    if has_est:
        return _require_non_neg_finite(
            class_cfg["estimated_delta_w"],
            f"workload_class {class_name!r} estimated_delta_w",
        )
    if has_base:
        return _require_non_neg_finite(
            class_cfg["base_delta_w"],
            f"workload_class {class_name!r} base_delta_w",
        )
    raise ContractValidationError(
        f"workload_class {class_name!r} requires estimated_delta_w or base_delta_w"
    )


def _validate_workload_classes(policy: Mapping[str, Any]) -> dict[str, float]:
    if "workload_classes" not in policy:
        return {}
    raw_classes = policy["workload_classes"]
    validated: dict[str, float] = {}
    if isinstance(raw_classes, Mapping):
        for class_name, class_cfg in raw_classes.items():
            if not isinstance(class_name, str) or not class_name:
                raise ContractValidationError("workload_classes keys must be non-empty strings")
            if not isinstance(class_cfg, Mapping):
                raise ContractValidationError(
                    f"workload_class {class_name!r} entry must be an object"
                )
            validated[class_name] = _extract_workload_delta_w(class_name, class_cfg)
        return validated
    if isinstance(raw_classes, list):
        for entry in raw_classes:
            if not isinstance(entry, Mapping):
                raise ContractValidationError("each workload_classes list entry must be an object")
            class_name = entry.get("id")
            if not isinstance(class_name, str) or not class_name:
                raise ContractValidationError(
                    "each workload_classes entry requires non-empty string id"
                )
            if class_name in validated:
                raise ContractValidationError(
                    f"duplicate workload_class id in grid policy: {class_name!r}"
                )
            validated[class_name] = _extract_workload_delta_w(class_name, entry)
        return validated
    raise ContractValidationError("grid policy workload_classes must be a list or object mapping")


def _resolve_node_feeds(node: Mapping[str, Any]) -> list[_ResolvedFeed] | None:
    """Extract ``(circuit_id, ups_id, feed_share)`` feeds from node policy fields."""
    if "circuit_feeds" in node:
        raw_feeds = node["circuit_feeds"]
        if not isinstance(raw_feeds, list) or not raw_feeds:
            return None
        feeds: list[_ResolvedFeed] = []
        seen_circuits: set[str] = set()
        total_share = Fraction(0)
        for entry in raw_feeds:
            if not isinstance(entry, Mapping):
                return None
            cid = entry.get("circuit_id")
            if not isinstance(cid, str) or not cid:
                return None
            if cid in seen_circuits:
                raise ContractValidationError(
                    f"duplicate circuit_id in node circuit_feeds: {cid!r}"
                )
            seen_circuits.add(cid)
            uid = entry.get("ups_id")
            if uid is not None and (not isinstance(uid, str) or not uid.strip()):
                raise ContractValidationError(
                    f"circuit_feeds entry for {cid!r} ups_id must be a non-empty string or null"
                )
            if "feed_share" in entry:
                raw_share = entry["feed_share"]
                if (
                    not is_finite_number(raw_share)
                    or float(raw_share) <= 0.0
                    or float(raw_share) > 1.0
                ):
                    raise ContractValidationError(
                        f"circuit_feeds entry for {cid!r} feed_share must be finite in (0, 1]"
                    )
                share = float(raw_share)
            else:
                share = 1.0
            total_share += Fraction(str(share))
            feeds.append(_ResolvedFeed(circuit_id=cid, ups_id=uid, feed_share=share))
        if total_share < Fraction(1) - Fraction(1, 10**9):
            raise ContractValidationError(
                f"node circuit_feeds total feed_share ({float(total_share):.4f}) must be >= 1.0"
            )
        return feeds

    cid = node.get("circuit_id")
    if not isinstance(cid, str) or not cid:
        return None
    uid = node.get("ups_id")
    if uid is not None and (not isinstance(uid, str) or not uid.strip()):
        raise ContractValidationError(
            f"node circuit {cid!r} ups_id must be a non-empty string or null"
        )
    return [_ResolvedFeed(circuit_id=cid, ups_id=uid, feed_share=1.0)]


def adapt_grid_policy(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Validate a Grid policy (current ``1.0.0`` or previous ``0.x``/legacy) and emit a receipt."""
    policy = _decode(raw, "grid_policy")
    assert_opsec_clean(policy, label="grid_policy")
    cls = classify_schema_version(policy, family_hint="grid.policy")
    shadow_mode = _assert_simulation_policy_safe(policy)
    policy_id = _validate_policy_id(policy)
    circuits = _validate_circuits(policy)
    _validate_ups_units(policy, circuits)
    _validate_nodes(policy)
    _validate_workload_classes(policy)
    total_cap_w = sum(c.effective_cap_w for c in circuits.values())

    return make_receipt(
        receipt_id=f"grid-policy:{policy_id}",
        producer="boylenet-grid",
        workload_id=policy_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="simulated",
        synthetic=True,
        execution_mode="simulation_only",
        timestamp_utc=None,
        metrics={
            "circuit_count": len(circuits),
            "effective_capacity_total_w": round(total_cap_w, 2),
            "shadow_mode": shadow_mode,
        },
        notes="Simulation-only Grid policy validated with zero live actuators.",
    )


def _reject_unknown_member(
    *,
    policy_id: str,
    job_id: str,
    source_schema: str,
    schema_generation: str,
    legacy_adapted: bool,
    reason_note: str,
    timestamp_utc: str | None = None,
) -> GridAdmissionResult:
    receipt = make_receipt(
        receipt_id=f"grid-adm:{job_id}",
        producer="boylenet-grid",
        workload_id=job_id,
        source_schema=source_schema,
        schema_generation=schema_generation,
        legacy_adapted=legacy_adapted,
        status="simulated",
        synthetic=True,
        execution_mode="simulation_only",
        timestamp_utc=timestamp_utc,
        metrics={
            "decision": "REJECT_UNKNOWN_MEMBER",
            "projected_w": 0.0,
            "effective_cap_w": 0.0,
        },
        notes=reason_note,
    )
    return GridAdmissionResult(
        "REJECT_UNKNOWN_MEMBER", policy_id, job_id, None, 0.0, 0.0, receipt
    )


def simulate_dry_run_admission(
    policy_raw: Mapping[str, Any] | str | bytes,
    job_raw: Mapping[str, Any] | str | bytes,
    telemetry_raw: Mapping[str, Any] | str | bytes | None = None,
    *,
    timestamp_utc: str | None = None,
) -> GridAdmissionResult:
    """Run pure deterministic dry-run admission against a Grid policy (never touches hardware)."""
    policy = _decode(policy_raw, "grid_policy")
    job = _decode(job_raw, "grid_job")
    assert_opsec_clean(policy, label="grid_policy")
    assert_opsec_clean(job, label="grid_job")
    cls = classify_schema_version(policy, family_hint="grid.policy")
    _assert_simulation_policy_safe(policy)

    policy_id = _validate_policy_id(policy)
    circuits = _validate_circuits(policy)
    ups_units = _validate_ups_units(policy, circuits)
    nodes = _validate_nodes(policy)
    workload_classes = _validate_workload_classes(policy)

    job_id = job.get("job_id")
    node_id = job.get("node_id")
    wc = job.get("workload_class")
    count = job.get("count", 1)
    if not isinstance(job_id, str) or not job_id:
        raise ContractValidationError("grid job requires job_id")
    if not isinstance(node_id, str) or not node_id:
        raise ContractValidationError("grid job requires node_id")
    if not isinstance(wc, str) or not wc:
        raise ContractValidationError("grid job requires workload_class")
    if not is_exact_int(count) or count <= 0 or not is_finite_number(count):
        raise ContractValidationError("grid job count must be a positive finite integer")

    if node_id not in nodes:
        return _reject_unknown_member(
            policy_id=policy_id,
            job_id=job_id,
            source_schema=cls.source_schema,
            schema_generation=cls.schema_generation,
            legacy_adapted=cls.legacy_adapted,
            reason_note="Fail-closed dry-run admission: unknown node_id.",
            timestamp_utc=timestamp_utc,
        )

    feeds = _resolve_node_feeds(nodes[node_id])
    if not feeds or any(feed.circuit_id not in circuits for feed in feeds):
        return _reject_unknown_member(
            policy_id=policy_id,
            job_id=job_id,
            source_schema=cls.source_schema,
            schema_generation=cls.schema_generation,
            legacy_adapted=cls.legacy_adapted,
            reason_note="Fail-closed dry-run admission: unknown circuit_id.",
            timestamp_utc=timestamp_utc,
        )

    if wc not in workload_classes:
        return _reject_unknown_member(
            policy_id=policy_id,
            job_id=job_id,
            source_schema=cls.source_schema,
            schema_generation=cls.schema_generation,
            legacy_adapted=cls.legacy_adapted,
            reason_note="Fail-closed dry-run admission: unknown workload_class.",
            timestamp_utc=timestamp_utc,
        )

    try:
        job_delta_w = workload_classes[wc] * count
    except OverflowError as exc:
        raise ContractValidationError("grid job estimated_delta_w * count overflowed") from exc
    if not is_finite_number(job_delta_w):
        raise ContractValidationError("grid job estimated_delta_w * count overflowed")

    # Group target feeds by circuit_id and canonicalize order for full permutation invariance.
    circuit_share: dict[str, float] = {}
    missing_target_ups = False
    for feed in feeds:
        cid = feed.circuit_id
        circuit_share[cid] = circuit_share.get(cid, 0.0) + feed.feed_share
        if not isinstance(feed.ups_id, str) or not feed.ups_id.strip():
            missing_target_ups = True

    circuit_order = sorted(circuit_share)
    circuit_ups_sets: dict[str, set[str]] = {cid: set() for cid in circuit_order}

    # Include all root UPSes declared on any touched circuit in policy.ups_units.
    for ups in ups_units.values():
        if ups.circuit_id in circuit_ups_sets and ups.parent_ups_id is None:
            circuit_ups_sets[ups.circuit_id].add(ups.ups_id)

    # Include all root UPSes referenced by ANY node feed touching an evaluated circuit,
    # collapsing child UPSes to their root ancestor to avoid double counting.
    for other_node in nodes.values():
        other_feeds = _resolve_node_feeds(other_node)
        if not other_feeds:
            missing_target_ups = True
            continue
        for other_feed in other_feeds:
            cid = other_feed.circuit_id
            if cid not in circuit_ups_sets:
                continue
            uid = other_feed.ups_id
            if not isinstance(uid, str) or not uid.strip():
                missing_target_ups = True
            else:
                circuit_ups_sets[cid].add(_root_ups_id(uid, ups_units))

    circuit_ups = {cid: sorted(circuit_ups_sets[cid]) for cid in circuit_order}
    target_ups_ids = sorted({uid for uids in circuit_ups.values() for uid in uids})

    ups_readings: dict[str, float] = {}
    telemetry_ok = False
    if telemetry_raw is not None:
        telem = _decode(telemetry_raw, "grid_telemetry")
        assert_opsec_clean(telem, label="grid_telemetry")
        ups_map = telem.get("ups")
        if (
            isinstance(ups_map, Mapping)
            and ups_map
            and target_ups_ids
            and not missing_target_ups
        ):
            telemetry_ok = True
            for target_ups_id in target_ups_ids:
                reading = ups_map.get(target_ups_id)
                if not isinstance(reading, Mapping) or "realpower_w" not in reading:
                    telemetry_ok = False
                    continue
                w = reading["realpower_w"]
                if not is_finite_number(w):
                    telemetry_ok = False
                    continue
                if float(w) < 0.0:
                    raise ContractValidationError(
                        "telemetry realpower_w must be non-negative finite"
                    )
                ups_readings[target_ups_id] = float(w)

    circuit_evals: list[_CircuitEvaluation] = []
    if not telemetry_ok:
        power_entries = []
        decision = "DEFER_FAIL_CLOSED"
        for cid in circuit_order:
            circ = circuits[cid]
            proj_w = circ.unmeasured_allowance_w + (job_delta_w * circuit_share[cid])
            if not is_finite_number(proj_w):
                raise ContractValidationError(f"circuit {cid!r} projected_w overflowed")
            circuit_evals.append(
                _CircuitEvaluation(
                    circuit_id=cid,
                    projected_w=proj_w,
                    effective_cap_w=circ.effective_cap_w,
                    headroom_w=circ.effective_cap_w - proj_w,
                )
            )
    else:
        power_entries = [
            build_power_provenance(
                "wall_ups",
                includes_wall_overhead=True,
                power_w=ups_readings[uid],
            )
            for uid in target_ups_ids
        ]
        for cid in circuit_order:
            circ = circuits[cid]
            measured_w = sum(ups_readings[uid] for uid in circuit_ups[cid])
            proj_w = circ.unmeasured_allowance_w + measured_w + (job_delta_w * circuit_share[cid])
            if not is_finite_number(proj_w):
                raise ContractValidationError(f"circuit {cid!r} projected_w overflowed")
            circuit_evals.append(
                _CircuitEvaluation(
                    circuit_id=cid,
                    projected_w=proj_w,
                    effective_cap_w=circ.effective_cap_w,
                    headroom_w=circ.effective_cap_w - proj_w,
                )
            )
        decision = (
            "DEFER_CAPACITY"
            if any(ev.projected_w > ev.effective_cap_w for ev in circuit_evals)
            else "ADMIT_SIMULATED"
        )

    limiting = min(circuit_evals, key=lambda ev: (ev.headroom_w, ev.circuit_id))
    receipt = make_receipt(
        receipt_id=f"grid-adm:{job_id}",
        producer="boylenet-grid",
        workload_id=job_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="simulated",
        synthetic=True,
        execution_mode="simulation_only",
        timestamp_utc=timestamp_utc,
        metrics={
            "decision": decision,
            "projected_w": round(limiting.projected_w, 2),
            "effective_cap_w": round(limiting.effective_cap_w, 2),
            "headroom_w": round(limiting.headroom_w, 2),
            "evaluated_circuits": len(circuit_evals),
        },
        power_provenance=tuple(power_entries),
        notes="Dry-run simulation_only power admission (zero hardware mutations).",
    )
    return GridAdmissionResult(
        decision=decision,
        policy_id=policy_id,
        job_id=job_id,
        circuit_id=limiting.circuit_id,
        projected_w=round(limiting.projected_w, 2),
        effective_cap_w=round(limiting.effective_cap_w, 2),
        receipt=receipt,
    )


def grid_synthetic_fixtures() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return clean synthetic ``(policy, job, telemetry)`` fixtures for dry-run admission."""
    policy = {
        "schema_version": "1.0.0",
        "policy_id": "synthetic-dual-circuit-lab",
        "execution_mode": "simulation_only",
        "defaults": {"shadow_mode": True},
        "circuits": [
            {
                "id": "circuit_a_15a",
                "rated_amps": 15.0,
                "nominal_voltage_v": 120.0,
                "power_factor": 1.0,
                "continuous_load_factor": 0.80,
                "ambient_derate_factor": 1.0,
                "unmeasured_allowance_w": 40.0,
            },
            {
                "id": "circuit_b_20a",
                "rated_amps": 20.0,
                "nominal_voltage_v": 120.0,
                "power_factor": 1.0,
                "continuous_load_factor": 0.80,
                "ambient_derate_factor": 1.0,
                "unmeasured_allowance_w": 40.0,
            },
        ],
        "nodes": [
            {"id": "node_build_1", "circuit_id": "circuit_b_20a", "ups_id": "ups_secondary_1500va"},
            {"id": "node_edge_1", "circuit_id": "circuit_a_15a", "ups_id": "ups_primary_1500va"},
        ],
        "workload_classes": {
            "rust_compile_heavy": {"estimated_delta_w": 180.0},
            "gpu_inference_batch": {"estimated_delta_w": 220.0},
        },
        "chaos_profile": {
            "allow_fault_injection": False,
            "shadow_mode_only": True,
            "max_sim_duration_s": 300,
        },
        "integrations": {
            "systemd_broker": {"enabled": False, "control_socket": "/run/boylenet-grid.sock"},
            "relay_hook": {"enabled": False, "mode": "disabled"},
        },
    }
    job = {
        "job_id": "compile_rust_sim_01",
        "node_id": "node_build_1",
        "workload_class": "rust_compile_heavy",
        "count": 1,
    }
    telemetry = {
        "ups": {
            "ups_primary_1500va": {"realpower_w": 185.0},
            "ups_secondary_1500va": {"realpower_w": 230.0},
        }
    }
    return policy, job, telemetry
