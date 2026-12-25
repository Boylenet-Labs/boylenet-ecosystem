"""Cross-repo integration benchmark: five independent projects chained by versioned contracts.

Stages, in order, and the project that owns each stage's input document:

  atlas      boylenet-atlas    hardware capability descriptors and branch-circuit profiles
  grid       boylenet-grid     simulation-only power and thermal envelope evaluation
  turing     boylenet-turing   SM75 roofline and SIMT / WMMA / HYBRID kernel regime selection
  placement  triad + fabric    placement and multipath transport latency / joule scoring
  bench      boylenet-bench    SHA-256 pinned, seed-deterministic reproducibility manifest

Every stage is a pure function of validated documents and upstream stage reports.
No sibling project is imported and nothing here talks to hardware or a network.

A project that is not present contributes nothing, and its stage runs on the
built-in synthetic reference document; that is reported as ``COULD_NOT_LOOK``.
A project that is present but supplies a corrupt, unsafe, or unreadable document
is ``REJECTED``: its stage fails closed and every dependent stage is ``BLOCKED``.
A rejected document is never replaced by the built-in reference.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from boylenet_ecosystem.adapters.grid_adapter import simulate_dry_run_admission
from boylenet_ecosystem.contracts import ContractValidationError, SafetyViolationError
from boylenet_ecosystem.discovery import DEFAULT_EXPECTED_PEERS, PeerStatus, discover_capabilities
from boylenet_ecosystem.integration_contracts import (
    FAMILY_PEERS,
    INTEGRATION_FAMILIES,
    LATEST_CONTRACT_VERSION,
    MAX_LIST_ITEMS,
    MAX_WORKLOADS,
    SUPPORTED_READER_VERSIONS,
    ContractRead,
    ForwardCompatibilityError,
    assert_integration_opsec_clean,
    integration_opsec_findings,
    read_contract,
)
from boylenet_ecosystem.integration_fixtures import (
    DEFAULT_SEED,
    build_reference_documents,
    require_seed,
)
from boylenet_ecosystem.opsec import OpsecViolationError
from boylenet_ecosystem.schema_subset import schema_violations
from boylenet_ecosystem.schemas import (
    BUNDLED_SCHEMA_FILENAMES,
    load_bench_manifest_schema,
    load_schema_text,
)
from boylenet_ecosystem.strict_json import (
    MAX_JSON_BYTES,
    StrictJSONError,
    canonical_sha256,
    is_exact_int,
    is_finite_number,
    strict_loads,
)
from boylenet_ecosystem.v26_pipeline import (
    V26_CAPABILITY_IDS,
    V26_COMPOSITION_SCHEMA_VERSION,
    build_v26_reference_bundle,
    run_v26_composition_pipeline,
)

BENCH_MANIFEST_SCHEMA_VERSION: Final[str] = "boylenet.integration.bench_manifest.v1"
INTEGRATION_ENTRY_POINT_GROUP: Final[str] = "boylenet.ecosystem.integration.v1"
PIPELINE_REVISION: Final[int] = 1
PIPELINE_MODES: Final[tuple[str, ...]] = ("auto", "standalone", "integrated")

STAGE_ORDER: Final[tuple[str, ...]] = ("atlas", "grid", "turing", "placement", "bench")
STAGE_FAMILY: Final[dict[str, str]] = {
    "atlas": "atlas_capability",
    "grid": "grid_envelope",
    "turing": "turing_kernels",
    "placement": "placement_profile",
    "bench": "bench_plan",
}
_UPSTREAM: Final[dict[str, tuple[str, ...]]] = {
    "atlas": (),
    "grid": ("atlas",),
    "turing": ("atlas",),
    "placement": ("atlas", "grid", "turing"),
    "bench": ("atlas", "grid", "turing", "placement"),
}
# Documents a stage consumes: its own, plus any other family it reads directly.
_STAGE_DOCUMENTS: Final[dict[str, tuple[str, ...]]] = {
    "atlas": ("atlas_capability",),
    "grid": ("grid_envelope", "atlas_capability"),
    "turing": ("turing_kernels", "atlas_capability"),
    "placement": ("placement_profile", "atlas_capability", "bench_plan"),
    "bench": ("bench_plan",),
}

SOURCE_BUILTIN: Final[str] = "builtin_reference"
SOURCE_NONE: Final[str] = "none"
_REDACTED: Final[str] = "redacted_by_opsec_gate"
_SAFE_TEXT_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9 _.,:;()\[\]{}'<>=/*+$-]*")
_KNOWN_PEER_IDS: Final[frozenset[str]] = frozenset(DEFAULT_EXPECTED_PEERS) | frozenset(
    peer for peers in FAMILY_PEERS.values() for peer in peers
)
_MAX_REASON_CHARS: Final[int] = 240
_MAX_REPORTED_FIELDS: Final[int] = 32
_REGIMES: Final[tuple[str, ...]] = ("SIMT", "WMMA", "HYBRID")
_CROSS_CHECK_TOLERANCE_W: Final[float] = 0.02
_SAFETY_BLOCK: Final[dict[str, Any]] = {
    "simulation_only": True,
    "speculative_credit_w": 0.0,
    "live_side_effects": False,
}


def _safe_text(text: Any) -> str:
    """Bound ``text`` and redact it entirely unless it is plainly safe to publish.

    Reasons land in reports and manifests. Text is repeated only when it uses the
    conservative character set of this package's own messages and passes the
    OPSEC scanner; anything else is replaced wholesale, never partially.
    """
    clipped = str(text)[:_MAX_REASON_CHARS]
    if _SAFE_TEXT_RE.fullmatch(clipped) is None:
        return _REDACTED
    if integration_opsec_findings(clipped):
        return _REDACTED
    return clipped


def _rejection_reason(exc: Exception) -> str:
    """Map an exception to a stable reason code, with detail only where it is safe.

    OPSEC and strict-JSON failures can quote the offending payload, so they are
    reported by code alone. Contract errors are built from schema paths and
    validated identifiers and keep their (still filtered) message.
    """
    if isinstance(exc, OpsecViolationError):
        return "opsec_gate_rejected"
    if isinstance(exc, StrictJSONError) or isinstance(exc.__cause__, StrictJSONError):
        return "strict_json_rejected"
    if isinstance(exc, SafetyViolationError):
        code = "safety_violation"
    elif isinstance(exc, ForwardCompatibilityError):
        code = "critical_extension_not_understood"
    elif isinstance(exc, ContractValidationError):
        code = "contract_validation_failed"
    else:
        return f"unexpected_error:{type(exc).__name__}"
    return f"{code}:{_safe_text(exc)}"


def _finite(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ContractValidationError(f"{label} is not a finite number")
    return value


def _sig(value: float) -> float:
    """Round to 12 significant digits so reports are stable and compact."""
    return float(format(_finite(value, "report value"), ".12g"))


# --------------------------------------------------------------------------- stage: atlas


def evaluate_atlas(atlas: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize hardware capability descriptors and branch-circuit continuous limits."""
    idle_by_device = {d["device_id"]: d["idle_power_w"] for d in atlas["devices"]}
    circuits = []
    for circuit in sorted(atlas["circuits"], key=lambda c: c["circuit_id"]):
        members = sorted(
            (n for n in atlas["nodes"] if n["circuit_id"] == circuit["circuit_id"]),
            key=lambda n: n["node_id"],
        )
        idle_w = sum(
            node["platform_idle_w"] + sum(idle_by_device[d] for d in node["device_ids"])
            for node in members
        )
        continuous_cap_w = (
            circuit["rated_amps"] * circuit["nominal_voltage_v"] * circuit["continuous_load_factor"]
        )
        circuits.append(
            {
                "circuit_id": circuit["circuit_id"],
                "rated_amps": circuit["rated_amps"],
                "nominal_voltage_v": circuit["nominal_voltage_v"],
                "continuous_load_factor": circuit["continuous_load_factor"],
                "continuous_cap_w": _sig(continuous_cap_w),
                "node_ids": [node["node_id"] for node in members],
                "idle_w": _sig(idle_w),
            }
        )
    devices = [
        {
            "device_id": device["device_id"],
            "kind": device["kind"],
            "precisions": sorted(device["peak_gflops"]),
            "tensor_core_precisions": sorted(device["tensor_core_gflops"]),
            "mem_bandwidth_gbs": device["mem_bandwidth_gbs"],
            "active_power_w": device["active_power_w"],
        }
        for device in sorted(atlas["devices"], key=lambda d: d["device_id"])
    ]
    return {
        "stage": "atlas",
        "cluster_id": atlas["cluster_id"],
        "node_count": len(atlas["nodes"]),
        "devices": devices,
        "circuits": circuits,
        "model_ids": sorted(model["model_id"] for model in atlas["model_profiles"]),
    }


# ---------------------------------------------------------------------------- stage: grid


def _grid_policy(
    atlas: Mapping[str, Any],
    grid: Mapping[str, Any],
    delta_by_device: Mapping[str, float],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Build the simulation-only Grid policy, synthetic telemetry, and device class ids."""
    circuit_ids = sorted(circuit["circuit_id"] for circuit in atlas["circuits"])
    meter_by_circuit = {cid: f"meter-{index:03d}" for index, cid in enumerate(circuit_ids)}
    class_by_device = {
        device_id: f"class-{index:03d}" for index, device_id in enumerate(sorted(delta_by_device))
    }
    reserved_w = grid["unmeasured_allowance_w"] + grid["transient_margin_w"]
    policy = {
        "schema_version": "1.0.0",
        "policy_id": f"integration-{atlas['cluster_id']}",
        "execution_mode": "simulation_only",
        "defaults": {"shadow_mode": True},
        "circuits": [
            {
                "id": circuit["circuit_id"],
                "rated_amps": circuit["rated_amps"],
                "nominal_voltage_v": circuit["nominal_voltage_v"],
                "power_factor": 1.0,
                "continuous_load_factor": circuit["continuous_load_factor"],
                "ambient_derate_factor": grid["ambient_derate_factor"],
                "unmeasured_allowance_w": reserved_w,
            }
            for circuit in atlas["circuits"]
        ],
        "ups_units": [
            {"id": meter_by_circuit[cid], "circuit_id": cid, "parent_ups_id": None}
            for cid in circuit_ids
        ],
        "nodes": [
            {
                "id": node["node_id"],
                "circuit_id": node["circuit_id"],
                "ups_id": meter_by_circuit[node["circuit_id"]],
            }
            for node in atlas["nodes"]
        ],
        "workload_classes": {
            class_by_device[device_id]: {"estimated_delta_w": delta_by_device[device_id]}
            for device_id in sorted(delta_by_device)
        },
    }
    telemetry = {
        "ups": {
            meter_by_circuit[cid]: {"realpower_w": grid["circuit_baseline_w"][cid]}
            for cid in circuit_ids
        }
    }
    return policy, telemetry, class_by_device


def evaluate_grid(atlas: Mapping[str, Any], grid: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate every (node, device) against the simulation-only power and thermal envelope.

    Power admission is delegated to the package's Grid dry-run adapter and then
    cross-checked against an independent calculation. Projected load is
    ``baseline + reserved + delta``; no credit of any kind is ever subtracted.
    """
    if grid["simulation_only"] is not True:
        raise SafetyViolationError("grid envelope must be simulation_only")
    if grid["speculative_credit_w"] != 0.0:
        raise SafetyViolationError("grid envelope must carry zero speculative credit")

    devices = {device["device_id"]: device for device in atlas["devices"]}
    circuits = {circuit["circuit_id"]: circuit for circuit in atlas["circuits"]}
    if set(grid["circuit_baseline_w"]) != set(circuits):
        raise ContractValidationError(
            "grid circuit_baseline_w must cover exactly the atlas circuits"
        )
    thermal = grid["thermal"]
    used_kinds = {
        devices[device_id]["kind"] for node in atlas["nodes"] for device_id in node["device_ids"]
    }
    if not used_kinds <= set(thermal["theta_c_per_w"]):
        raise ContractValidationError("grid thermal theta_c_per_w must cover every device kind")

    delta_by_device = {
        device_id: device["active_power_w"] - device["idle_power_w"]
        for device_id, device in devices.items()
    }
    nodes = sorted(atlas["nodes"], key=lambda node: node["node_id"])
    candidates = [
        (node["node_id"], device_id) for node in nodes for device_id in sorted(node["device_ids"])
    ]
    node_circuit = {node["node_id"]: node["circuit_id"] for node in nodes}
    policy, telemetry, class_by_device = _grid_policy(atlas, grid, delta_by_device)

    reserved_w = grid["unmeasured_allowance_w"] + grid["transient_margin_w"]
    cap_by_circuit = {
        cid: circuit["rated_amps"]
        * circuit["nominal_voltage_v"]
        * circuit["continuous_load_factor"]
        * grid["ambient_derate_factor"]
        for cid, circuit in circuits.items()
    }
    thermal_ceiling_c = thermal["limit_c"] - thermal["guard_band_c"]

    admissions = []
    for index, (node_id, device_id) in enumerate(candidates):
        device = devices[device_id]
        circuit_id = node_circuit[node_id]
        job = {
            "job_id": f"adm-{index:04d}",
            "node_id": node_id,
            "workload_class": class_by_device[device_id],
            "count": 1,
        }
        admission = simulate_dry_run_admission(policy, job, telemetry)
        receipt = admission.receipt
        if receipt.execution_mode != "simulation_only" or receipt.synthetic is not True:
            raise SafetyViolationError("grid admission receipt is not simulation-only")

        cap_w = cap_by_circuit[circuit_id]
        projected_w = (
            reserved_w + grid["circuit_baseline_w"][circuit_id] + delta_by_device[device_id]
        )
        expected = "ADMIT_SIMULATED" if projected_w <= cap_w else "DEFER_CAPACITY"
        if (
            admission.decision != expected
            or admission.circuit_id != circuit_id
            or abs(admission.projected_w - projected_w) > _CROSS_CHECK_TOLERANCE_W
            or abs(admission.effective_cap_w - cap_w) > _CROSS_CHECK_TOLERANCE_W
        ):
            raise ContractValidationError("grid adapter result failed the independent cross-check")

        die_c = (
            thermal["inlet_c"] + thermal["theta_c_per_w"][device["kind"]] * device["active_power_w"]
        )
        thermal_state = "WITHIN_ENVELOPE" if die_c <= thermal_ceiling_c else "EXCEEDS_ENVELOPE"
        admissions.append(
            {
                "node_id": node_id,
                "device_id": device_id,
                "circuit_id": circuit_id,
                "delta_w": _sig(delta_by_device[device_id]),
                "projected_w": _sig(projected_w),
                "effective_cap_w": _sig(cap_w),
                "power_decision": admission.decision,
                "projected_die_c": _sig(die_c),
                "thermal_ceiling_c": _sig(thermal_ceiling_c),
                "thermal_state": thermal_state,
                "admissible": expected == "ADMIT_SIMULATED" and thermal_state == "WITHIN_ENVELOPE",
                "receipt_sha256": receipt.payload_sha256,
            }
        )

    return {
        "stage": "grid",
        "simulation_only": True,
        "speculative_credit_w": 0.0,
        "circuits": [
            {
                "circuit_id": cid,
                "baseline_w": _sig(grid["circuit_baseline_w"][cid]),
                "reserved_w": _sig(reserved_w),
                "effective_cap_w": _sig(cap_by_circuit[cid]),
                "headroom_w": _sig(
                    cap_by_circuit[cid] - reserved_w - grid["circuit_baseline_w"][cid]
                ),
            }
            for cid in sorted(circuits)
        ],
        "admissions": admissions,
        "admissible_count": sum(1 for entry in admissions if entry["admissible"]),
    }


# -------------------------------------------------------------------------- stage: turing


def _roofline(
    device: Mapping[str, Any], kernel: Mapping[str, Any], min_hybrid_speedup: float
) -> dict[str, Any] | None:
    """Roofline bound of ``kernel`` on ``device``; ``None`` if the precision is unsupported.

    Time per call is ``max(compute time, memory time)``. On an SM75 device the
    selector compares the plain SIMT path with a path that runs the
    tensor-core-eligible fraction of the work on tensor cores.
    """
    precision = kernel["precision"]
    peak_gflops = device["peak_gflops"].get(precision)
    if peak_gflops is None:
        return None
    flops = kernel["flops"]
    bandwidth_bytes_s = device["mem_bandwidth_gbs"] * 1e9
    memory_s = kernel["bytes"] / bandwidth_bytes_s
    baseline_compute_s = flops / (peak_gflops * 1e9)
    baseline_s = max(baseline_compute_s, memory_s)

    is_sm75 = device["kind"] == "gpu_sm75"
    regime = "SIMT" if is_sm75 else "NATIVE"
    reason = "simt_baseline" if is_sm75 else "native_roofline"
    compute_s = baseline_compute_s
    seconds = baseline_s
    tensor_core_gflops = device["tensor_core_gflops"].get(precision) if is_sm75 else None
    fraction = kernel["tensor_core_fraction"]
    if is_sm75 and tensor_core_gflops is None:
        reason = "precision_not_tensor_core_capable"
    elif is_sm75 and fraction == 0.0:
        reason = "kernel_not_tensor_core_eligible"
    elif is_sm75 and tensor_core_gflops is not None:
        mixed_compute_s = fraction * flops / (tensor_core_gflops * 1e9) + (
            1.0 - fraction
        ) * flops / (peak_gflops * 1e9)
        mixed_s = max(mixed_compute_s, memory_s)
        if baseline_s / mixed_s < min_hybrid_speedup:
            reason = "tensor_core_gain_below_threshold"
        else:
            regime = "WMMA" if fraction == 1.0 else "HYBRID"
            reason = "tensor_core_gain"
            compute_s = mixed_compute_s
            seconds = mixed_s

    return {
        "kernel_id": kernel["kernel_id"],
        "device_id": device["device_id"],
        "kind": device["kind"],
        "precision": precision,
        "arithmetic_intensity_flop_per_byte": _sig(flops / kernel["bytes"]),
        "ridge_intensity_flop_per_byte": _sig(peak_gflops * 1e9 / bandwidth_bytes_s),
        "bound": "memory" if memory_s >= compute_s else "compute",
        "regime": regime,
        "reason": reason,
        "seconds_per_call": _sig(seconds),
        "attainable_gflops": _sig(flops / seconds / 1e9),
        "speedup_vs_baseline": _sig(baseline_s / seconds),
    }


def evaluate_turing(atlas: Mapping[str, Any], turing: Mapping[str, Any]) -> dict[str, Any]:
    """Compute rooflines for every (kernel, device) and select the SM75 kernel regime."""
    devices = sorted(atlas["devices"], key=lambda device: device["device_id"])
    rooflines = []
    regime_counts = dict.fromkeys(_REGIMES, 0)
    for kernel in sorted(turing["kernels"], key=lambda k: k["kernel_id"]):
        for device in devices:
            entry = _roofline(device, kernel, turing["min_hybrid_speedup"])
            if entry is None:
                continue
            rooflines.append(entry)
            if entry["kind"] == "gpu_sm75":
                regime_counts[entry["regime"]] += 1

    moe = []
    for model in sorted(atlas["model_profiles"], key=lambda m: m["model_id"]):
        weights_gb = model["total_params_b"] * model["bits_per_weight"] / 8.0
        active_gb = model["active_params_b"] * model["bits_per_weight"] / 8.0
        for device in devices:
            memory_gb = device["memory_gb"]
            if memory_gb is None:
                fit = "COULD_NOT_LOOK"
            else:
                fit = "FITS" if weights_gb <= memory_gb else "DOES_NOT_FIT"
            moe.append(
                {
                    "model_id": model["model_id"],
                    "device_id": device["device_id"],
                    "weights_gb": _sig(weights_gb),
                    "active_gb_per_token": _sig(active_gb),
                    "fit": fit,
                    "decode_tokens_per_s_upper_bound": _sig(
                        device["mem_bandwidth_gbs"] / active_gb
                    ),
                }
            )
    return {
        "stage": "turing",
        "min_hybrid_speedup": turing["min_hybrid_speedup"],
        "rooflines": rooflines,
        "sm75_regime_counts": regime_counts,
        "moe": moe,
    }


# ----------------------------------------------------------------------- stage: placement


def _transport(
    paths: list[Mapping[str, Any]], payload_bytes: float, mode: str
) -> tuple[float, float, list[str]]:
    """Return ``(seconds, joules, path ids used)`` for moving the payload over ``paths``."""
    bits = payload_bytes * 8.0
    per_path = [
        (
            path["latency_ms"] / 1000.0 + bits / (path["bandwidth_gbps"] * 1e9),
            bits * path["nj_per_bit"] * 1e-9,
            path["path_id"],
        )
        for path in paths
    ]
    if mode == "single_best" or len(paths) == 1:
        seconds, joules, path_id = min(per_path, key=lambda entry: (entry[0], entry[2]))
        return seconds, joules, [path_id]
    path_ids = [entry[2] for entry in per_path]
    if mode == "redundant":
        return min(entry[0] for entry in per_path), sum(entry[1] for entry in per_path), path_ids
    # weighted_split: bytes are divided in proportion to bandwidth, so all paths finish together.
    total_gbps = sum(path["bandwidth_gbps"] for path in paths)
    seconds = max(path["latency_ms"] for path in paths) / 1000.0 + bits / (total_gbps * 1e9)
    joules = sum(
        bits * (path["bandwidth_gbps"] / total_gbps) * path["nj_per_bit"] * 1e-9 for path in paths
    )
    return seconds, joules, path_ids


def evaluate_placement(
    atlas: Mapping[str, Any],
    placement: Mapping[str, Any],
    bench: Mapping[str, Any],
    grid_report: Mapping[str, Any],
    turing_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Score every admissible (node, device) placement of every workload.

    Each workload is evaluated independently against the same baseline envelope.
    The selected placements are then re-checked together per circuit, counting
    each selected device once, to catch a set that would not fit concurrently.
    """
    devices = {device["device_id"]: device for device in atlas["devices"]}
    node_ids = {node["node_id"] for node in atlas["nodes"]}
    paths = sorted(placement["paths"], key=lambda path: path["path_id"])
    for path in paths:
        if not set(path["node_ids"]) <= node_ids:
            raise ContractValidationError("placement path references an unknown node_id")
    rooflines = {(r["kernel_id"], r["device_id"]): r for r in turing_report["rooflines"]}
    kernel_ids = {r["kernel_id"] for r in turing_report["rooflines"]}
    admissions = {(a["node_id"], a["device_id"]): a for a in grid_report["admissions"]}
    weights = placement["weights"]
    weight_total = weights["latency"] + weights["joule"]
    mode = placement["multipath_mode"]

    placements = []
    selected_keys: set[tuple[str, str]] = set()
    total_latency_s = 0.0
    total_joules = 0.0
    for workload in bench["workloads"]:
        if workload["kernel_id"] not in kernel_ids:
            raise ContractValidationError("bench workload references an unknown kernel_id")
        excluded: dict[str, int] = {}
        scored = []
        for key in sorted(admissions):
            node_id, device_id = key
            admission = admissions[key]
            roofline = rooflines.get((workload["kernel_id"], device_id))
            node_paths = [path for path in paths if node_id in path["node_ids"]]
            if roofline is None:
                why = "precision_unsupported"
            elif admission["power_decision"] != "ADMIT_SIMULATED":
                why = f"power_{admission['power_decision'].lower()}"
            elif admission["thermal_state"] != "WITHIN_ENVELOPE":
                why = "thermal_exceeds_envelope"
            elif not node_paths:
                why = "no_transport_path"
            else:
                compute_s = workload["calls"] * roofline["seconds_per_call"]
                transport_s, transport_j, used = _transport(
                    node_paths, workload["payload_mb"] * 1e6, mode
                )
                scored.append(
                    {
                        "node_id": node_id,
                        "device_id": device_id,
                        "regime": roofline["regime"],
                        "path_ids": used,
                        "compute_s": compute_s,
                        "transport_s": transport_s,
                        "latency_s": _finite(compute_s + transport_s, "latency"),
                        "joules": _finite(
                            devices[device_id]["active_power_w"] * compute_s + transport_j, "joules"
                        ),
                    }
                )
                continue
            excluded[why] = excluded.get(why, 0) + 1

        entry: dict[str, Any] = {
            "workload_id": workload["workload_id"],
            "kernel_id": workload["kernel_id"],
            "candidates_scored": len(scored),
            "candidates_excluded": dict(sorted(excluded.items())),
        }
        if not scored:
            entry.update({"status": "NO_ADMISSIBLE_PLACEMENT", "selected": None, "runner_up": None})
            placements.append(entry)
            continue

        best_latency_s = min(candidate["latency_s"] for candidate in scored)
        best_joules = min(candidate["joules"] for candidate in scored)
        for candidate in scored:
            candidate["score"] = _sig(
                (
                    weights["latency"] * candidate["latency_s"] / best_latency_s
                    + weights["joule"] * candidate["joules"] / best_joules
                )
                / weight_total
            )
        ranked = sorted(scored, key=lambda c: (c["score"], c["node_id"], c["device_id"]))
        for candidate in ranked[:2]:
            for name in ("compute_s", "transport_s", "latency_s", "joules"):
                candidate[name] = _sig(candidate[name])
        selected = ranked[0]
        selected_keys.add((selected["node_id"], selected["device_id"]))
        total_latency_s += selected["latency_s"]
        total_joules += selected["joules"]
        entry.update(
            {
                "status": "PLACED",
                "selected": selected,
                "runner_up": ranked[1] if len(ranked) > 1 else None,
            }
        )
        placements.append(entry)

    aggregate = []
    for circuit in grid_report["circuits"]:
        concurrent_delta_w = sum(
            admissions[key]["delta_w"]
            for key in sorted(selected_keys)
            if admissions[key]["circuit_id"] == circuit["circuit_id"]
        )
        projected_w = circuit["reserved_w"] + circuit["baseline_w"] + concurrent_delta_w
        aggregate.append(
            {
                "circuit_id": circuit["circuit_id"],
                "concurrent_delta_w": _sig(concurrent_delta_w),
                "projected_w": _sig(projected_w),
                "effective_cap_w": circuit["effective_cap_w"],
                "decision": "ADMIT_SIMULATED"
                if projected_w <= circuit["effective_cap_w"]
                else "DEFER_CAPACITY",
            }
        )

    placed = sum(1 for entry in placements if entry["status"] == "PLACED")
    return {
        "stage": "placement",
        "multipath_mode": mode,
        "weights": {"latency": weights["latency"], "joule": weights["joule"]},
        "placements": placements,
        "aggregate_envelope": aggregate,
        "totals": {
            "placed": placed,
            "unplaced": len(placements) - placed,
            "latency_s": _sig(total_latency_s),
            "joules": _sig(total_joules),
        },
    }


# --------------------------------------------------------------------------- stage: bench


def result_digest(result: Mapping[str, Any], stage_outputs: Mapping[str, str | None]) -> str:
    """SHA-256 that a bench plan can pin: the result summary plus upstream stage outputs."""
    return canonical_sha256(
        {
            "result": dict(result),
            "stage_outputs": {stage: stage_outputs[stage] for stage in STAGE_ORDER[:-1]},
        }
    )


def evaluate_bench(
    bench: Mapping[str, Any],
    reports: Mapping[str, Mapping[str, Any]],
    stage_outputs: Mapping[str, str | None],
) -> dict[str, Any]:
    """Summarize the run and compare it with the bench plan's optional SHA-256 pin."""
    placements = reports["placement"]["placements"]
    selected_regimes = dict.fromkeys((*_REGIMES, "NATIVE"), 0)
    for entry in placements:
        if entry["selected"] is not None:
            selected_regimes[entry["selected"]["regime"]] += 1
    totals = reports["placement"]["totals"]
    result = {
        "workload_count": len(placements),
        "placed_count": totals["placed"],
        "unplaced_count": totals["unplaced"],
        "admissible_candidates": reports["grid"]["admissible_count"],
        "sm75_regime_counts": dict(reports["turing"]["sm75_regime_counts"]),
        "selected_regime_counts": selected_regimes,
        "total_latency_s": totals["latency_s"],
        "total_joules": totals["joules"],
        "aggregate_envelope_ok": all(
            entry["decision"] == "ADMIT_SIMULATED"
            for entry in reports["placement"]["aggregate_envelope"]
        ),
    }
    digest = result_digest(result, stage_outputs)
    pinned = bench["pinned_result_sha256"]
    pin_status = "MATCH" if pinned == digest else "MISMATCH"
    if pinned is None:
        pin_status = "UNPINNED"
    return {
        "stage": "bench",
        "plan_seed": bench["seed"],
        "result": result,
        "result_sha256": digest,
        "pin_status": pin_status,
    }


# ---------------------------------------------------------------------- document intake


@dataclass(frozen=True, slots=True)
class _Intake:
    family: str
    source: str
    peer_status: str
    reason: str
    read: ContractRead | None


def _default_entry_points(group: str) -> Iterable[Any]:
    return metadata.entry_points(group=group)


def _locate_peer_documents(
    documents: Mapping[str, Any] | None,
    payload_dir: str | Path | None,
    entry_points_fn: Callable[[str], Iterable[Any]] | None,
) -> tuple[dict[str, tuple[str, Any]], dict[str, tuple[str, str]], dict[str, str]]:
    """Find peer documents without validating them.

    Returns ``(found, rejected, absent_reason)`` keyed by family. Precedence is
    explicit documents, then the payload directory, then entry points.
    """
    found: dict[str, tuple[str, Any]] = {}
    rejected: dict[str, tuple[str, str]] = {}
    absent: dict[str, str] = {}

    for family, raw in (documents or {}).items():
        if raw is not None:
            found[family] = ("explicit_document", raw)

    if payload_dir is not None:
        root = Path(payload_dir)
        try:
            root_is_dir = root.is_dir()
        except OSError:
            root_is_dir = False
        for family in INTEGRATION_FAMILIES:
            if family in found:
                continue
            if not root_is_dir:
                absent[family] = "payload_dir_not_a_directory"
                continue
            candidate = root / f"{family}.json"
            try:
                if not candidate.is_file():
                    if candidate.is_symlink() or candidate.exists():
                        rejected[family] = ("payload_dir", "payload_not_a_regular_file")
                    else:
                        absent[family] = "payload_file_absent"
                    continue
                if candidate.stat().st_size > MAX_JSON_BYTES:
                    rejected[family] = ("payload_dir", "payload_too_large")
                    continue
                found[family] = ("payload_dir", candidate.read_bytes())
            except OSError as exc:
                rejected[family] = ("payload_dir", f"payload_unreadable:{type(exc).__name__}")

    settled = set(found) | set(rejected)
    loader = entry_points_fn or _default_entry_points
    enumeration_error = ""
    try:
        entries = list(loader(INTEGRATION_ENTRY_POINT_GROUP))
    except Exception as exc:
        entries = []
        enumeration_error = f"entry_point_enumeration_failed:{type(exc).__name__}"
    seen: set[str] = set()
    for entry in entries:
        name = getattr(entry, "name", None)
        if not isinstance(name, str) or name not in INTEGRATION_FAMILIES or name in settled:
            continue
        if name in seen:
            found.pop(name, None)
            rejected[name] = ("entry_point", "duplicate_entry_point")
            continue
        seen.add(name)
        try:
            loaded = entry.load()
            found[name] = ("entry_point", loaded() if callable(loaded) else loaded)
        except ImportError as exc:
            absent[name] = f"optional_import_unavailable:{type(exc).__name__}"
        except Exception as exc:
            rejected[name] = ("entry_point", f"entry_point_load_failed:{type(exc).__name__}")

    for family in INTEGRATION_FAMILIES:
        if family not in found and family not in rejected and family not in absent:
            absent[family] = enumeration_error or "peer_document_absent"
    return found, rejected, absent


def _read_document(family: str, source: str, raw: Any, reader_version: int) -> _Intake:
    try:
        read = read_contract(raw, family=family, reader_version=reader_version)
    except Exception as exc:
        return _Intake(family, source, str(PeerStatus.REJECTED), _rejection_reason(exc), None)
    return _Intake(family, source, str(PeerStatus.DISCOVERED), "ok", read)


def _intake_documents(
    *,
    seed: int | None,
    mode: str,
    reader_version: int,
    documents: Mapping[str, Any] | None,
    payload_dir: str | Path | None,
    entry_points_fn: Callable[[str], Iterable[Any]] | None,
) -> tuple[dict[str, _Intake], int]:
    """Resolve one validated document (or a fail-closed rejection) per family, and the seed."""
    intakes: dict[str, _Intake] = {}
    absent: dict[str, str] = {}
    if mode == "standalone":
        absent = dict.fromkeys(INTEGRATION_FAMILIES, "standalone_mode_requested")
    else:
        found, rejected, absent = _locate_peer_documents(documents, payload_dir, entry_points_fn)
        for family, (source, reason) in rejected.items():
            intakes[family] = _Intake(family, source, str(PeerStatus.REJECTED), reason, None)
        for family, (source, raw) in found.items():
            intakes[family] = _read_document(family, source, raw, reader_version)

    plan = intakes.get("bench_plan")
    plan_seed = plan.read.body["seed"] if plan is not None and plan.read is not None else None
    if seed is None:
        seed = DEFAULT_SEED if plan_seed is None else plan_seed
    elif plan is not None and plan_seed is not None and plan_seed != seed:
        intakes["bench_plan"] = _Intake(
            "bench_plan",
            plan.source,
            str(PeerStatus.REJECTED),
            "seed_mismatch:requested_seed_differs_from_bench_plan_seed",
            None,
        )

    reference = build_reference_documents(seed)
    for family in INTEGRATION_FAMILIES:
        if family in intakes:
            continue
        if mode == "integrated":
            intakes[family] = _Intake(
                family,
                SOURCE_NONE,
                str(PeerStatus.COULD_NOT_LOOK),
                f"integrated_mode_requires_peer_document:{absent[family]}",
                None,
            )
            continue
        read = read_contract(reference[family], family=family, reader_version=reader_version)
        intakes[family] = _Intake(
            family, SOURCE_BUILTIN, str(PeerStatus.COULD_NOT_LOOK), absent[family], read
        )
    return intakes, seed


# ------------------------------------------------------------------------- orchestration


def _evaluate_stage(
    stage: str,
    bodies: Mapping[str, Mapping[str, Any]],
    reports: Mapping[str, Mapping[str, Any]],
    stage_outputs: Mapping[str, str | None],
) -> dict[str, Any]:
    if stage == "atlas":
        return evaluate_atlas(bodies["atlas_capability"])
    if stage == "grid":
        return evaluate_grid(bodies["atlas_capability"], bodies["grid_envelope"])
    if stage == "turing":
        return evaluate_turing(bodies["atlas_capability"], bodies["turing_kernels"])
    if stage == "placement":
        return evaluate_placement(
            bodies["atlas_capability"],
            bodies["placement_profile"],
            bodies["bench_plan"],
            reports["grid"],
            reports["turing"],
        )
    return evaluate_bench(bodies["bench_plan"], reports, stage_outputs)


def _schema_pins() -> dict[str, str]:
    """Content digests of the bundled schemas, independent of on-disk line endings."""
    return {
        filename: canonical_sha256(strict_loads(load_schema_text(filename)))
        for filename in sorted(BUNDLED_SCHEMA_FILENAMES)
    }


def _chain_root(seed: int, reader_version: int, requested_mode: str) -> str:
    return canonical_sha256(
        {
            "chain": BENCH_MANIFEST_SCHEMA_VERSION,
            "seed": seed,
            "reader_version": reader_version,
            "requested_mode": requested_mode,
        }
    )


def _chain_link(previous: str, link: Mapping[str, Any]) -> str:
    return canonical_sha256(
        {
            "previous": previous,
            "stage": link["stage"],
            "status": link["status"],
            "input_sha256": link["input_sha256"],
            "output_sha256": link["output_sha256"],
        }
    )


def _capability_report(
    *,
    mode: str,
    effective_mode: str,
    intakes: Mapping[str, _Intake],
    manifest_dir: str | Path | None,
    entry_points_fn: Callable[[str], Iterable[Any]] | None,
) -> dict[str, Any]:
    stages = []
    degradations = []
    for stage in STAGE_ORDER:
        family = STAGE_FAMILY[stage]
        intake = intakes[family]
        read = intake.read
        ignored = [_safe_text(item) for item in read.ignored_fields] if read else []
        stages.append(
            {
                "stage": stage,
                "family": family,
                "peers": list(FAMILY_PEERS[family]),
                "peer_status": intake.peer_status,
                "source": intake.source,
                "reason": intake.reason,
                "document_version": read.document_version if read else None,
                "compat": read.compat if read else None,
                "defaulted_fields": list(read.defaulted_fields[:_MAX_REPORTED_FIELDS])
                if read
                else [],
                "ignored_fields": ignored[:_MAX_REPORTED_FIELDS],
                "ignored_field_count": len(ignored),
            }
        )
        if intake.source == SOURCE_BUILTIN:
            degradations.append(f"{stage}: peer absent, built-in synthetic reference used")
        elif read is None:
            degradations.append(f"{stage}: failed closed ({intake.peer_status})")
        elif read.compat != "exact":
            degradations.append(f"{stage}: v{read.document_version} document {read.compat}")

    if mode == "standalone":
        peers = [
            {
                "project_id": peer,
                "status": str(PeerStatus.COULD_NOT_LOOK),
                "source": "absent",
                "reason": "standalone_mode_requested",
            }
            for peer in sorted(DEFAULT_EXPECTED_PEERS)
        ]
    else:
        # Discovery reasons and ids can quote a peer's manifest, file name, or entry-point
        # name, so only the reason code and the ids of known sibling projects are repeated.
        peers = [
            {
                "project_id": record.project_id
                if record.project_id in _KNOWN_PEER_IDS
                else "unrecognized_peer",
                "status": str(record.status),
                "source": record.source,
                "reason": _safe_text(record.reason.split(":", 1)[0]),
            }
            for record in discover_capabilities(
                manifest_dir=manifest_dir, entry_points_fn=entry_points_fn
            )
        ]
    return {
        "requested_mode": mode,
        "mode": effective_mode,
        "stages": stages,
        "peer_capabilities": peers,
        "degradations": degradations,
    }


def run_integration_pipeline(
    *,
    seed: int | None = None,
    mode: str = "auto",
    reader_version: int = LATEST_CONTRACT_VERSION,
    documents: Mapping[str, Any] | None = None,
    payload_dir: str | Path | None = None,
    manifest_dir: str | Path | None = None,
    entry_points_fn: Callable[[str], Iterable[Any]] | None = None,
) -> dict[str, Any]:
    """Run the five-stage integration pipeline and return reports plus a manifest.

    ``mode`` is ``auto`` (use whichever peer documents are present), ``standalone``
    (ignore peers and run on the built-in synthetic reference), or ``integrated``
    (every stage must be supplied by a peer, otherwise it fails closed).

    Peer documents come from ``documents`` (family -> document), then
    ``payload_dir`` (``<family>.json`` files), then the
    ``boylenet.ecosystem.integration.v1`` entry-point group.

    Invalid arguments raise ``ContractValidationError``. Absent, corrupt, or
    unsafe peer documents never raise: they are reported in the returned result.
    """
    if mode not in PIPELINE_MODES:
        raise ContractValidationError(f"mode must be one of {list(PIPELINE_MODES)}")
    if not is_exact_int(reader_version) or reader_version not in SUPPORTED_READER_VERSIONS:
        raise ContractValidationError(f"unsupported reader_version: {reader_version!r}")
    if seed is not None:
        seed = require_seed(seed)
    if documents is not None:
        if not isinstance(documents, Mapping):
            raise ContractValidationError("documents must map contract family to document")
        unknown = sorted(str(key) for key in documents if key not in INTEGRATION_FAMILIES)
        if unknown:
            raise ContractValidationError(f"unknown contract families: {unknown}")

    intakes, seed = _intake_documents(
        seed=seed,
        mode=mode,
        reader_version=reader_version,
        documents=documents,
        payload_dir=payload_dir,
        entry_points_fn=entry_points_fn,
    )
    peer_supplied = sum(
        1 for intake in intakes.values() if intake.source not in (SOURCE_BUILTIN, SOURCE_NONE)
    )
    if peer_supplied == 0:
        effective_mode = "standalone"
    else:
        effective_mode = "integrated" if peer_supplied == len(INTEGRATION_FAMILIES) else "partial"

    bodies = {family: intake.read.body for family, intake in intakes.items() if intake.read}
    body_digests = {family: canonical_sha256(body) for family, body in bodies.items()}
    reports: dict[str, dict[str, Any]] = {}
    stage_outputs: dict[str, str | None] = {}
    links: list[dict[str, Any]] = []
    previous = _chain_root(seed, reader_version, mode)
    for stage in STAGE_ORDER:
        family = STAGE_FAMILY[stage]
        status = "OK"
        reason = "ok"
        input_sha256: str | None = None
        output_sha256: str | None = None
        blockers = [up for up in _UPSTREAM[stage] if stage_outputs.get(up) is None]
        blockers += [doc for doc in _STAGE_DOCUMENTS[stage][1:] if doc not in bodies]
        if intakes[family].read is None:
            status, reason = "FAIL_CLOSED", intakes[family].reason
        elif blockers:
            status, reason = "BLOCKED", f"blocked_by:{','.join(sorted(set(blockers)))}"
        else:
            input_sha256 = canonical_sha256(
                {
                    "documents": {doc: body_digests[doc] for doc in _STAGE_DOCUMENTS[stage]},
                    "upstream": {up: stage_outputs[up] for up in _UPSTREAM[stage]},
                }
            )
            try:
                report = _evaluate_stage(stage, bodies, reports, stage_outputs)
                output_sha256 = canonical_sha256(report)
            except (
                ContractValidationError,
                OpsecViolationError,
                StrictJSONError,
                ArithmeticError,
            ) as exc:
                status = "FAIL_CLOSED"
                reason = f"stage_evaluation_failed:{_rejection_reason(exc)}"
            else:
                reports[stage] = report
        stage_outputs[stage] = output_sha256
        link = {
            "stage": stage,
            "family": family,
            "status": status,
            "reason": reason,
            "input_sha256": input_sha256,
            "output_sha256": output_sha256,
        }
        previous = _chain_link(previous, link)
        link["chain_sha256"] = previous
        links.append(link)

    bench_report = reports.get("bench")
    result_summary = bench_report["result"] if bench_report else None
    pin_status = bench_report["pin_status"] if bench_report else "NOT_EVALUATED"
    pipeline_status = _expected_pipeline_status(result_summary, pin_status)

    manifest: dict[str, Any] = {
        "schema_version": BENCH_MANIFEST_SCHEMA_VERSION,
        "pipeline_revision": PIPELINE_REVISION,
        "seed": seed,
        "reader_version": reader_version,
        "requested_mode": mode,
        "mode": effective_mode,
        "pipeline_status": pipeline_status,
        "safety": dict(_SAFETY_BLOCK),
        "contract_pins": [
            {
                "family": family,
                "source": intakes[family].source,
                "peer_status": intakes[family].peer_status,
                "schema_version": read.schema_version if read else None,
                "compat": read.compat if read else None,
                "document_sha256": read.document_sha256 if read else None,
                "body_sha256": body_digests.get(family),
                "reason": intakes[family].reason,
            }
            for family in INTEGRATION_FAMILIES
            for read in (intakes[family].read,)
        ],
        "schema_pins": _schema_pins(),
        "stage_chain": links,
        "chain_head_sha256": previous,
        "result": result_summary,
        "result_sha256": bench_report["result_sha256"] if bench_report else None,
        "pin_status": pin_status,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    violations = schema_violations(manifest, load_bench_manifest_schema())
    if violations:
        raise ContractValidationError(f"generated manifest violates its schema: {violations[:3]}")

    result = {
        "pipeline_status": pipeline_status,
        "manifest": manifest,
        "capability_report": _capability_report(
            mode=mode,
            effective_mode=effective_mode,
            intakes=intakes,
            manifest_dir=manifest_dir,
            entry_points_fn=entry_points_fn,
        ),
        "stages": {stage: reports.get(stage) for stage in STAGE_ORDER},
    }
    assert_integration_opsec_clean(result, label="integration_pipeline_output")
    return result


# -------------------------------------------------------------------------- verification


@dataclass(frozen=True, slots=True)
class ManifestVerification:
    """Outcome of verifying a bench manifest: integrity first, then reproduction."""

    ok: bool
    integrity: str
    reproduction: str
    reason: str
    manifest_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "integrity": self.integrity,
            "reproduction": self.reproduction,
            "reason": self.reason,
            "manifest_sha256": self.manifest_sha256,
        }


def _rejected(reason: str) -> ManifestVerification:
    return ManifestVerification(False, "REJECTED", "NOT_ATTEMPTED", reason, None)


def _is_neg_zero(value: Any) -> bool:
    return isinstance(value, float) and value == 0.0 and math.copysign(1.0, value) < 0.0


def _expected_pipeline_status(result: Mapping[str, Any] | None, pin_status: str) -> str:
    """Derive the deterministic pipeline status from the bench result and pin status."""
    if result is None:
        return "FAIL_CLOSED"
    if pin_status == "MISMATCH":
        return "PIN_MISMATCH"
    if result["placed_count"] == 0:
        return "NO_ADMISSIBLE_PLACEMENT"
    if result["unplaced_count"] > 0 or not result["aggregate_envelope_ok"]:
        return "PARTIAL"
    return "PASS"


def _result_consistency_error(result: Mapping[str, Any], reader_version: int) -> str | None:
    """Return a rejection reason if result counts, regimes, or totals are inconsistent."""
    workload_count = result["workload_count"]
    placed_count = result["placed_count"]
    unplaced_count = result["unplaced_count"]
    admissible_candidates = result["admissible_candidates"]
    sm75_counts = result["sm75_regime_counts"]
    selected_counts = result["selected_regime_counts"]
    total_latency_s = result["total_latency_s"]
    total_joules = result["total_joules"]

    counts = (
        workload_count,
        placed_count,
        unplaced_count,
        admissible_candidates,
        *sm75_counts.values(),
        *selected_counts.values(),
    )
    if not all(is_exact_int(value) and value >= 0 for value in counts):
        return "result_counts_inconsistent"
    if (
        workload_count < 1
        or workload_count > MAX_WORKLOADS
        or placed_count > MAX_WORKLOADS
        or unplaced_count > MAX_WORKLOADS
        or placed_count + unplaced_count != workload_count
    ):
        return "result_counts_inconsistent"
    max_pairs = MAX_LIST_ITEMS * MAX_LIST_ITEMS
    if admissible_candidates > max_pairs or sum(sm75_counts.values()) > max_pairs:
        return "result_counts_inconsistent"
    if sum(selected_counts.values()) != placed_count:
        return "result_counts_inconsistent"
    if admissible_candidates == 0 and placed_count > 0:
        return "result_counts_inconsistent"
    if any(selected_counts[regime] > 0 and sm75_counts[regime] == 0 for regime in _REGIMES):
        return "result_regime_counts_inconsistent"
    has_sm75_selected = any(selected_counts[regime] > 0 for regime in _REGIMES)
    has_native_selected = selected_counts["NATIVE"] > 0
    if admissible_candidates < int(has_sm75_selected) + int(has_native_selected):
        return "result_regime_counts_inconsistent"
    if reader_version == 1 and (
        sm75_counts["WMMA"] != 0
        or sm75_counts["HYBRID"] != 0
        or selected_counts["WMMA"] != 0
        or selected_counts["HYBRID"] != 0
    ):
        return "result_regime_counts_inconsistent"
    if (
        not is_finite_number(total_latency_s)
        or not is_finite_number(total_joules)
        or _is_neg_zero(total_latency_s)
        or _is_neg_zero(total_joules)
    ):
        return "result_totals_inconsistent"
    if placed_count == 0 and (total_latency_s != 0 or total_joules != 0):
        return "result_totals_inconsistent"
    if placed_count > 0 and (total_latency_s <= 0 or total_joules <= 0):
        return "result_totals_inconsistent"
    return None


def _manifest_integrity_error(manifest: Mapping[str, Any]) -> str | None:
    """Return a rejection reason if ``manifest`` is not internally consistent, else ``None``."""
    violations = schema_violations(manifest, load_bench_manifest_schema())
    if violations:
        return f"schema_violation:{_safe_text(violations[0])}"

    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if canonical_sha256(body) != manifest["manifest_sha256"]:
        return "manifest_digest_mismatch"

    if (
        not is_exact_int(manifest["pipeline_revision"])
        or manifest["pipeline_revision"] != PIPELINE_REVISION
    ):
        return "pipeline_revision_mismatch"
    if not is_exact_int(manifest["seed"]) or not is_exact_int(manifest["reader_version"]):
        return "manifest_types_inconsistent"

    safety = manifest["safety"]
    credit = safety["speculative_credit_w"]
    if (
        safety["simulation_only"] is not True
        or isinstance(credit, bool)
        or not is_finite_number(credit)
        or credit != 0
        or _is_neg_zero(credit)
        or safety["live_side_effects"] is not False
    ):
        return "safety_block_violation"

    if manifest["schema_pins"] != _schema_pins():
        return "schema_pins_mismatch"
    pins = manifest["contract_pins"]
    if [pin["family"] for pin in pins] != list(INTEGRATION_FAMILIES):
        return "contract_pins_out_of_order"
    peer_supplied = sum(1 for pin in pins if pin["source"] not in (SOURCE_BUILTIN, SOURCE_NONE))
    expected_mode = (
        "standalone"
        if peer_supplied == 0
        else "integrated"
        if peer_supplied == len(INTEGRATION_FAMILIES)
        else "partial"
    )
    if manifest["mode"] != expected_mode:
        return "mode_inconsistent"
    previous = _chain_root(manifest["seed"], manifest["reader_version"], manifest["requested_mode"])
    for stage, pin, link in zip(STAGE_ORDER, pins, manifest["stage_chain"], strict=True):
        if link["stage"] != stage or link["family"] != STAGE_FAMILY[stage]:
            return "stage_chain_out_of_order"
        if pin["source"] in (SOURCE_BUILTIN, SOURCE_NONE):
            if pin["peer_status"] != str(PeerStatus.COULD_NOT_LOOK):
                return "contract_pin_status_inconsistent"
        elif pin["peer_status"] not in (str(PeerStatus.DISCOVERED), str(PeerStatus.REJECTED)):
            return "contract_pin_status_inconsistent"
        has_doc_fields = (
            pin["schema_version"] is not None,
            pin["compat"] is not None,
            pin["document_sha256"] is not None,
            pin["body_sha256"] is not None,
        )
        if any(has_doc_fields) and not all(has_doc_fields):
            return "contract_pin_fields_inconsistent"
        pin_failed = pin["peer_status"] == str(PeerStatus.REJECTED) or pin["source"] == SOURCE_NONE
        if pin_failed and (any(has_doc_fields) or link["status"] != "FAIL_CLOSED"):
            return "contract_pin_status_inconsistent"
        if not pin_failed and not all(has_doc_fields):
            return "contract_pin_fields_inconsistent"
        if (link["status"] == "OK") != (link["output_sha256"] is not None):
            return "stage_chain_status_inconsistent"
        previous = _chain_link(previous, link)
        if link["chain_sha256"] != previous:
            return "stage_chain_broken"
    if manifest["chain_head_sha256"] != previous:
        return "stage_chain_head_mismatch"

    requested_mode = manifest["requested_mode"]
    reader_version = manifest["reader_version"]
    if requested_mode == "standalone" and any(pin["source"] != SOURCE_BUILTIN for pin in pins):
        return "mode_inconsistent"
    if requested_mode == "integrated" and any(pin["source"] == SOURCE_BUILTIN for pin in pins):
        return "mode_inconsistent"
    if requested_mode == "auto" and any(pin["source"] == SOURCE_NONE for pin in pins):
        return "mode_inconsistent"

    body_digests: dict[str, str] = {}
    for pin in pins:
        if pin["body_sha256"] is None:
            continue
        family = pin["family"]
        prefix = f"boylenet.integration.{family}.v"
        schema_version = pin["schema_version"]
        if not schema_version.startswith(prefix):
            return "contract_pin_fields_inconsistent"
        version_text = schema_version[len(prefix) :]
        if not version_text.isdigit():
            return "contract_pin_fields_inconsistent"
        doc_version = int(version_text)
        if pin["source"] == SOURCE_BUILTIN and doc_version != LATEST_CONTRACT_VERSION:
            return "contract_pin_fields_inconsistent"
        expected_compat = (
            "exact"
            if doc_version == reader_version
            else "upgraded"
            if doc_version < reader_version
            else "downgraded"
        )
        if pin["compat"] != expected_compat:
            return "contract_pin_fields_inconsistent"
        body_digests[family] = pin["body_sha256"]

    stage_outputs: dict[str, str | None] = {}
    for stage, pin, link in zip(STAGE_ORDER, pins, manifest["stage_chain"], strict=True):
        pin_failed = pin["peer_status"] == str(PeerStatus.REJECTED) or pin["source"] == SOURCE_NONE
        blockers = [up for up in _UPSTREAM[stage] if stage_outputs.get(up) is None]
        blockers += [doc for doc in _STAGE_DOCUMENTS[stage][1:] if doc not in body_digests]
        if pin_failed:
            if (
                link["status"] != "FAIL_CLOSED"
                or link["input_sha256"] is not None
                or link["reason"] != pin["reason"]
            ):
                return "stage_chain_status_inconsistent"
        elif blockers:
            expected_blocked_reason = f"blocked_by:{','.join(sorted(set(blockers)))}"
            if (
                link["status"] != "BLOCKED"
                or link["input_sha256"] is not None
                or link["reason"] != expected_blocked_reason
            ):
                return "stage_chain_status_inconsistent"
        else:
            if link["status"] == "BLOCKED":
                return "stage_chain_status_inconsistent"
            if link["status"] == "OK" and link["reason"] != "ok":
                return "stage_chain_status_inconsistent"
            if link["status"] == "FAIL_CLOSED" and not link["reason"].startswith(
                "stage_evaluation_failed:"
            ):
                return "stage_chain_status_inconsistent"
            expected_input = canonical_sha256(
                {
                    "documents": {doc: body_digests[doc] for doc in _STAGE_DOCUMENTS[stage]},
                    "upstream": {up: stage_outputs[up] for up in _UPSTREAM[stage]},
                }
            )
            if link["input_sha256"] != expected_input:
                return "stage_input_digest_mismatch"
        stage_outputs[stage] = link["output_sha256"]

    result = manifest["result"]
    all_ok = all(link["status"] == "OK" for link in manifest["stage_chain"])
    if (result is None) == all_ok or (manifest["result_sha256"] is None) == all_ok:
        return "result_presence_inconsistent"
    if result is not None:
        if result_digest(result, stage_outputs) != manifest["result_sha256"]:
            return "result_digest_mismatch"
        # The bench stage report is fully recoverable from the manifest, which binds
        # the result summary and pin status into the stage hash chain.
        bench_report = {
            "stage": "bench",
            "plan_seed": manifest["seed"],
            "result": result,
            "result_sha256": manifest["result_sha256"],
            "pin_status": manifest["pin_status"],
        }
        if canonical_sha256(bench_report) != stage_outputs["bench"]:
            return "bench_output_mismatch"
        if manifest["pin_status"] == "NOT_EVALUATED":
            return "pin_status_inconsistent"
        if reader_version == 1 and manifest["pin_status"] != "UNPINNED":
            return "pin_status_inconsistent"
        if (manifest["pin_status"] == "MISMATCH") != (
            manifest["pipeline_status"] == "PIN_MISMATCH"
        ):
            return "pin_status_inconsistent"
        result_error = _result_consistency_error(result, reader_version)
        if result_error is not None:
            return result_error
    elif manifest["pin_status"] != "NOT_EVALUATED":
        return "pin_status_inconsistent"

    expected_status = _expected_pipeline_status(result, manifest["pin_status"])
    if manifest["pipeline_status"] != expected_status:
        return "pipeline_status_inconsistent"
    return None


def verify_bench_manifest(
    raw: Any,
    *,
    reproduce: bool = True,
    documents: Mapping[str, Any] | None = None,
    payload_dir: str | Path | None = None,
    entry_points_fn: Callable[[str], Iterable[Any]] | None = None,
) -> ManifestVerification:
    """Verify a bench manifest and, optionally, reproduce it from its seed.

    Integrity covers the bundled schema, the manifest digest, the safety block,
    the stage hash chain, and the result digest. It shows the manifest is
    self-consistent, not who wrote it: manifests are not signed, so only
    reproduction ties the figures to the documents. Reproduction re-runs the
    pipeline with the manifest's seed, mode, and reader version and compares
    manifest digests. A manifest built from peer documents can only be
    reproduced when those documents are supplied again; otherwise reproduction
    is ``COULD_NOT_LOOK`` and the verification is not ``ok``.

    Never raises on a bad manifest: every failure is a structured rejection.
    """
    try:
        manifest = strict_loads(raw) if isinstance(raw, (str, bytes)) else raw
        if not isinstance(manifest, Mapping):
            return _rejected("manifest_root_not_an_object")
        assert_integration_opsec_clean(manifest, label="bench_manifest")
        error = _manifest_integrity_error(manifest)
    except OpsecViolationError:
        return _rejected("opsec_gate_rejected")
    except StrictJSONError:
        return _rejected("strict_json_rejected")
    if error is not None:
        return _rejected(error)

    digest = manifest["manifest_sha256"]
    if not reproduce:
        return ManifestVerification(True, "VERIFIED", "SKIPPED", "integrity_only", digest)

    needs_peers = any(pin["source"] != SOURCE_BUILTIN for pin in manifest["contract_pins"])
    if needs_peers and documents is None and payload_dir is None and entry_points_fn is None:
        return ManifestVerification(
            False, "VERIFIED", "COULD_NOT_LOOK", "peer_documents_not_supplied", digest
        )
    try:
        rerun = run_integration_pipeline(
            seed=manifest["seed"],
            mode=manifest["requested_mode"],
            reader_version=manifest["reader_version"],
            documents=documents,
            payload_dir=payload_dir,
            entry_points_fn=entry_points_fn,
        )
    except (ContractValidationError, OpsecViolationError, StrictJSONError) as exc:
        return ManifestVerification(
            False, "VERIFIED", "DIVERGED", f"rerun_failed:{_rejection_reason(exc)}", digest
        )
    if rerun["manifest"]["manifest_sha256"] != digest:
        return ManifestVerification(
            False, "VERIFIED", "DIVERGED", "rerun_manifest_digest_differs", digest
        )
    return ManifestVerification(True, "VERIFIED", "REPRODUCED", "verified", digest)


__all__ = [
    "BENCH_MANIFEST_SCHEMA_VERSION",
    "INTEGRATION_ENTRY_POINT_GROUP",
    "PIPELINE_MODES",
    "PIPELINE_REVISION",
    "STAGE_FAMILY",
    "STAGE_ORDER",
    "V26_CAPABILITY_IDS",
    "V26_COMPOSITION_SCHEMA_VERSION",
    "ManifestVerification",
    "build_v26_reference_bundle",
    "evaluate_atlas",
    "evaluate_bench",
    "evaluate_grid",
    "evaluate_placement",
    "evaluate_turing",
    "result_digest",
    "run_integration_pipeline",
    "run_v26_composition_pipeline",
    "verify_bench_manifest",
]
