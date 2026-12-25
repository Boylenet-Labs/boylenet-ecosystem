"""Standalone adapters for Bench, Fabric, Triad, Multipath, and Turing receipts."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any, Final

from boylenet_ecosystem.contracts import (
    CapabilityManifest,
    ContractValidationError,
    NormalizedReceipt,
    PowerProvenance,
    SideEffectFlags,
    build_power_provenance,
    classify_schema_version,
    make_receipt,
    require_bool_field,
    require_optional_bool_field,
    validate_receipt,
)
from boylenet_ecosystem.opsec import assert_opsec_clean
from boylenet_ecosystem.strict_json import is_exact_int, is_finite_number, strict_loads

BENCH_CAPABILITY: Final[CapabilityManifest] = CapabilityManifest(
    project_id="boylenet-bench",
    version="0.1.0",
    role="benchmark_verifier",
    execution_mode="offline_analysis",
    side_effects=SideEffectFlags(),
    consumes_schemas=(
        "boylenet-bench/v1",
        "fabric.dual_t4_gpu_codec_ab.v1",
        "triad.v1",
        "netns-asym-bench-v1",
        "boylenet.multipath.netns_inverted_and_4modes.v1",
        "boylenet.bd.workload.v1",
    ),
    produces_schemas=("boylenet.ecosystem.receipt.v1",),
    power_meter_sources=(
        "rapl_pkg",
        "rapl_psys",
        "nvml_board",
        "wall_ups",
        "pdu_outlet",
        "redfish_psu",
        "external_wall_meter",
    ),
    legacy_adapted=False,
    source_schema="boylenet-bench/v1",
    notes="Validates current v1 and legacy v0 receipts with strict power provenance enforcement.",
)


def _decode(raw: Mapping[str, Any] | str | bytes, label: str) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        parsed = strict_loads(raw)
        if not isinstance(parsed, Mapping):
            raise ContractValidationError(f"{label} root must be an object")
        return parsed
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError(f"{label} must be a mapping or strict JSON")


_WALL_INCLUSION_CLAIM_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:includes?|including)\s+(?:external\s+)?wall\b|\bwall(?:-meter)?\s+overhead\s+included\b"
)


def _normalize_timestamp(raw_ts: Any) -> str | None:
    if raw_ts is None:
        return None
    if not isinstance(raw_ts, str):
        raise ContractValidationError("timestamp must be a string or null")
    if len(raw_ts) == 20 and raw_ts.endswith("Z"):
        return raw_ts
    if len(raw_ts) == 10 and raw_ts[4] == "-" and raw_ts[7] == "-":
        return f"{raw_ts}T00:00:00Z"
    if "T" in raw_ts:
        try:
            dt = datetime.fromisoformat(raw_ts)
        except ValueError as exc:
            raise ContractValidationError(f"invalid timestamp: {raw_ts!r}") from exc
        if dt.tzinfo is not None:
            return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    raise ContractValidationError(f"invalid timestamp: {raw_ts!r}")


def adapt_bench_receipt(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Adapt a ``boylenet-bench/v1`` or legacy ``v0``/unversioned benchmark receipt."""
    data = _decode(raw, "bench_receipt")
    assert_opsec_clean(data, label="bench_receipt")
    cls = classify_schema_version(data, family_hint="boylenet-bench")

    run_id = data.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ContractValidationError("bench receipt requires non-empty run_id")
    trials = data.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ContractValidationError("bench receipt requires non-empty trials list")

    power_entries: list[PowerProvenance] = []
    ok_trials = 0
    for idx, trial in enumerate(trials):
        if not isinstance(trial, Mapping):
            raise ContractValidationError(f"bench trials[{idx}] must be an object")
        if trial.get("status", "ok") == "ok":
            ok_trials += 1
        rapl = trial.get("rapl_power")
        if isinstance(rapl, Mapping):
            meter = str(rapl.get("meter_source", "rapl_pkg"))
            wall_flag = require_optional_bool_field(
                rapl, "includes_wall_overhead", field="bench rapl_power.includes_wall_overhead"
            )
            power_entries.append(
                build_power_provenance(
                    meter,
                    includes_wall_overhead=wall_flag,
                    power_w=rapl.get("mean_power_w"),
                    energy_j=rapl.get("energy_j"),
                    duration_s=rapl.get("duration_s"),
                )
            )
        nvml = trial.get("nvml_thermal")
        if isinstance(nvml, Mapping) and ("energy_j" in nvml or "power_draw_mean_w" in nvml):
            power_entries.append(
                build_power_provenance(
                    "nvml_board",
                    includes_wall_overhead=require_optional_bool_field(
                        nvml,
                        "includes_wall_overhead",
                        field="bench nvml_thermal.includes_wall_overhead",
                    ),
                    power_w=nvml.get("power_draw_mean_w"),
                    energy_j=nvml.get("energy_j"),
                    duration_s=trial.get("duration_s"),
                )
            )
        wall = trial.get("wall_power")
        if isinstance(wall, Mapping):
            meter = str(wall.get("meter_source", "external_wall_meter"))
            power_entries.append(
                build_power_provenance(
                    meter,
                    includes_wall_overhead=require_optional_bool_field(
                        wall,
                        "includes_wall_overhead",
                        field="bench wall_power.includes_wall_overhead",
                    ),
                    power_w=wall.get("mean_power_w"),
                    energy_j=wall.get("energy_j"),
                    duration_s=wall.get("duration_s"),
                )
            )

    summary = data.get("summary_metrics", {})
    metrics: dict[str, float | int | str | bool] = {
        "trial_count": len(trials),
        "ok_trial_count": ok_trials,
    }
    if isinstance(summary, Mapping):
        for k, v in summary.items():
            if not isinstance(k, str):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not is_finite_number(v):
                raise ContractValidationError(
                    f"bench summary_metrics[{k!r}] must be finite"
                )
            if isinstance(v, (bool, str)) or is_finite_number(v):
                metrics[k] = v

    top_synthetic = require_bool_field(data, "synthetic", default=False, field="bench synthetic")
    meta = data.get("metadata")
    if meta is None:
        meta_synthetic = False
    elif isinstance(meta, Mapping):
        meta_synthetic = require_bool_field(
            meta, "synthetic", default=False, field="bench metadata.synthetic"
        )
    else:
        raise ContractValidationError("bench receipt metadata must be an object")
    synthetic = top_synthetic or meta_synthetic
    return make_receipt(
        receipt_id=f"bench:{run_id}",
        producer="boylenet-bench",
        workload_id=run_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="ok" if ok_trials > 0 else "skipped",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=_normalize_timestamp(data.get("created_utc")),
        metrics=metrics,
        power_provenance=tuple(power_entries),
        notes="Normalized bench receipt with canonical power provenance verification.",
    )


def adapt_fabric_receipt(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Adapt Fabric ``fabric.dual_t4_gpu_codec_ab.v1``, matrix v1, or legacy v0 receipts."""
    data = _decode(raw, "fabric_receipt")
    assert_opsec_clean(data, label="fabric_receipt")
    cls = classify_schema_version(data, family_hint="fabric")

    results = data.get("results")
    if not isinstance(results, (list, dict)):
        raise ContractValidationError("fabric receipt requires results list or mapping")

    result_count = len(results)
    if result_count == 0:
        raise ContractValidationError("fabric receipt results must be non-empty")

    mode = str(data.get("mode", "offline"))
    synthetic = require_bool_field(
        data,
        "synthetic",
        default=(mode in {"dry_run", "synthetic", "simulated"}),
        field="fabric synthetic",
    )
    gpu_touched = require_bool_field(
        data, "gpu_touched", default=False, field="fabric gpu_touched"
    )
    codec_backend = str(data.get("codec_backend", "unknown"))
    workload_id = str(data.get("model_profile") or "fabric-codec-ab")

    metrics: dict[str, float | int | str | bool] = {
        "result_count": result_count,
        "codec_backend": codec_backend,
        "gpu_touched": gpu_touched,
    }
    mb = data.get("t4_standalone_microbench_ms")
    if is_finite_number(mb):
        metrics["t4_standalone_microbench_ms"] = float(mb)

    return make_receipt(
        receipt_id=f"fabric:{workload_id}",
        producer="fabric",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="simulated" if synthetic else "ok",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=_normalize_timestamp(data.get("timestamp_utc")),
        metrics=metrics,
        notes="Normalized Fabric receipt.",
    )


def adapt_triad_receipt(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Adapt Triad ``schema_version: 1`` (int) or legacy ``0``/unversioned receipts."""
    data = _decode(raw, "triad_receipt")
    assert_opsec_clean(data, label="triad_receipt")
    cls = classify_schema_version(data, family_hint="triad")

    if "platform" not in data or not isinstance(data["platform"], str):
        raise ContractValidationError("triad receipt requires platform string")

    power_entries: list[PowerProvenance] = []
    derived = data.get("derived_comparisons")
    metrics: dict[str, float | int | str | bool] = {"platform_present": True}
    if isinstance(derived, Mapping):
        nv = derived.get("npu_vs_cpu_minilm_fp32")
        if isinstance(nv, Mapping):
            npu_w = nv.get("npu_total_pkg_w")
            if npu_w is not None:
                power_entries.append(
                    build_power_provenance(
                        "rapl_pkg",
                        includes_wall_overhead=require_optional_bool_field(
                            nv,
                            "includes_wall_overhead",
                            field="triad npu_vs_cpu_minilm_fp32.includes_wall_overhead",
                        ),
                        power_w=npu_w,
                    )
                )
            speedup = nv.get("speedup_ratio")
            if is_finite_number(speedup):
                metrics["npu_vs_cpu_speedup_ratio"] = float(speedup)
        triad_agg = derived.get("triad_interference_and_aggregate")
        if isinstance(triad_agg, Mapping) and is_finite_number(
            triad_agg.get("aggregate_embed_sent_per_s")
        ):
            metrics["aggregate_embed_sent_per_s"] = float(triad_agg["aggregate_embed_sent_per_s"])

    meter_note = str(data.get("meter_methodology", ""))
    lowered_note = meter_note.lower()
    if "wall" in lowered_note and (
        "not external wall-meter" not in lowered_note
        or _WALL_INCLUSION_CLAIM_RE.search(lowered_note) is not None
    ):
        raise ContractValidationError(
            "triad RAPL methodology must not claim external wall-meter overhead"
        )

    workload_id = str(data.get("workload_id") or "triad-arrow-lake")
    synthetic = require_bool_field(data, "synthetic", default=False, field="triad synthetic")
    return make_receipt(
        receipt_id=f"triad:{workload_id}",
        producer="triad",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="ok",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=_normalize_timestamp(data.get("date")),
        metrics=metrics,
        power_provenance=tuple(power_entries),
        notes="Normalized Triad receipt (RAPL silicon power excludes wall overhead).",
    )


def adapt_multipath_receipt(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Adapt Multipath current v1 or previous ``netns-asym-bench-v1`` receipts."""
    data = _decode(raw, "multipath_receipt")
    assert_opsec_clean(data, label="multipath_receipt")
    cls = classify_schema_version(data, family_hint="multipath")

    if cls.source_schema == "boylenet.multipath.netns_inverted_and_4modes.v1":
        joined = data.get("joined_mp_join_verified_runs")
        extended = data.get("extended_suite_runs")
        if not isinstance(joined, (list, dict)) and not isinstance(extended, (list, dict)):
            raise ContractValidationError("multipath v1 receipt requires run arrays/objects")
        run_count = (len(joined) if isinstance(joined, (list, dict)) else 0) + (
            len(extended) if isinstance(extended, (list, dict)) else 0
        )
        workload_id = "multipath-netns-4modes"
    else:
        results = data.get("results")
        if not isinstance(results, (list, dict)) or len(results) == 0:
            raise ContractValidationError(
                "legacy multipath netns-asym-bench-v1 requires non-empty results"
            )
        run_count = len(results)
        workload_id = "multipath-netns-asym"

    synthetic = require_bool_field(data, "synthetic", default=False, field="multipath synthetic")
    measured = require_bool_field(data, "measured", default=True, field="multipath measured")
    return make_receipt(
        receipt_id=f"multipath:{workload_id}",
        producer="boylenet-multipath",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="ok",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=_normalize_timestamp(data.get("timestamp_utc")),
        metrics={"run_count": run_count, "measured": measured},
        notes="Normalized Multipath receipt.",
    )


def adapt_turing_receipt(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Adapt Turing v1 or unversioned legacy Turing benchmark receipts."""
    data = _decode(raw, "turing_receipt")
    assert_opsec_clean(data, label="turing_receipt")
    cls = classify_schema_version(data, family_hint="turing")

    device = data.get("device")
    cc = data.get("compute_capability")
    if not isinstance(device, str) or not device:
        raise ContractValidationError("turing receipt requires device string")
    if cc is None or not (isinstance(cc, str) or is_finite_number(cc)):
        raise ContractValidationError("turing receipt requires compute_capability")

    metrics: dict[str, float | int | str | bool] = {
        "device_present": True,
        "has_qwen3_e2e": isinstance(data.get("qwen3_1_7b_e2e"), Mapping),
        "has_sparse_qsa_e2e": isinstance(data.get("sparse_qsa_28layer_e2e"), Mapping),
    }
    workload_id = str(data.get("workload_id") or "turing-llm-e2e")
    synthetic = require_bool_field(data, "synthetic", default=False, field="turing synthetic")
    return make_receipt(
        receipt_id=f"turing:{workload_id}",
        producer="boylenet-turing",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="ok",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=_normalize_timestamp(data.get("timestamp_utc")),
        metrics=metrics,
        notes=(
            "Normalized Turing receipt (unversioned receipts marked legacy_adapted=True)."
        ),
    )


def validate_receipt_bundle(receipts: Iterable[NormalizedReceipt]) -> dict[str, Any]:
    """Validate every receipt in a bundle and summarize provenance & legacy adaptation."""
    items = list(receipts)
    if not items:
        raise ContractValidationError("receipt bundle cannot be empty")
    validated = [validate_receipt(r) for r in items]
    silicon_count = 0
    wall_count = 0
    legacy_count = 0
    for r in validated:
        if r.legacy_adapted:
            legacy_count += 1
        for p in r.power_provenance:
            if p.provenance_class == "silicon":
                silicon_count += 1
            else:
                wall_count += 1
    return {
        "valid": True,
        "receipt_count": len(validated),
        "legacy_adapted_count": legacy_count,
        "silicon_meter_readings": silicon_count,
        "wall_meter_readings": wall_count,
        "producers": sorted({r.producer for r in validated}),
        "total_metric_keys": sum(
            1
            for r in validated
            for k in r.metrics
            if is_exact_int(r.metrics[k]) or isinstance(r.metrics[k], (float, str, bool))
        ),
    }


def bench_synthetic_fixture() -> dict[str, Any]:
    """Return a clean OPSEC-safe synthetic ``boylenet-bench/v1`` receipt."""
    return {
        "schema_version": "boylenet-bench/v1",
        "run_id": "synthetic-ecosystem-001",
        "created_utc": "2026-12-25T05:00:00Z",
        "repo": "boylenet-bench",
        "metadata": {"synthetic": True},
        "summary_metrics": {"energy_j_median": 84.5, "speedup_median": 1.42},
        "trials": [
            {
                "trial_id": "trial-base-0",
                "status": "ok",
                "duration_s": 2.1,
                "rapl_power": {
                    "meter_source": "rapl_pkg",
                    "includes_wall_overhead": False,
                    "mean_power_w": 45.9,
                    "energy_j": 96.4,
                    "duration_s": 2.1,
                },
                "nvml_thermal": {
                    "power_draw_mean_w": 57.1,
                    "energy_j": 120.0,
                },
            },
            {
                "trial_id": "trial-cand-0",
                "status": "ok",
                "duration_s": 1.48,
                "wall_power": {
                    "meter_source": "external_wall_meter",
                    "includes_wall_overhead": True,
                    "mean_power_w": 112.0,
                    "energy_j": 165.8,
                    "duration_s": 1.48,
                },
            },
        ],
    }
