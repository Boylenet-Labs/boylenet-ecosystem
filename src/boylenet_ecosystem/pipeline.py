"""End-to-end standalone ecosystem demonstration pipeline."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from boylenet_ecosystem.adapters import (
    adapt_atlas_manifest,
    adapt_bd_workload_receipt,
    adapt_bench_receipt,
    adapt_fabric_receipt,
    adapt_triad_receipt,
    atlas_synthetic_fixture,
    bd_synthetic_fixture,
    bench_synthetic_fixture,
    build_public_snapshot_v1,
    grid_synthetic_fixtures,
    simulate_dry_run_admission,
    validate_receipt_bundle,
    verify_public_snapshot,
)
from boylenet_ecosystem.discovery import DEFAULT_EXPECTED_PEERS, discover_capabilities
from boylenet_ecosystem.opsec import assert_opsec_clean
from boylenet_ecosystem.strict_json import canonical_dumps


def _synthetic_fabric_fixture() -> dict[str, Any]:
    return {
        "schema": "fabric.dual_t4_gpu_codec_ab.v1",
        "mode": "synthetic",
        "synthetic": True,
        "gpu_touched": False,
        "model_profile": "synthetic-codec-ab",
        "codec_backend": "reference-cpu",
        "t4_standalone_microbench_ms": 1.25,
        "results": [{"trial": 0, "latency_ms": 4.2, "throughput_gbps": 6.4}],
    }


def _synthetic_triad_fixture() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "date": "2026-12-25",
        "platform": "Synthetic Hybrid Reference Platform",
        "synthetic": True,
        "meter_methodology": (
            "Synthetic on-package Intel RAPL counters (pkg/psys). "
            "These are NOT external wall-meter measurements."
        ),
        "derived_comparisons": {
            "npu_vs_cpu_minilm_fp32": {
                "speedup_ratio": 1.033,
                "npu_total_pkg_w": 17.2,
                "includes_wall_overhead": False,
            },
            "triad_interference_and_aggregate": {
                "aggregate_embed_sent_per_s": 243.58,
            },
        },
    }


def run_demo_pipeline(
    *,
    manifest_dir: str | Path | None = None,
    entry_points_fn: Callable[[str], Iterable[Any]] | None = None,
    published_epoch: int = 1_798_174_800,
    now_epoch: int = 1_798_174_860,
) -> dict[str, Any]:
    """Execute the full standalone ecosystem pipeline with zero sibling or Hub access.

    Stages:
      1. Atlas topology fixture -> NormalizedReceipt
      2. Optional Capability Discovery (missing peers -> COULD_NOT_LOOK)
      3. Grid simulation_only dry-run admission
      4. Fabric + Triad + BD receipts adapted into NormalizedReceipt
      5. Bench receipt + full bundle validation
      6. Observatory allowlisted ``public_snapshot.v1`` emission
      7. Fail-closed ``ClientVerifier`` verification
    """
    atlas_receipt = adapt_atlas_manifest(atlas_synthetic_fixture())
    discovery_records = discover_capabilities(
        expected_peers=DEFAULT_EXPECTED_PEERS,
        manifest_dir=manifest_dir,
        entry_points_fn=entry_points_fn,
    )

    policy, job, telemetry = grid_synthetic_fixtures()
    admission = simulate_dry_run_admission(policy, job, telemetry)

    fabric_receipt = adapt_fabric_receipt(_synthetic_fabric_fixture())
    triad_receipt = adapt_triad_receipt(_synthetic_triad_fixture())
    bd_receipt = adapt_bd_workload_receipt(bd_synthetic_fixture())
    bench_receipt = adapt_bench_receipt(bench_synthetic_fixture())

    all_receipts = [
        atlas_receipt,
        admission.receipt,
        fabric_receipt,
        triad_receipt,
        bd_receipt,
        bench_receipt,
    ]
    bundle_summary = validate_receipt_bundle(all_receipts)

    snapshot = build_public_snapshot_v1(
        published_epoch=published_epoch,
        data_mode="SIMULATED",
        min_delay_seconds=300,
        freshness_ttl_seconds=180,
        status="ACTIVE",
        cluster_utilization_pct=44,
        power_envelope_pct=35,
        aggregate_envelope_w=1000,
        active_workloads_count=len(all_receipts),
        aggregate_fabric_gbps=14.3,
        layer_activity={"l1": "ACTIVE", "l2": "ACTIVE", "l3": "ACTIVE", "l4": "ACTIVE"},
    )
    verification = verify_public_snapshot(canonical_dumps(snapshot), now_epoch=now_epoch)

    result: dict[str, Any] = {
        "pipeline_status": "PASS"
        if (verification.state == "ACTIVE" and verification.is_fresh)
        else "FAIL",
        "atlas": atlas_receipt.to_dict(),
        "discovery": [rec.to_dict() for rec in discovery_records],
        "grid_admission": {
            "decision": admission.decision,
            "policy_id": admission.policy_id,
            "job_id": admission.job_id,
            "circuit_id": admission.circuit_id,
            "projected_w": admission.projected_w,
            "effective_cap_w": admission.effective_cap_w,
            "receipt": admission.receipt.to_dict(),
        },
        "receipts": [
            r.to_dict() for r in (fabric_receipt, triad_receipt, bd_receipt, bench_receipt)
        ],
        "bench_bundle_validation": bundle_summary,
        "observatory_snapshot": snapshot,
        "client_verification": {
            "state": str(verification.state),
            "is_fresh": verification.is_fresh,
            "reason": verification.reason,
            "data_mode": str(verification.data_mode) if verification.data_mode else None,
            "snapshot_sha256": verification.snapshot_sha256,
            "published_utc": verification.published_utc,
            "age_seconds": verification.age_seconds,
            "data_age_lower_bound_seconds": verification.data_age_lower_bound_seconds,
        },
    }
    assert_opsec_clean(result, label="demo_pipeline_output")
    return result
