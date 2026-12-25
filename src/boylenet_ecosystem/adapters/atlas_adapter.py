"""Standalone adapter for ``boylenet-atlas`` current (v1) and legacy (v0) manifests."""

from __future__ import annotations

from collections.abc import Mapping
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
from boylenet_ecosystem.opsec import assert_opsec_clean
from boylenet_ecosystem.strict_json import is_exact_int, strict_loads

ATLAS_CAPABILITY: Final[CapabilityManifest] = CapabilityManifest(
    project_id="boylenet-atlas",
    version="0.1.0",
    role="topology",
    execution_mode="offline_analysis",
    side_effects=SideEffectFlags(),
    consumes_schemas=(),
    produces_schemas=("atlas.v1", "boylenet.ecosystem.receipt.v1"),
    power_meter_sources=(),
    legacy_adapted=False,
    source_schema="atlas.v1",
    notes="Sanitized hardware topology adapter supporting atlas.v1 and legacy v0 node manifests.",
)


def _decode(raw: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        parsed = strict_loads(raw)
        if not isinstance(parsed, Mapping):
            raise ContractValidationError("atlas manifest root must be an object")
        return parsed
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError("atlas manifest must be a mapping or strict JSON")


def _extract_node_count_and_hybrid(node: Mapping[str, Any]) -> tuple[int, bool]:
    cpu = node.get("cpu")
    if isinstance(cpu, Mapping):
        logical = cpu.get("total_logical_processors")
        hybrid = require_bool_field(cpu, "is_hybrid", default=False, field="atlas cpu.is_hybrid")
        if logical is None:
            recon = cpu.get("core_id_reconciliation")
            logical = recon.get("canonical_physical_cores", 0) if isinstance(recon, Mapping) else 0
        if not is_exact_int(logical) or logical < 0:
            raise ContractValidationError(
                "atlas cpu logical processor count must be non-negative int"
            )
        return int(logical), hybrid
    legacy_cores = node.get("cpu_cores", 0)
    if not is_exact_int(legacy_cores) or legacy_cores < 0:
        raise ContractValidationError("atlas legacy cpu_cores must be non-negative int")
    return int(legacy_cores), require_bool_field(
        node, "is_hybrid", default=False, field="atlas node.is_hybrid"
    )


def adapt_atlas_manifest(raw: Mapping[str, Any] | str | bytes) -> NormalizedReceipt:
    """Adapt an Atlas v1 (cluster or node) or legacy v0/unversioned manifest into a receipt."""
    data = _decode(raw)
    assert_opsec_clean(data, label="atlas_manifest")
    cls = classify_schema_version(data, family_hint="atlas")

    if cls.schema_generation == "current_v1":
        if cls.source_schema != "atlas.v1":
            raise ContractValidationError(f"unexpected atlas v1 schema: {cls.source_schema!r}")
        manifest_type = data.get("manifest_type", "node")
        if manifest_type == "cluster" or "nodes" in data:
            nodes = data.get("nodes")
            if not isinstance(nodes, list) or not nodes:
                raise ContractValidationError(
                    "atlas cluster manifest requires non-empty nodes list"
                )
            links = data.get("inter_node_links", [])
            if not isinstance(links, list):
                raise ContractValidationError("inter_node_links must be a list")
            total_lps = 0
            any_hybrid = False
            for node in nodes:
                if not isinstance(node, Mapping) or not isinstance(node.get("node_id"), str):
                    raise ContractValidationError("each atlas node must be an object with node_id")
                lp, hyb = _extract_node_count_and_hybrid(node)
                total_lps += lp
                any_hybrid = any_hybrid or hyb
            workload_id = str(data.get("cluster_id") or "atlas-cluster")
            node_count = len(nodes)
            link_count = len(links)
        else:
            if not isinstance(data.get("node_id"), str) or not data["node_id"]:
                raise ContractValidationError("atlas node manifest requires node_id")
            total_lps, any_hybrid = _extract_node_count_and_hybrid(data)
            workload_id = data["node_id"]
            node_count = 1
            link_count = 0
        raw_ts = data.get("captured_at_utc")
        provenance = str(data.get("provenance", ""))
        explicit_synthetic = require_bool_field(
            data, "synthetic", default=False, field="atlas synthetic"
        )
        synthetic = explicit_synthetic or ("SYNTHETIC" in provenance.upper())
    else:
        node_id = data.get("node_id") or data.get("cluster_id")
        if not isinstance(node_id, str) or not node_id:
            raise ContractValidationError("legacy atlas manifest requires node_id or cluster_id")
        total_lps, any_hybrid = _extract_node_count_and_hybrid(data)
        workload_id = node_id
        node_count = 1
        link_count = 0
        raw_ts = data.get("captured_at_utc")
        synthetic = require_bool_field(data, "synthetic", default=True, field="atlas synthetic")

    timestamp_utc = (
        raw_ts if isinstance(raw_ts, str) and raw_ts.endswith("Z") and len(raw_ts) == 20 else None
    )
    receipt_id = f"atlas:{workload_id}"
    return make_receipt(
        receipt_id=receipt_id,
        producer="boylenet-atlas",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="ok",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=timestamp_utc,
        metrics={
            "node_count": node_count,
            "link_count": link_count,
            "total_logical_processors": total_lps,
            "has_hybrid_cpu": any_hybrid,
        },
        notes="Adapted via standalone atlas_adapter (no sibling atlas import).",
    )


def atlas_synthetic_fixture() -> dict[str, Any]:
    """Return a clean OPSEC-safe synthetic ``atlas.v1`` heterogeneous cluster fixture."""
    return {
        "schema_version": "atlas.v1",
        "manifest_type": "cluster",
        "opsec_profile": "PUBLIC_SAFE",
        "provenance": "SYNTHETIC_ILLUSTRATIVE_EXAMPLE",
        "cluster_id": "synthetic-ref-cluster-01",
        "captured_at_utc": "2026-12-25T05:00:00Z",
        "nodes": [
            {
                "node_id": "node-edge-01",
                "cpu": {
                    "sku_model": "Synthetic Hybrid SoC (6P+8E)",
                    "is_hybrid": True,
                    "total_logical_processors": 14,
                    "core_id_reconciliation": {"canonical_physical_cores": 14},
                },
            },
            {
                "node_id": "node-gpu-01",
                "cpu": {
                    "sku_model": "Synthetic Dual-GPU Host",
                    "is_hybrid": False,
                    "total_logical_processors": 32,
                    "core_id_reconciliation": {"canonical_physical_cores": 16},
                },
            },
        ],
        "inter_node_links": [
            {
                "link_id": "link-01",
                "from_node": "node-edge-01",
                "to_node": "node-gpu-01",
                "nominal_gbps": 25.0,
            }
        ],
    }
