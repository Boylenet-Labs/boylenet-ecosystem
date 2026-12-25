"""Standalone ecosystem adapters with zero sibling-repo imports."""

from boylenet_ecosystem.adapters.atlas_adapter import (
    ATLAS_CAPABILITY,
    adapt_atlas_manifest,
    atlas_synthetic_fixture,
)
from boylenet_ecosystem.adapters.bd_workload_adapter import (
    BD_CAPABILITY,
    adapt_bd_workload_receipt,
    bd_synthetic_fixture,
)
from boylenet_ecosystem.adapters.bench_adapter import (
    BENCH_CAPABILITY,
    adapt_bench_receipt,
    adapt_fabric_receipt,
    adapt_multipath_receipt,
    adapt_triad_receipt,
    adapt_turing_receipt,
    bench_synthetic_fixture,
    validate_receipt_bundle,
)
from boylenet_ecosystem.adapters.grid_adapter import (
    GRID_CAPABILITY,
    GridAdmissionResult,
    adapt_grid_policy,
    grid_synthetic_fixtures,
    simulate_dry_run_admission,
)
from boylenet_ecosystem.adapters.observatory_adapter import (
    OBSERVATORY_CAPABILITY,
    ClientState,
    DataMode,
    VerificationResult,
    adapt_observatory_snapshot,
    build_public_snapshot_v1,
    observatory_synthetic_snapshot,
    verify_public_snapshot,
)

__all__ = [
    "ATLAS_CAPABILITY",
    "BD_CAPABILITY",
    "BENCH_CAPABILITY",
    "GRID_CAPABILITY",
    "OBSERVATORY_CAPABILITY",
    "ClientState",
    "DataMode",
    "GridAdmissionResult",
    "VerificationResult",
    "adapt_atlas_manifest",
    "adapt_bd_workload_receipt",
    "adapt_bench_receipt",
    "adapt_fabric_receipt",
    "adapt_grid_policy",
    "adapt_multipath_receipt",
    "adapt_observatory_snapshot",
    "adapt_triad_receipt",
    "adapt_turing_receipt",
    "atlas_synthetic_fixture",
    "bd_synthetic_fixture",
    "bench_synthetic_fixture",
    "build_public_snapshot_v1",
    "grid_synthetic_fixtures",
    "observatory_synthetic_snapshot",
    "simulate_dry_run_admission",
    "validate_receipt_bundle",
    "verify_public_snapshot",
]
