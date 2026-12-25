"""Pure-stdlib ecosystem contracts for independent Boylenet Labs projects."""

from boylenet_ecosystem.contracts import (
    CAPABILITY_SCHEMA_VERSION,
    RECEIPT_SCHEMA_VERSION,
    SILICON_METER_SOURCES,
    WALL_METER_SOURCES,
    CapabilityManifest,
    ContractValidationError,
    NormalizedReceipt,
    PowerProvenance,
    SafetyViolationError,
    SideEffectFlags,
    build_power_provenance,
    classify_schema_version,
    validate_capability,
    validate_receipt,
)
from boylenet_ecosystem.discovery import (
    DEFAULT_ENTRY_POINT_GROUP,
    DEFAULT_EXPECTED_PEERS,
    DiscoveryRecord,
    PeerStatus,
    discover_capabilities,
    resolve_peer,
)
from boylenet_ecosystem.integration_contracts import (
    INTEGRATION_FAMILIES,
    LATEST_CONTRACT_VERSION,
    ContractRead,
    ForwardCompatibilityError,
    downgrade_document,
    read_contract,
    upgrade_document,
)
from boylenet_ecosystem.integration_fixtures import (
    DEFAULT_SEED,
    DeterministicStream,
    build_reference_documents,
)
from boylenet_ecosystem.integration_pipeline import (
    BENCH_MANIFEST_SCHEMA_VERSION,
    ManifestVerification,
    run_integration_pipeline,
    verify_bench_manifest,
)
from boylenet_ecosystem.opsec import OpsecViolationError, assert_opsec_clean
from boylenet_ecosystem.pipeline import run_demo_pipeline
from boylenet_ecosystem.schema_subset import SchemaSubsetError, schema_violations
from boylenet_ecosystem.schemas import (
    load_bench_manifest_schema,
    load_capability_schema,
    load_receipt_schema,
)
from boylenet_ecosystem.strict_json import (
    StrictJSONError,
    canonical_dumps,
    canonical_sha256,
    is_exact_int,
    is_finite_number,
    jcs_normalize,
    strict_dumps,
    strict_loads,
)

__version__ = "0.1.0"

__all__ = [
    "BENCH_MANIFEST_SCHEMA_VERSION",
    "CAPABILITY_SCHEMA_VERSION",
    "DEFAULT_ENTRY_POINT_GROUP",
    "DEFAULT_EXPECTED_PEERS",
    "DEFAULT_SEED",
    "INTEGRATION_FAMILIES",
    "LATEST_CONTRACT_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "SILICON_METER_SOURCES",
    "WALL_METER_SOURCES",
    "CapabilityManifest",
    "ContractRead",
    "ContractValidationError",
    "DeterministicStream",
    "DiscoveryRecord",
    "ForwardCompatibilityError",
    "ManifestVerification",
    "NormalizedReceipt",
    "OpsecViolationError",
    "PeerStatus",
    "PowerProvenance",
    "SafetyViolationError",
    "SchemaSubsetError",
    "SideEffectFlags",
    "StrictJSONError",
    "__version__",
    "assert_opsec_clean",
    "build_power_provenance",
    "build_reference_documents",
    "canonical_dumps",
    "canonical_sha256",
    "classify_schema_version",
    "discover_capabilities",
    "downgrade_document",
    "is_exact_int",
    "is_finite_number",
    "jcs_normalize",
    "load_bench_manifest_schema",
    "load_capability_schema",
    "load_receipt_schema",
    "read_contract",
    "resolve_peer",
    "run_demo_pipeline",
    "run_integration_pipeline",
    "schema_violations",
    "strict_dumps",
    "strict_loads",
    "upgrade_document",
    "validate_capability",
    "validate_receipt",
    "verify_bench_manifest",
]
