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
from boylenet_ecosystem.opsec import OpsecViolationError, assert_opsec_clean
from boylenet_ecosystem.pipeline import run_demo_pipeline
from boylenet_ecosystem.schemas import load_capability_schema, load_receipt_schema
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
    "CAPABILITY_SCHEMA_VERSION",
    "DEFAULT_ENTRY_POINT_GROUP",
    "DEFAULT_EXPECTED_PEERS",
    "RECEIPT_SCHEMA_VERSION",
    "SILICON_METER_SOURCES",
    "WALL_METER_SOURCES",
    "CapabilityManifest",
    "ContractValidationError",
    "DiscoveryRecord",
    "NormalizedReceipt",
    "OpsecViolationError",
    "PeerStatus",
    "PowerProvenance",
    "SafetyViolationError",
    "SideEffectFlags",
    "StrictJSONError",
    "__version__",
    "assert_opsec_clean",
    "build_power_provenance",
    "canonical_dumps",
    "canonical_sha256",
    "classify_schema_version",
    "discover_capabilities",
    "is_exact_int",
    "is_finite_number",
    "jcs_normalize",
    "load_capability_schema",
    "load_receipt_schema",
    "resolve_peer",
    "run_demo_pipeline",
    "strict_dumps",
    "strict_loads",
    "validate_capability",
    "validate_receipt",
]
