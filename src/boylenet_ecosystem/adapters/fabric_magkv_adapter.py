"""Optional adapter for Fabric ``MAGKV02\\0`` sub-3-bit wire-frame metadata.

Capability ID: ``boylenet.fabric.magkv02.v1``.

Pure Python standard library with zero sibling-repository imports. Consumes
Fabric ``MAGKV02\\0`` wire-frame metadata covering sub-3-bit encodings
``4=k3v2`` (``RotatedUnbiasedK3V2``), ``5=k2v3`` (``RotatedUnbiasedK2V3``), and
``6=k2v2`` (``RotatedUnbiasedK2V2``), optional wire FP16 per-head ``mu_k`` key
mean-centering metadata, and fail-closed Castagnoli CRC32C verification
receipts. Degrades cleanly to ``COULD_NOT_LOOK`` when ``fabric`` is absent.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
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
from boylenet_ecosystem.discovery import PeerStatus
from boylenet_ecosystem.opsec import OpsecViolationError, assert_opsec_clean
from boylenet_ecosystem.strict_json import StrictJSONError, is_exact_int, strict_loads

FABRIC_MAGKV_CAPABILITY_ID: Final[str] = "boylenet.fabric.magkv02.v1"

MAGKV02_MAGIC_ASCII: Final[str] = "MAGKV02\\0"
_ACCEPTED_MAGKV02_MAGICS: Final[frozenset[str]] = frozenset({"MAGKV02\\0", "MAGKV02\x00"})
MAGKV02_WIRE_VERSION: Final[int] = 2
MAGKV02_HEADER_BYTES: Final[int] = 192
MAGKV02_ALIGNMENT_BYTES: Final[int] = 64
MAGKV02_MAX_CHUNK_BYTES: Final[int] = 256 * 1024 * 1024

MAGKV02_SUB3BIT_ENCODINGS: Final[dict[int, str]] = {
    4: "k3v2",
    5: "k2v3",
    6: "k2v2",
}
MAGKV02_ENCODING_NAMES: Final[dict[int, str]] = {
    4: "RotatedUnbiasedK3V2",
    5: "RotatedUnbiasedK2V3",
    6: "RotatedUnbiasedK2V2",
}
MAGKV02_ENCODING_BITS: Final[dict[int, tuple[int, int]]] = {
    4: (3, 2),
    5: (2, 3),
    6: (2, 2),
}
MAGKV02_ENCODING_BYTES_PER_KV_D128: Final[dict[int, int]] = {
    4: 84,
    5: 84,
    6: 68,
}

# MAGKV02 flags layout (matching fabric/kv_codec.py):
#   bits 0..1   -> ChecksumMode (0=none [rejected], 1=crc32c, 2=crc32c+sha256, 3=crc32c+blake3)
#   bits 2..9   -> fp16_k_layers (0..255)
#   bits 10..31 -> reserved (must be 0)
MAGKV02_CHECKSUM_MASK: Final[int] = 0x3
MAGKV02_RESERVED_FLAG_MASK: Final[int] = (~0x3FF) & 0xFFFFFFFF

MAGKV02_CHECKSUM_MODES: Final[dict[int, str]] = {
    1: "crc32c",
    2: "crc32c_async_sha256",
    3: "crc32c_async_blake3",
}
_CHECKSUM_MODE_TO_BITS: Final[dict[str, int]] = {
    mode: bits for bits, mode in MAGKV02_CHECKSUM_MODES.items()
}
_CHECKSUM_ASYNC_ALGO: Final[dict[str, str | None]] = {
    "crc32c": None,
    "crc32c_async_sha256": "sha256",
    "crc32c_async_blake3": "blake3",
}

_CRC32C_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{8}$")
_DIGEST_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")

_ALLOWED_FRAME_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "schema",
        "workload_id",
        "magic",
        "wire_version",
        "encoding_id",
        "codec",
        "encoding_name",
        "header_bytes",
        "flags",
        "mu_k_wire_fp16",
        "mu_k_slab_bytes",
        "num_layers",
        "num_kv_heads",
        "head_dim",
        "seq_len",
        "bytes_per_kv_head",
        "frame_bytes",
        "chunk_count",
        "crc32c_receipt",
        "synthetic",
        "timestamp_utc",
        "notes",
    }
)
_ALLOWED_CRC_KEYS: Final[frozenset[str]] = frozenset(
    {
        "checksum_mode",
        "expected_crc32c",
        "computed_crc32c",
        "verified",
        "async_digest_algo",
        "async_digest_hex",
    }
)

FABRIC_MAGKV_CAPABILITY: Final[CapabilityManifest] = CapabilityManifest(
    project_id="fabric",
    version="2.6.0",
    role="adapter",
    execution_mode="offline_analysis",
    side_effects=SideEffectFlags(),
    consumes_schemas=(FABRIC_MAGKV_CAPABILITY_ID,),
    produces_schemas=(FABRIC_MAGKV_CAPABILITY_ID, "boylenet.ecosystem.receipt.v1"),
    power_meter_sources=(),
    legacy_adapted=False,
    source_schema=FABRIC_MAGKV_CAPABILITY_ID,
    notes=(
        "Optional Fabric MAGKV02 wire-frame adapter (encodings 4=k3v2, 5=k2v3, 6=k2v2, "
        "wire FP16 mu_k key mean-centering flags, and Castagnoli CRC32C receipts)."
    ),
)


def _build_crc32c_table() -> tuple[int, ...]:
    poly = 0x82F63B78  # Reflected Castagnoli polynomial (iSCSI / RFC 3720)
    table: list[int] = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ poly if (crc & 1) else (crc >> 1)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE: Final[tuple[int, ...]] = _build_crc32c_table()


def crc32c_u32(data: bytes) -> int:
    """Compute pure-stdlib Castagnoli CRC32C (RFC 3720 check value 0xE3069283)."""
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


def _align_up_64(size: int) -> int:
    return ((size + MAGKV02_ALIGNMENT_BYTES - 1) // MAGKV02_ALIGNMENT_BYTES) * (
        MAGKV02_ALIGNMENT_BYTES
    )


def expected_magkv02_bytes_per_kv_head(encoding_id: int, head_dim: int = 128) -> int:
    """Return exact byte footprint per KV head for MAGKV02 encoding IDs 4, 5, or 6."""
    if not is_exact_int(encoding_id) or encoding_id not in MAGKV02_ENCODING_BITS:
        raise ContractValidationError(
            f"unsupported MAGKV02 sub-3-bit encoding_id: {encoding_id!r} (expected 4, 5, or 6)"
        )
    if not is_exact_int(head_dim) or head_dim < 8 or head_dim % 8 != 0:
        raise ContractValidationError("head_dim must be a positive multiple of 8")
    k_bits, v_bits = MAGKV02_ENCODING_BITS[encoding_id]
    return (k_bits * head_dim) // 8 + (v_bits * head_dim) // 8 + 4


@dataclass(frozen=True, slots=True)
class Crc32cReceipt:
    """Fail-closed Castagnoli CRC32C verification receipt for a ``MAGKV02\\0`` frame."""

    checksum_mode: str
    expected_crc32c: str
    computed_crc32c: str
    verified: bool
    async_digest_algo: str | None = None
    async_digest_hex: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.checksum_mode, str)
            or self.checksum_mode not in _CHECKSUM_MODE_TO_BITS
        ):
            raise ContractValidationError(
                f"unsupported or disallowed MAGKV02 checksum_mode: {self.checksum_mode!r}"
            )
        if not isinstance(self.expected_crc32c, str) or not _CRC32C_HEX_RE.fullmatch(
            self.expected_crc32c
        ):
            raise ContractValidationError("expected_crc32c must be lowercase 8-char hex")
        if not isinstance(self.computed_crc32c, str) or not _CRC32C_HEX_RE.fullmatch(
            self.computed_crc32c
        ):
            raise ContractValidationError("computed_crc32c must be lowercase 8-char hex")
        if self.verified is not True:
            raise ContractValidationError("MAGKV02 CRC32C receipt must have verified=True")
        if self.expected_crc32c != self.computed_crc32c:
            raise ContractValidationError(
                f"MAGKV02 CRC32C mismatch: expected={self.expected_crc32c} "
                f"computed={self.computed_crc32c}"
            )
        req_algo = _CHECKSUM_ASYNC_ALGO[self.checksum_mode]
        if req_algo is None:
            if self.async_digest_algo is not None or self.async_digest_hex is not None:
                raise ContractValidationError(
                    "async_digest fields must be null when checksum_mode is 'crc32c'"
                )
        else:
            if self.async_digest_algo != req_algo:
                raise ContractValidationError(
                    f"checksum_mode={self.checksum_mode!r} requires async_digest_algo={req_algo!r}"
                )
            if not isinstance(self.async_digest_hex, str) or not _DIGEST_HEX_RE.fullmatch(
                self.async_digest_hex
            ):
                raise ContractValidationError(
                    f"checksum_mode={self.checksum_mode!r} requires 64-char lowercase hex "
                    "async_digest_hex"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "checksum_mode": self.checksum_mode,
            "expected_crc32c": self.expected_crc32c,
            "computed_crc32c": self.computed_crc32c,
            "verified": self.verified,
            "async_digest_algo": self.async_digest_algo,
            "async_digest_hex": self.async_digest_hex,
        }


@dataclass(frozen=True, slots=True)
class Magkv02FrameSummary:
    """Validated ``MAGKV02\\0`` wire-frame metadata summary."""

    schema_version: str
    workload_id: str
    magic: str
    wire_version: int
    encoding_id: int
    codec: str
    encoding_name: str
    header_bytes: int
    flags: int
    mu_k_wire_fp16: bool
    mu_k_slab_bytes: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    seq_len: int
    bytes_per_kv_head: int
    frame_bytes: int
    chunk_count: int
    crc32c_receipt: Crc32cReceipt
    synthetic: bool
    receipt: NormalizedReceipt

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workload_id": self.workload_id,
            "magic": self.magic,
            "wire_version": self.wire_version,
            "encoding_id": self.encoding_id,
            "codec": self.codec,
            "encoding_name": self.encoding_name,
            "header_bytes": self.header_bytes,
            "flags": self.flags,
            "mu_k_wire_fp16": self.mu_k_wire_fp16,
            "mu_k_slab_bytes": self.mu_k_slab_bytes,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "seq_len": self.seq_len,
            "bytes_per_kv_head": self.bytes_per_kv_head,
            "frame_bytes": self.frame_bytes,
            "chunk_count": self.chunk_count,
            "crc32c_receipt": self.crc32c_receipt.to_dict(),
            "synthetic": self.synthetic,
            "receipt": self.receipt.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class FabricMagkvAdapterOutcome:
    """Optional capability resolution result for ``boylenet.fabric.magkv02.v1``."""

    capability_id: str
    peer_status: PeerStatus
    available: bool
    summary: Magkv02FrameSummary | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "peer_status": str(self.peer_status),
            "available": self.available,
            "summary": None if self.summary is None else self.summary.to_dict(),
            "reason": self.reason,
        }


def _decode(raw: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        try:
            parsed = strict_loads(raw)
        except StrictJSONError as exc:
            raise ContractValidationError(str(exc)) from exc
        if not isinstance(parsed, Mapping):
            raise ContractValidationError("fabric magkv02 summary root must be a JSON object")
        return parsed
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError("fabric magkv02 summary must be a mapping or strict JSON")


def _require_int_range(value: Any, field: str, lo: int, hi: int) -> int:
    if not is_exact_int(value) or value < lo or value > hi:
        raise ContractValidationError(f"{field} must be an integer in [{lo}, {hi}]")
    return int(value)


def _parse_crc32c_receipt(raw_crc: Any) -> Crc32cReceipt:
    if not isinstance(raw_crc, Mapping):
        raise ContractValidationError("crc32c_receipt must be a JSON object")
    unknown = set(raw_crc.keys()) - _ALLOWED_CRC_KEYS
    if unknown:
        raise ContractValidationError(f"unexpected crc32c_receipt keys: {sorted(unknown)}")
    mode = raw_crc.get("checksum_mode")
    expected_hex = raw_crc.get("expected_crc32c")
    computed_hex = raw_crc.get("computed_crc32c")
    verified = raw_crc.get("verified")
    if not isinstance(verified, bool):
        raise ContractValidationError("crc32c_receipt.verified must be a boolean")
    algo = raw_crc.get("async_digest_algo")
    if algo is not None and not isinstance(algo, str):
        raise ContractValidationError("crc32c_receipt.async_digest_algo must be a string or null")
    digest_hex = raw_crc.get("async_digest_hex")
    if digest_hex is not None and not isinstance(digest_hex, str):
        raise ContractValidationError("crc32c_receipt.async_digest_hex must be a string or null")
    if not isinstance(mode, str):
        raise ContractValidationError("crc32c_receipt.checksum_mode must be a string")
    if not isinstance(expected_hex, str) or not isinstance(computed_hex, str):
        raise ContractValidationError("crc32c_receipt hex fields must be strings")
    return Crc32cReceipt(
        checksum_mode=mode,
        expected_crc32c=expected_hex,
        computed_crc32c=computed_hex,
        verified=verified,
        async_digest_algo=algo,
        async_digest_hex=digest_hex,
    )


def adapt_fabric_magkv02_frame(raw: Mapping[str, Any] | str | bytes) -> Magkv02FrameSummary:
    """Validate ``boylenet.fabric.magkv02.v1`` wire-frame metadata and emit a receipt."""
    data = _decode(raw)
    assert_opsec_clean(data, label="fabric_magkv02_frame")
    unknown = set(data.keys()) - _ALLOWED_FRAME_KEYS
    if unknown:
        raise ContractValidationError(f"unexpected fabric magkv02 frame keys: {sorted(unknown)}")

    cls = classify_schema_version(data, family_hint="fabric.magkv02")

    workload_id = data.get("workload_id")
    if not isinstance(workload_id, str) or not workload_id.strip():
        raise ContractValidationError("fabric magkv02 frame requires non-empty workload_id")

    raw_magic = data.get("magic")
    if not isinstance(raw_magic, str) or raw_magic not in _ACCEPTED_MAGKV02_MAGICS:
        raise ContractValidationError(
            f"MAGKV02 sub-3-bit framing requires magic {MAGKV02_MAGIC_ASCII!r}, got {raw_magic!r}"
        )

    wire_version = _require_int_range(data.get("wire_version", 2), "wire_version", 1, 16)
    if wire_version != MAGKV02_WIRE_VERSION:
        raise ContractValidationError(
            f"MAGKV02 sub-3-bit framing requires wire_version == {MAGKV02_WIRE_VERSION}, "
            f"got {wire_version}"
        )

    raw_enc_id = data.get("encoding_id")
    if not is_exact_int(raw_enc_id) or raw_enc_id not in MAGKV02_SUB3BIT_ENCODINGS:
        raise ContractValidationError(
            f"MAGKV02 encoding_id must be one of 4 (k3v2), 5 (k2v3), 6 (k2v2); got {raw_enc_id!r}"
        )
    encoding_id = int(raw_enc_id)
    codec = MAGKV02_SUB3BIT_ENCODINGS[encoding_id]
    encoding_name = MAGKV02_ENCODING_NAMES[encoding_id]

    if "codec" in data and data["codec"] != codec:
        raise ContractValidationError(
            f"codec ({data['codec']!r}) disagrees with encoding_id={encoding_id} ({codec!r})"
        )
    if "encoding_name" in data and data["encoding_name"] != encoding_name:
        raise ContractValidationError(
            f"encoding_name ({data['encoding_name']!r}) disagrees with "
            f"encoding_id={encoding_id} ({encoding_name!r})"
        )

    header_bytes = _require_int_range(
        data.get("header_bytes", MAGKV02_HEADER_BYTES), "header_bytes", 1, 4096
    )
    if header_bytes != MAGKV02_HEADER_BYTES:
        raise ContractValidationError(
            f"MAGKV02 header_bytes must be exactly {MAGKV02_HEADER_BYTES}"
        )

    flags = _require_int_range(data.get("flags", 1), "flags", 0, 0xFFFFFFFF)
    if flags & MAGKV02_RESERVED_FLAG_MASK:
        raise ContractValidationError(
            f"MAGKV02 reserved flag bits [10..31] must be zero: 0x{flags:08x}"
        )
    if (flags >> 2) & 0xFF:
        raise ContractValidationError(
            "MAGKV02 fp16_k_layers flag bits [2..9] must be zero for sub-3-bit encodings 4/5/6"
        )
    checksum_bits = flags & MAGKV02_CHECKSUM_MASK
    if checksum_bits not in MAGKV02_CHECKSUM_MODES:
        raise ContractValidationError(
            "MAGKV02 ChecksumMode.NONE (flags bits 0..1 == 0) is disallowed fail-closed"
        )

    crc32c_receipt = _parse_crc32c_receipt(data.get("crc32c_receipt"))
    if _CHECKSUM_MODE_TO_BITS[crc32c_receipt.checksum_mode] != checksum_bits:
        raise ContractValidationError(
            f"MAGKV02 flags checksum bits ({checksum_bits}) disagree with "
            f"crc32c_receipt.checksum_mode ({crc32c_receipt.checksum_mode!r})"
        )

    num_layers = _require_int_range(data.get("num_layers"), "num_layers", 1, 1024)
    num_kv_heads = _require_int_range(data.get("num_kv_heads"), "num_kv_heads", 1, 1024)
    head_dim = _require_int_range(data.get("head_dim", 128), "head_dim", 8, 4096)
    seq_len = _require_int_range(data.get("seq_len"), "seq_len", 1, 2_097_152)

    expected_bpkv = expected_magkv02_bytes_per_kv_head(encoding_id, head_dim)
    bytes_per_kv_head = _require_int_range(
        data.get("bytes_per_kv_head", expected_bpkv), "bytes_per_kv_head", 1, 65536
    )
    if bytes_per_kv_head != expected_bpkv:
        raise ContractValidationError(
            f"bytes_per_kv_head ({bytes_per_kv_head}) disagrees with {codec} at D={head_dim} "
            f"(expected {expected_bpkv})"
        )

    mu_k_wire_fp16 = require_bool_field(
        data, "mu_k_wire_fp16", default=False, field="mu_k_wire_fp16"
    )
    raw_mu_k_bytes = num_layers * num_kv_heads * head_dim * 2
    padded_mu_k_bytes = _align_up_64(raw_mu_k_bytes)
    default_mu_k_bytes = padded_mu_k_bytes if mu_k_wire_fp16 else 0
    mu_k_slab_bytes = _require_int_range(
        data.get("mu_k_slab_bytes", default_mu_k_bytes),
        "mu_k_slab_bytes",
        0,
        MAGKV02_MAX_CHUNK_BYTES,
    )
    if mu_k_wire_fp16:
        if not (raw_mu_k_bytes <= mu_k_slab_bytes <= padded_mu_k_bytes):
            raise ContractValidationError(
                f"mu_k_slab_bytes ({mu_k_slab_bytes}) inconsistent with wire FP16 per-head "
                f"mu_k geometry ({raw_mu_k_bytes}..{padded_mu_k_bytes} bytes)"
            )
    elif mu_k_slab_bytes != 0:
        raise ContractValidationError("mu_k_slab_bytes must be 0 when mu_k_wire_fp16 is False")

    payload_kv_bytes = seq_len * num_layers * num_kv_heads * bytes_per_kv_head
    min_frame_bytes = _align_up_64(header_bytes + mu_k_slab_bytes + payload_kv_bytes)
    chunk_count = _require_int_range(data.get("chunk_count", 1), "chunk_count", 1, 4096)
    frame_bytes = _require_int_range(
        data.get("frame_bytes", min_frame_bytes),
        "frame_bytes",
        MAGKV02_HEADER_BYTES + 1,
        chunk_count * MAGKV02_MAX_CHUNK_BYTES,
    )
    if frame_bytes % MAGKV02_ALIGNMENT_BYTES != 0:
        raise ContractValidationError(
            f"MAGKV02 frame_bytes ({frame_bytes}) must be {MAGKV02_ALIGNMENT_BYTES}-byte aligned"
        )
    if frame_bytes < min_frame_bytes:
        raise ContractValidationError(
            f"MAGKV02 frame_bytes ({frame_bytes}) smaller than minimum header+mu_k+KV payload "
            f"({min_frame_bytes})"
        )

    synthetic = require_bool_field(data, "synthetic", default=True, field="synthetic")
    raw_ts = data.get("timestamp_utc")
    if raw_ts is not None and not isinstance(raw_ts, str):
        raise ContractValidationError("timestamp_utc must be a string or null")
    if "notes" in data and (not isinstance(data["notes"], str) or len(data["notes"]) > 512):
        raise ContractValidationError("notes must be a string <= 512 chars")

    receipt = make_receipt(
        receipt_id=f"fabric-magkv02:{workload_id}",
        producer="fabric",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="simulated" if synthetic else "ok",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=raw_ts,
        metrics={
            "encoding_id": encoding_id,
            "codec": codec,
            "encoding_name": encoding_name,
            "wire_version": wire_version,
            "flags": flags,
            "mu_k_wire_fp16": mu_k_wire_fp16,
            "mu_k_slab_bytes": mu_k_slab_bytes,
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "seq_len": seq_len,
            "bytes_per_kv_head": bytes_per_kv_head,
            "frame_bytes": frame_bytes,
            "chunk_count": chunk_count,
            "checksum_mode": crc32c_receipt.checksum_mode,
            "crc32c_verified": crc32c_receipt.verified,
        },
        notes="Normalized Fabric MAGKV02 wire-frame receipt (CRC32C verified).",
    )
    return Magkv02FrameSummary(
        schema_version=cls.source_schema,
        workload_id=workload_id,
        magic=MAGKV02_MAGIC_ASCII,
        wire_version=wire_version,
        encoding_id=encoding_id,
        codec=codec,
        encoding_name=encoding_name,
        header_bytes=header_bytes,
        flags=flags,
        mu_k_wire_fp16=mu_k_wire_fp16,
        mu_k_slab_bytes=mu_k_slab_bytes,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        bytes_per_kv_head=bytes_per_kv_head,
        frame_bytes=frame_bytes,
        chunk_count=chunk_count,
        crc32c_receipt=crc32c_receipt,
        synthetic=synthetic,
        receipt=receipt,
    )


def consume_optional_fabric_magkv02(
    raw: Mapping[str, Any] | str | bytes | None,
) -> FabricMagkvAdapterOutcome:
    """Optionally consume Fabric ``MAGKV02\\0`` metadata, degrading cleanly when absent."""
    if raw is None:
        return FabricMagkvAdapterOutcome(
            capability_id=FABRIC_MAGKV_CAPABILITY_ID,
            peer_status=PeerStatus.COULD_NOT_LOOK,
            available=False,
            summary=None,
            reason="fabric_peer_absent",
        )
    try:
        summary = adapt_fabric_magkv02_frame(raw)
    except OpsecViolationError:
        return FabricMagkvAdapterOutcome(
            capability_id=FABRIC_MAGKV_CAPABILITY_ID,
            peer_status=PeerStatus.REJECTED,
            available=False,
            summary=None,
            reason="opsec_gate_rejected",
        )
    except (ContractValidationError, StrictJSONError) as exc:
        return FabricMagkvAdapterOutcome(
            capability_id=FABRIC_MAGKV_CAPABILITY_ID,
            peer_status=PeerStatus.REJECTED,
            available=False,
            summary=None,
            reason=f"fabric_magkv02_validation_failed:{type(exc).__name__}",
        )
    return FabricMagkvAdapterOutcome(
        capability_id=FABRIC_MAGKV_CAPABILITY_ID,
        peer_status=PeerStatus.DISCOVERED,
        available=True,
        summary=summary,
        reason="ok",
    )


def fabric_magkv02_synthetic_fixture(
    *,
    encoding_id: int = 4,
    mu_k_wire_fp16: bool = True,
    seq_len: int = 32_768,
    num_layers: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
) -> dict[str, Any]:
    """Return an OPSEC-clean synthetic ``boylenet.fabric.magkv02.v1`` wire-frame summary."""
    bpkv = expected_magkv02_bytes_per_kv_head(encoding_id, head_dim)
    codec = MAGKV02_SUB3BIT_ENCODINGS[encoding_id]
    mu_k_bytes = _align_up_64(num_layers * num_kv_heads * head_dim * 2) if mu_k_wire_fp16 else 0
    payload_bytes = seq_len * num_layers * num_kv_heads * bpkv
    frame_bytes = _align_up_64(MAGKV02_HEADER_BYTES + mu_k_bytes + payload_bytes)
    chunk_count = max(1, (frame_bytes + MAGKV02_MAX_CHUNK_BYTES - 1) // MAGKV02_MAX_CHUNK_BYTES)
    seed_bytes = (
        f"MAGKV02:{encoding_id}:{num_layers}:{num_kv_heads}:{head_dim}:{seq_len}:"
        f"{int(mu_k_wire_fp16)}:{frame_bytes}"
    ).encode("ascii")
    crc_hex = f"{crc32c_u32(seed_bytes):08x}"
    return {
        "schema_version": FABRIC_MAGKV_CAPABILITY_ID,
        "workload_id": f"fabric-magkv02-{codec}-{seq_len}",
        "magic": MAGKV02_MAGIC_ASCII,
        "wire_version": MAGKV02_WIRE_VERSION,
        "encoding_id": encoding_id,
        "codec": codec,
        "encoding_name": MAGKV02_ENCODING_NAMES[encoding_id],
        "header_bytes": MAGKV02_HEADER_BYTES,
        "flags": 1,  # ChecksumMode.CRC32C
        "mu_k_wire_fp16": mu_k_wire_fp16,
        "mu_k_slab_bytes": mu_k_bytes,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "seq_len": seq_len,
        "bytes_per_kv_head": bpkv,
        "frame_bytes": frame_bytes,
        "chunk_count": chunk_count,
        "crc32c_receipt": {
            "checksum_mode": "crc32c",
            "expected_crc32c": crc_hex,
            "computed_crc32c": crc_hex,
            "verified": True,
            "async_digest_algo": None,
            "async_digest_hex": None,
        },
        "synthetic": True,
        "timestamp_utc": "2026-12-25T05:00:00Z",
    }


__all__ = [
    "FABRIC_MAGKV_CAPABILITY",
    "FABRIC_MAGKV_CAPABILITY_ID",
    "MAGKV02_ALIGNMENT_BYTES",
    "MAGKV02_CHECKSUM_MASK",
    "MAGKV02_CHECKSUM_MODES",
    "MAGKV02_ENCODING_BITS",
    "MAGKV02_ENCODING_BYTES_PER_KV_D128",
    "MAGKV02_ENCODING_NAMES",
    "MAGKV02_HEADER_BYTES",
    "MAGKV02_MAGIC_ASCII",
    "MAGKV02_MAX_CHUNK_BYTES",
    "MAGKV02_RESERVED_FLAG_MASK",
    "MAGKV02_SUB3BIT_ENCODINGS",
    "MAGKV02_WIRE_VERSION",
    "Crc32cReceipt",
    "FabricMagkvAdapterOutcome",
    "Magkv02FrameSummary",
    "adapt_fabric_magkv02_frame",
    "consume_optional_fabric_magkv02",
    "crc32c_u32",
    "expected_magkv02_bytes_per_kv_head",
    "fabric_magkv02_synthetic_fixture",
]
