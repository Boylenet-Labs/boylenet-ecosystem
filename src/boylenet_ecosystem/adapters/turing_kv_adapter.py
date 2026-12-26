"""Optional adapter for Turing SM75 sub-3-bit KV codec and residency summaries.

Capability ID: ``boylenet.turing.kv_codec.v1``.

Pure Python standard library with zero sibling-repository imports. Consumes
Turing SM75 sub-3-bit codec and 32K-1M residency summaries (``k3v2``, ``k2v3``,
``k2v2``), enforcing explicit ``15,095.1 MiB`` usable vs ``15,360.0 MiB`` NVML
total VRAM accounting, explicit ``2,004.0 MiB`` untied FP16 embedding accounting,
and bounded 1-bit scale estimator metadata (``uip_eb50``, ``uip_cn``) under the
AM-GM ``sqrt(pi / 2)`` bound. Degrades cleanly to ``COULD_NOT_LOOK`` when
``turing`` is absent.
"""

from __future__ import annotations

import math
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
from boylenet_ecosystem.strict_json import (
    StrictJSONError,
    is_exact_int,
    is_finite_number,
    strict_loads,
)

TURING_KV_CAPABILITY_ID: Final[str] = "boylenet.turing.kv_codec.v1"

TESLA_T4_USABLE_VRAM_MIB: Final[float] = 15_095.1
TESLA_T4_NVML_TOTAL_VRAM_MIB: Final[float] = 15_360.0
UNTIED_FP16_EMBEDDINGS_MIB: Final[float] = 2_004.0
LLAMA3_8B_VOCAB_SIZE: Final[int] = 128_256
LLAMA3_8B_HIDDEN_SIZE: Final[int] = 4_096
BYTES_PER_MIB: Final[int] = 1024 * 1024

MIN_CONTEXT_TOKENS: Final[int] = 32_768
MAX_CONTEXT_TOKENS: Final[int] = 1_048_576
SUPPORTED_CONTEXT_TIERS: Final[tuple[int, ...]] = (
    32_768,
    65_536,
    131_072,
    262_144,
    524_288,
    1_048_576,
)

ALLOWED_SUB3BIT_CODECS: Final[frozenset[str]] = frozenset({"k3v2", "k2v3", "k2v2"})
SUB3BIT_CODEC_BITS: Final[dict[str, tuple[int, int]]] = {
    "k3v2": (3, 2),
    "k2v3": (2, 3),
    "k2v2": (2, 2),
}
SUB3BIT_CODEC_BYTES_PER_KV_D128: Final[dict[str, int]] = {
    "k3v2": 84,
    "k2v3": 84,
    "k2v2": 68,
}

ALLOWED_ONE_BIT_SCALE_MODES: Final[frozenset[str]] = frozenset({"uip_eb50", "uip_cn"})
AMGM_NORM_RATIO_BOUND: Final[float] = math.sqrt(math.pi / 2.0)

_MIB_TOLERANCE: Final[float] = 0.05
_ALLOWED_SUMMARY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "schema",
        "workload_id",
        "model_id",
        "codec",
        "head_dim",
        "num_layers",
        "num_kv_heads",
        "vocab_size",
        "hidden_size",
        "bytes_per_kv_head",
        "bytes_per_token",
        "context_tokens",
        "usable_vram_mib",
        "nvml_total_vram_mib",
        "weights_non_embed_mib",
        "embeddings_untied_fp16",
        "untied_fp16_embeddings_mib",
        "runtime_overhead_mib",
        "kv_cache_mib",
        "total_resident_mib",
        "fits_usable_vram",
        "one_bit_scale",
        "synthetic",
        "timestamp_utc",
        "notes",
    }
)
_ALLOWED_ONE_BIT_KEYS: Final[frozenset[str]] = frozenset(
    {"mode", "norm_ratio", "amgm_bound", "bounded_amgm_verified", "damping_alpha"}
)

TURING_KV_CAPABILITY: Final[CapabilityManifest] = CapabilityManifest(
    project_id="boylenet-turing",
    version="2.6.0",
    role="workload_runtime",
    execution_mode="offline_analysis",
    side_effects=SideEffectFlags(),
    consumes_schemas=(TURING_KV_CAPABILITY_ID,),
    produces_schemas=(TURING_KV_CAPABILITY_ID, "boylenet.ecosystem.receipt.v1"),
    power_meter_sources=("nvml_board",),
    legacy_adapted=False,
    source_schema=TURING_KV_CAPABILITY_ID,
    notes=(
        "Optional SM75 sub-3-bit KV codec (k3v2/k2v3/k2v2), 32K-1M usable VRAM "
        "residency accounting, and bounded 1-bit scale estimator adapter."
    ),
)


def expected_sub3bit_bytes_per_kv_head(codec: str, head_dim: int = 128) -> int:
    """Return exact byte footprint per KV head vector for ``k3v2``/``k2v3``/``k2v2``."""
    if codec not in SUB3BIT_CODEC_BITS:
        raise ContractValidationError(f"unsupported sub-3-bit codec: {codec!r}")
    if not is_exact_int(head_dim) or head_dim < 8 or head_dim % 8 != 0:
        raise ContractValidationError("head_dim must be a positive multiple of 8")
    k_bits, v_bits = SUB3BIT_CODEC_BITS[codec]
    # Packed bitplanes + 4-byte half2 (FP16 K scale + FP16 V scale).
    return (k_bits * head_dim) // 8 + (v_bits * head_dim) // 8 + 4


def expected_untied_fp16_embeddings_mib(vocab_size: int, hidden_size: int) -> float:
    """Return exact MiB footprint for untied FP16 input+output embeddings (2*V*H*2 / 2**20)."""
    if not is_exact_int(vocab_size) or vocab_size < 1_024 or vocab_size > 1_000_000:
        raise ContractValidationError("vocab_size must be an integer in [1024, 1000000]")
    if (
        not is_exact_int(hidden_size)
        or hidden_size < 256
        or hidden_size > 65_536
        or hidden_size % 8 != 0
    ):
        raise ContractValidationError(
            "hidden_size must be an integer multiple of 8 in [256, 65536]"
        )
    return (2 * vocab_size * hidden_size * 2) / float(BYTES_PER_MIB)


def _is_llama3_8b_model_id(model_id: str) -> bool:
    normalized = "".join(ch for ch in model_id.lower() if ch.isalnum())
    return any(
        marker in normalized
        for marker in ("llama38b", "llama308b", "llama318b", "llama328b", "llama338b")
    )


@dataclass(frozen=True, slots=True)
class OneBitScaleMetadata:
    """Validated metadata for bounded 1-bit key scale estimators (``uip_eb50`` / ``uip_cn``)."""

    mode: str
    norm_ratio: float
    amgm_bound: float
    bounded_amgm_verified: bool
    damping_alpha: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in ALLOWED_ONE_BIT_SCALE_MODES:
            raise ContractValidationError(f"unsupported one_bit_scale.mode: {self.mode!r}")
        if not is_finite_number(self.norm_ratio) or float(self.norm_ratio) <= 0.0:
            raise ContractValidationError("one_bit_scale.norm_ratio must be positive finite")
        if not is_finite_number(self.amgm_bound) or float(self.amgm_bound) <= 0.0:
            raise ContractValidationError("one_bit_scale.amgm_bound must be positive finite")
        if abs(float(self.amgm_bound) - AMGM_NORM_RATIO_BOUND) > 1e-6:
            raise ContractValidationError(
                "one_bit_scale.amgm_bound must equal sqrt(pi / 2)"
            )
        if self.bounded_amgm_verified is not True:
            raise ContractValidationError("one_bit_scale.bounded_amgm_verified must be True")
        if float(self.norm_ratio) > AMGM_NORM_RATIO_BOUND:
            raise ContractValidationError(
                f"one_bit_scale.norm_ratio ({self.norm_ratio}) exceeds AM-GM bound "
                f"({AMGM_NORM_RATIO_BOUND})"
            )
        if self.mode == "uip_cn" and float(self.norm_ratio) > 1.0 + 1e-9:
            raise ContractValidationError(
                f"uip_cn norm_ratio ({self.norm_ratio}) must be <= 1.0"
            )
        if self.damping_alpha is not None and (
            not is_finite_number(self.damping_alpha)
            or float(self.damping_alpha) <= 0.0
            or float(self.damping_alpha) > 1.0
        ):
            raise ContractValidationError("one_bit_scale.damping_alpha must be finite in (0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "norm_ratio": round(self.norm_ratio, 9),
            "amgm_bound": round(self.amgm_bound, 9),
            "bounded_amgm_verified": self.bounded_amgm_verified,
            "damping_alpha": None if self.damping_alpha is None else round(self.damping_alpha, 6),
        }


@dataclass(frozen=True, slots=True)
class TuringKvResidencySummary:
    """Validated Turing SM75 sub-3-bit codec and usable-VRAM residency summary."""

    schema_version: str
    workload_id: str
    model_id: str
    codec: str
    head_dim: int
    num_layers: int
    num_kv_heads: int
    bytes_per_kv_head: int
    bytes_per_token: int
    context_tokens: int
    usable_vram_mib: float
    nvml_total_vram_mib: float
    weights_non_embed_mib: float
    embeddings_untied_fp16: bool
    untied_fp16_embeddings_mib: float
    runtime_overhead_mib: float
    kv_cache_mib: float
    total_resident_mib: float
    headroom_usable_mib: float
    fits_usable_vram: bool
    max_context_tokens_usable: int
    one_bit_scale: OneBitScaleMetadata | None
    synthetic: bool
    receipt: NormalizedReceipt

    def __post_init__(self) -> None:
        if (
            not is_finite_number(self.nvml_total_vram_mib)
            or float(self.nvml_total_vram_mib) != TESLA_T4_NVML_TOTAL_VRAM_MIB
        ):
            raise ContractValidationError(
                f"nvml_total_vram_mib ({self.nvml_total_vram_mib}) must equal pinned SM75 "
                f"Tesla T4 NVML total ({TESLA_T4_NVML_TOTAL_VRAM_MIB} MiB)"
            )
        if (
            not is_finite_number(self.usable_vram_mib)
            or float(self.usable_vram_mib) <= 0.0
            or float(self.usable_vram_mib) > TESLA_T4_USABLE_VRAM_MIB
        ):
            raise ContractValidationError(
                f"usable_vram_mib ({self.usable_vram_mib}) must be in "
                f"(0.0, {TESLA_T4_USABLE_VRAM_MIB}] MiB for SM75 Tesla T4"
            )
        if not isinstance(self.embeddings_untied_fp16, bool):
            raise ContractValidationError("embeddings_untied_fp16 must be a boolean")
        if not is_finite_number(self.untied_fp16_embeddings_mib) or (
            float(self.untied_fp16_embeddings_mib) < 0.0
        ):
            raise ContractValidationError("untied_fp16_embeddings_mib must be non-negative finite")
        if self.embeddings_untied_fp16:
            if float(self.untied_fp16_embeddings_mib) <= 0.0:
                raise ContractValidationError(
                    "embeddings_untied_fp16=True requires untied_fp16_embeddings_mib > 0"
                )
            if _is_llama3_8b_model_id(self.model_id) and (
                float(self.untied_fp16_embeddings_mib) < UNTIED_FP16_EMBEDDINGS_MIB
            ):
                raise ContractValidationError(
                    f"untied_fp16_embeddings_mib ({self.untied_fp16_embeddings_mib}) below "
                    f"pinned Llama-3-8B floor ({UNTIED_FP16_EMBEDDINGS_MIB} MiB)"
                )
        elif float(self.untied_fp16_embeddings_mib) != 0.0:
            raise ContractValidationError(
                "embeddings_untied_fp16=False requires untied_fp16_embeddings_mib == 0"
            )
        for comp_name, comp_val in (
            ("weights_non_embed_mib", self.weights_non_embed_mib),
            ("runtime_overhead_mib", self.runtime_overhead_mib),
            ("kv_cache_mib", self.kv_cache_mib),
            ("total_resident_mib", self.total_resident_mib),
        ):
            if not is_finite_number(comp_val) or float(comp_val) < 0.0:
                raise ContractValidationError(f"{comp_name} must be non-negative finite")
        if not is_finite_number(self.headroom_usable_mib):
            raise ContractValidationError("headroom_usable_mib must be finite")
        if (
            not is_exact_int(self.context_tokens)
            or self.context_tokens < MIN_CONTEXT_TOKENS
            or self.context_tokens > MAX_CONTEXT_TOKENS
        ):
            raise ContractValidationError(
                f"context_tokens ({self.context_tokens}) must be in "
                f"[{MIN_CONTEXT_TOKENS}, {MAX_CONTEXT_TOKENS}]"
            )
        if not is_exact_int(self.bytes_per_token) or self.bytes_per_token <= 0:
            raise ContractValidationError("bytes_per_token must be a positive integer")
        expected_kv_mib = (self.context_tokens * self.bytes_per_token) / float(BYTES_PER_MIB)
        if abs(float(self.kv_cache_mib) - expected_kv_mib) > _MIB_TOLERANCE:
            raise ContractValidationError(
                f"kv_cache_mib ({self.kv_cache_mib}) disagrees with "
                f"context_tokens*bytes_per_token ({expected_kv_mib:.3f} MiB)"
            )
        expected_total_mib = (
            float(self.weights_non_embed_mib)
            + float(self.untied_fp16_embeddings_mib)
            + float(self.runtime_overhead_mib)
            + float(self.kv_cache_mib)
        )
        if not math.isfinite(expected_total_mib) or (
            abs(expected_total_mib - float(self.total_resident_mib)) > _MIB_TOLERANCE
        ):
            raise ContractValidationError(
                f"total_resident_mib ({self.total_resident_mib}) disagrees with component sum "
                f"({expected_total_mib:.3f} MiB)"
            )
        expected_headroom_mib = float(self.usable_vram_mib) - float(self.total_resident_mib)
        if abs(expected_headroom_mib - float(self.headroom_usable_mib)) > _MIB_TOLERANCE:
            raise ContractValidationError(
                f"headroom_usable_mib ({self.headroom_usable_mib}) disagrees with "
                f"usable_vram_mib - total_resident_mib ({expected_headroom_mib:.3f} MiB)"
            )
        expected_fits = float(self.total_resident_mib) <= float(self.usable_vram_mib)
        if not isinstance(self.fits_usable_vram, bool) or self.fits_usable_vram != expected_fits:
            raise ContractValidationError(
                f"fits_usable_vram ({self.fits_usable_vram}) contradicts residency ceiling "
                f"({self.total_resident_mib:.3f} MiB vs {self.usable_vram_mib:.3f} MiB usable)"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workload_id": self.workload_id,
            "model_id": self.model_id,
            "codec": self.codec,
            "head_dim": self.head_dim,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "bytes_per_kv_head": self.bytes_per_kv_head,
            "bytes_per_token": self.bytes_per_token,
            "context_tokens": self.context_tokens,
            "usable_vram_mib": round(self.usable_vram_mib, 3),
            "nvml_total_vram_mib": round(self.nvml_total_vram_mib, 3),
            "weights_non_embed_mib": round(self.weights_non_embed_mib, 3),
            "embeddings_untied_fp16": self.embeddings_untied_fp16,
            "untied_fp16_embeddings_mib": round(self.untied_fp16_embeddings_mib, 3),
            "runtime_overhead_mib": round(self.runtime_overhead_mib, 3),
            "kv_cache_mib": round(self.kv_cache_mib, 3),
            "total_resident_mib": round(self.total_resident_mib, 3),
            "headroom_usable_mib": round(self.headroom_usable_mib, 3),
            "fits_usable_vram": self.fits_usable_vram,
            "max_context_tokens_usable": self.max_context_tokens_usable,
            "one_bit_scale": None if self.one_bit_scale is None else self.one_bit_scale.to_dict(),
            "synthetic": self.synthetic,
            "receipt": self.receipt.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class TuringKvAdapterOutcome:
    """Optional capability resolution result for ``boylenet.turing.kv_codec.v1``."""

    capability_id: str
    peer_status: PeerStatus
    available: bool
    summary: TuringKvResidencySummary | None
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
            raise ContractValidationError("turing kv summary root must be a JSON object")
        return parsed
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError("turing kv summary must be a mapping or strict JSON")


def _require_pos_int(value: Any, field: str, *, maximum: int = 10_000_000) -> int:
    if not is_exact_int(value) or value <= 0 or value > maximum:
        raise ContractValidationError(f"{field} must be an integer in [1, {maximum}]")
    return int(value)


def _require_non_neg_float(value: Any, field: str) -> float:
    if not is_finite_number(value) or float(value) < 0.0:
        raise ContractValidationError(f"{field} must be a non-negative finite number")
    return float(value)


def _require_pos_float(value: Any, field: str) -> float:
    if not is_finite_number(value) or float(value) <= 0.0:
        raise ContractValidationError(f"{field} must be a positive finite number")
    return float(value)


def _parse_one_bit_scale(raw_scale: Any) -> OneBitScaleMetadata | None:
    if raw_scale is None:
        return None
    if not isinstance(raw_scale, Mapping):
        raise ContractValidationError("one_bit_scale must be an object or null")
    unknown = set(raw_scale.keys()) - _ALLOWED_ONE_BIT_KEYS
    if unknown:
        raise ContractValidationError(f"unexpected one_bit_scale fields: {sorted(unknown)}")
    mode = raw_scale.get("mode")
    if not isinstance(mode, str):
        raise ContractValidationError("one_bit_scale.mode must be a string")
    norm_ratio = _require_pos_float(raw_scale.get("norm_ratio"), "one_bit_scale.norm_ratio")
    amgm_bound = _require_pos_float(
        raw_scale.get("amgm_bound", AMGM_NORM_RATIO_BOUND),
        "one_bit_scale.amgm_bound",
    )
    verified = raw_scale.get("bounded_amgm_verified")
    if not isinstance(verified, bool):
        raise ContractValidationError("one_bit_scale.bounded_amgm_verified must be a boolean")
    raw_alpha = raw_scale.get("damping_alpha")
    damping_alpha: float | None
    if raw_alpha is None:
        damping_alpha = None
    else:
        damping_alpha = _require_pos_float(raw_alpha, "one_bit_scale.damping_alpha")
    return OneBitScaleMetadata(
        mode=mode,
        norm_ratio=norm_ratio,
        amgm_bound=amgm_bound,
        bounded_amgm_verified=verified,
        damping_alpha=damping_alpha,
    )


def adapt_turing_kv_summary(raw: Mapping[str, Any] | str | bytes) -> TuringKvResidencySummary:
    """Validate a ``boylenet.turing.kv_codec.v1`` summary and emit a verified receipt."""
    data = _decode(raw)
    assert_opsec_clean(data, label="turing_kv_summary")
    unknown = set(data.keys()) - _ALLOWED_SUMMARY_KEYS
    if unknown:
        raise ContractValidationError(f"unexpected turing kv summary keys: {sorted(unknown)}")

    cls = classify_schema_version(data, family_hint="turing.kv_codec")

    workload_id = data.get("workload_id")
    if not isinstance(workload_id, str) or not workload_id.strip():
        raise ContractValidationError("turing kv summary requires non-empty workload_id")
    model_id = data.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ContractValidationError("turing kv summary requires non-empty model_id")

    codec = data.get("codec")
    if not isinstance(codec, str) or codec not in ALLOWED_SUB3BIT_CODECS:
        raise ContractValidationError(
            f"turing kv codec must be one of {sorted(ALLOWED_SUB3BIT_CODECS)}, got {codec!r}"
        )

    head_dim = _require_pos_int(data.get("head_dim", 128), "head_dim", maximum=4096)
    num_layers = _require_pos_int(data.get("num_layers"), "num_layers", maximum=1024)
    num_kv_heads = _require_pos_int(data.get("num_kv_heads"), "num_kv_heads", maximum=1024)

    expected_bpkv = expected_sub3bit_bytes_per_kv_head(codec, head_dim)
    raw_bpkv = data.get("bytes_per_kv_head", expected_bpkv)
    bytes_per_kv_head = _require_pos_int(raw_bpkv, "bytes_per_kv_head", maximum=65536)
    if bytes_per_kv_head != expected_bpkv:
        raise ContractValidationError(
            f"bytes_per_kv_head ({bytes_per_kv_head}) does not match {codec} at D={head_dim} "
            f"(expected {expected_bpkv})"
        )

    expected_bpt = num_layers * num_kv_heads * bytes_per_kv_head
    raw_bpt = data.get("bytes_per_token", expected_bpt)
    bytes_per_token = _require_pos_int(raw_bpt, "bytes_per_token", maximum=10**9)
    if bytes_per_token != expected_bpt:
        raise ContractValidationError(
            f"bytes_per_token ({bytes_per_token}) does not match "
            f"num_layers*num_kv_heads*bytes_per_kv_head ({expected_bpt})"
        )

    context_tokens = _require_pos_int(
        data.get("context_tokens"), "context_tokens", maximum=MAX_CONTEXT_TOKENS
    )
    if context_tokens < MIN_CONTEXT_TOKENS:
        raise ContractValidationError(
            f"context_tokens ({context_tokens}) must be in [{MIN_CONTEXT_TOKENS}, "
            f"{MAX_CONTEXT_TOKENS}]"
        )

    usable_vram_mib = _require_pos_float(
        data.get("usable_vram_mib", TESLA_T4_USABLE_VRAM_MIB),
        "usable_vram_mib",
    )
    nvml_total_vram_mib = _require_pos_float(
        data.get("nvml_total_vram_mib", TESLA_T4_NVML_TOTAL_VRAM_MIB),
        "nvml_total_vram_mib",
    )
    if nvml_total_vram_mib != TESLA_T4_NVML_TOTAL_VRAM_MIB:
        raise ContractValidationError(
            f"nvml_total_vram_mib ({nvml_total_vram_mib}) must equal pinned SM75 Tesla T4 "
            f"NVML total ({TESLA_T4_NVML_TOTAL_VRAM_MIB} MiB)"
        )
    if usable_vram_mib > nvml_total_vram_mib:
        raise ContractValidationError(
            f"usable_vram_mib ({usable_vram_mib}) cannot exceed "
            f"nvml_total_vram_mib ({nvml_total_vram_mib})"
        )
    if usable_vram_mib > TESLA_T4_USABLE_VRAM_MIB:
        raise ContractValidationError(
            f"usable_vram_mib ({usable_vram_mib}) exceeds pinned SM75 Tesla T4 usable VRAM "
            f"ceiling ({TESLA_T4_USABLE_VRAM_MIB} MiB vs {TESLA_T4_NVML_TOTAL_VRAM_MIB} MiB NVML)"
        )

    weights_non_embed_mib = _require_non_neg_float(
        data.get("weights_non_embed_mib"), "weights_non_embed_mib"
    )
    embeddings_untied_fp16 = require_bool_field(
        data, "embeddings_untied_fp16", default=True, field="embeddings_untied_fp16"
    )
    has_vocab = "vocab_size" in data and data["vocab_size"] is not None
    has_hidden = "hidden_size" in data and data["hidden_size"] is not None
    if has_vocab != has_hidden:
        raise ContractValidationError("vocab_size and hidden_size must be provided together")

    computed_untied_floor_mib: float | None = None
    if has_vocab and has_hidden:
        vocab_size = _require_pos_int(data["vocab_size"], "vocab_size", maximum=1_000_000)
        hidden_size = _require_pos_int(data["hidden_size"], "hidden_size", maximum=65_536)
        if hidden_size < num_kv_heads * head_dim or hidden_size % head_dim != 0:
            raise ContractValidationError(
                f"hidden_size ({hidden_size}) must be a multiple of head_dim ({head_dim}) "
                f"and >= num_kv_heads*head_dim ({num_kv_heads * head_dim})"
            )
        if _is_llama3_8b_model_id(model_id) and (
            vocab_size != LLAMA3_8B_VOCAB_SIZE or hidden_size != LLAMA3_8B_HIDDEN_SIZE
        ):
            raise ContractValidationError(
                f"Llama-3-8B profile requires vocab_size={LLAMA3_8B_VOCAB_SIZE} and "
                f"hidden_size={LLAMA3_8B_HIDDEN_SIZE}"
            )
        computed_untied_floor_mib = expected_untied_fp16_embeddings_mib(vocab_size, hidden_size)

    default_untied_mib = (
        (
            computed_untied_floor_mib
            if computed_untied_floor_mib is not None
            else UNTIED_FP16_EMBEDDINGS_MIB
        )
        if embeddings_untied_fp16
        else 0.0
    )
    untied_fp16_embeddings_mib = _require_non_neg_float(
        data.get("untied_fp16_embeddings_mib", default_untied_mib),
        "untied_fp16_embeddings_mib",
    )
    if embeddings_untied_fp16:
        if computed_untied_floor_mib is not None:
            if abs(untied_fp16_embeddings_mib - computed_untied_floor_mib) > _MIB_TOLERANCE:
                raise ContractValidationError(
                    f"untied_fp16_embeddings_mib ({untied_fp16_embeddings_mib}) disagrees with "
                    f"2*vocab_size*hidden_size*2/2**20 ({computed_untied_floor_mib:.3f} MiB)"
                )
        elif untied_fp16_embeddings_mib < UNTIED_FP16_EMBEDDINGS_MIB:
            raise ContractValidationError(
                f"untied_fp16_embeddings_mib ({untied_fp16_embeddings_mib}) below pinned "
                f"untied FP16 embedding floor ({UNTIED_FP16_EMBEDDINGS_MIB} MiB); supply "
                f"vocab_size and hidden_size for non-Llama-3-8B geometries"
            )
        if _is_llama3_8b_model_id(model_id) and (
            untied_fp16_embeddings_mib < UNTIED_FP16_EMBEDDINGS_MIB
        ):
            raise ContractValidationError(
                f"untied_fp16_embeddings_mib ({untied_fp16_embeddings_mib}) below pinned "
                f"Llama-3-8B floor ({UNTIED_FP16_EMBEDDINGS_MIB} MiB)"
            )
    elif untied_fp16_embeddings_mib != 0.0:
        raise ContractValidationError(
            "embeddings_untied_fp16=False requires untied_fp16_embeddings_mib == 0"
        )

    runtime_overhead_mib = _require_non_neg_float(
        data.get("runtime_overhead_mib", 0.0), "runtime_overhead_mib"
    )

    computed_kv_mib = (context_tokens * bytes_per_token) / float(BYTES_PER_MIB)
    if "kv_cache_mib" in data:
        declared_kv_mib = _require_non_neg_float(data["kv_cache_mib"], "kv_cache_mib")
        if abs(declared_kv_mib - computed_kv_mib) > _MIB_TOLERANCE:
            raise ContractValidationError(
                f"kv_cache_mib ({declared_kv_mib}) inconsistent with computed "
                f"{computed_kv_mib:.3f} MiB"
            )

    static_mib = weights_non_embed_mib + untied_fp16_embeddings_mib + runtime_overhead_mib
    computed_total_mib = static_mib + computed_kv_mib
    if not math.isfinite(computed_total_mib):
        raise ContractValidationError("total_resident_mib overflowed finite float range")
    if "total_resident_mib" in data:
        declared_total_mib = _require_non_neg_float(
            data["total_resident_mib"], "total_resident_mib"
        )
        if abs(declared_total_mib - computed_total_mib) > _MIB_TOLERANCE:
            raise ContractValidationError(
                f"total_resident_mib ({declared_total_mib}) inconsistent with computed "
                f"{computed_total_mib:.3f} MiB"
            )

    fits_usable = computed_total_mib <= usable_vram_mib
    if "fits_usable_vram" in data:
        declared_fits = require_bool_field(
            data, "fits_usable_vram", default=fits_usable, field="fits_usable_vram"
        )
        if declared_fits != fits_usable:
            raise ContractValidationError(
                f"fits_usable_vram ({declared_fits}) disagrees with usable ceiling "
                f"({computed_total_mib:.3f} MiB vs {usable_vram_mib:.3f} MiB usable)"
            )

    headroom_usable_mib = usable_vram_mib - computed_total_mib
    available_kv_mib = max(0.0, usable_vram_mib - static_mib)
    max_context_tokens_usable = int((available_kv_mib * float(BYTES_PER_MIB)) // bytes_per_token)

    one_bit_scale = _parse_one_bit_scale(data.get("one_bit_scale"))
    synthetic = require_bool_field(data, "synthetic", default=True, field="synthetic")
    raw_ts = data.get("timestamp_utc")
    if raw_ts is not None and not isinstance(raw_ts, str):
        raise ContractValidationError("timestamp_utc must be a string or null")
    if "notes" in data and (not isinstance(data["notes"], str) or len(data["notes"]) > 512):
        raise ContractValidationError("notes must be a string <= 512 chars")

    metrics: dict[str, float | int | str | bool] = {
        "codec": codec,
        "head_dim": head_dim,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "bytes_per_kv_head": bytes_per_kv_head,
        "bytes_per_token": bytes_per_token,
        "context_tokens": context_tokens,
        "usable_vram_mib": round(usable_vram_mib, 3),
        "nvml_total_vram_mib": round(nvml_total_vram_mib, 3),
        "untied_fp16_embeddings_mib": round(untied_fp16_embeddings_mib, 3),
        "kv_cache_mib": round(computed_kv_mib, 3),
        "total_resident_mib": round(computed_total_mib, 3),
        "headroom_usable_mib": round(headroom_usable_mib, 3),
        "fits_usable_vram": fits_usable,
        "max_context_tokens_usable": max_context_tokens_usable,
    }
    if one_bit_scale is not None:
        metrics["one_bit_scale_mode"] = one_bit_scale.mode
        metrics["one_bit_norm_ratio"] = round(one_bit_scale.norm_ratio, 9)
        metrics["one_bit_amgm_verified"] = one_bit_scale.bounded_amgm_verified

    receipt = make_receipt(
        receipt_id=f"turing-kv:{workload_id}",
        producer="boylenet-turing",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="simulated" if synthetic else "ok",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=raw_ts,
        metrics=metrics,
        notes="Normalized Turing SM75 sub-3-bit KV codec & usable-VRAM residency summary.",
    )
    return TuringKvResidencySummary(
        schema_version=cls.source_schema,
        workload_id=workload_id,
        model_id=model_id,
        codec=codec,
        head_dim=head_dim,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        bytes_per_kv_head=bytes_per_kv_head,
        bytes_per_token=bytes_per_token,
        context_tokens=context_tokens,
        usable_vram_mib=usable_vram_mib,
        nvml_total_vram_mib=nvml_total_vram_mib,
        weights_non_embed_mib=weights_non_embed_mib,
        embeddings_untied_fp16=embeddings_untied_fp16,
        untied_fp16_embeddings_mib=untied_fp16_embeddings_mib,
        runtime_overhead_mib=runtime_overhead_mib,
        kv_cache_mib=computed_kv_mib,
        total_resident_mib=computed_total_mib,
        headroom_usable_mib=headroom_usable_mib,
        fits_usable_vram=fits_usable,
        max_context_tokens_usable=max_context_tokens_usable,
        one_bit_scale=one_bit_scale,
        synthetic=synthetic,
        receipt=receipt,
    )


def consume_optional_turing_kv(
    raw: Mapping[str, Any] | str | bytes | None,
) -> TuringKvAdapterOutcome:
    """Optionally consume a Turing KV summary, degrading cleanly when absent."""
    if raw is None:
        return TuringKvAdapterOutcome(
            capability_id=TURING_KV_CAPABILITY_ID,
            peer_status=PeerStatus.COULD_NOT_LOOK,
            available=False,
            summary=None,
            reason="turing_peer_absent",
        )
    try:
        summary = adapt_turing_kv_summary(raw)
    except OpsecViolationError:
        return TuringKvAdapterOutcome(
            capability_id=TURING_KV_CAPABILITY_ID,
            peer_status=PeerStatus.REJECTED,
            available=False,
            summary=None,
            reason="opsec_gate_rejected",
        )
    except (ContractValidationError, StrictJSONError) as exc:
        return TuringKvAdapterOutcome(
            capability_id=TURING_KV_CAPABILITY_ID,
            peer_status=PeerStatus.REJECTED,
            available=False,
            summary=None,
            reason=f"turing_kv_validation_failed:{type(exc).__name__}",
        )
    return TuringKvAdapterOutcome(
        capability_id=TURING_KV_CAPABILITY_ID,
        peer_status=PeerStatus.DISCOVERED,
        available=True,
        summary=summary,
        reason="ok",
    )


def turing_kv_synthetic_fixture(
    *,
    codec: str = "k3v2",
    context_tokens: int = 262_144,
    scale_mode: str = "uip_eb50",
    embeddings_untied_fp16: bool = True,
) -> dict[str, Any]:
    """Return an OPSEC-clean synthetic ``boylenet.turing.kv_codec.v1`` summary."""
    bpkv = expected_sub3bit_bytes_per_kv_head(codec, 128)
    num_layers = 32
    num_kv_heads = 8
    bpt = num_layers * num_kv_heads * bpkv
    weights_non_embed_mib = 3_604.0
    untied_mib = UNTIED_FP16_EMBEDDINGS_MIB if embeddings_untied_fp16 else 0.0
    runtime_mib = 1_024.0
    kv_mib = (context_tokens * bpt) / float(BYTES_PER_MIB)
    total_mib = weights_non_embed_mib + untied_mib + runtime_mib + kv_mib
    norm_ratio = 1.12 if scale_mode == "uip_eb50" else 0.985
    return {
        "schema_version": TURING_KV_CAPABILITY_ID,
        "workload_id": f"turing-kv-{codec}-{context_tokens}",
        "model_id": "llama3-8b-gqa-ref",
        "codec": codec,
        "head_dim": 128,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "bytes_per_kv_head": bpkv,
        "bytes_per_token": bpt,
        "context_tokens": context_tokens,
        "usable_vram_mib": TESLA_T4_USABLE_VRAM_MIB,
        "nvml_total_vram_mib": TESLA_T4_NVML_TOTAL_VRAM_MIB,
        "weights_non_embed_mib": weights_non_embed_mib,
        "embeddings_untied_fp16": embeddings_untied_fp16,
        "untied_fp16_embeddings_mib": untied_mib,
        "runtime_overhead_mib": runtime_mib,
        "kv_cache_mib": round(kv_mib, 6),
        "total_resident_mib": round(total_mib, 6),
        "fits_usable_vram": total_mib <= TESLA_T4_USABLE_VRAM_MIB,
        "one_bit_scale": {
            "mode": scale_mode,
            "norm_ratio": norm_ratio,
            "amgm_bound": AMGM_NORM_RATIO_BOUND,
            "bounded_amgm_verified": True,
            "damping_alpha": 0.5 if scale_mode == "uip_eb50" else 1.0,
        },
        "synthetic": True,
        "timestamp_utc": "2026-12-25T05:00:00Z",
    }


__all__ = [
    "ALLOWED_ONE_BIT_SCALE_MODES",
    "ALLOWED_SUB3BIT_CODECS",
    "AMGM_NORM_RATIO_BOUND",
    "BYTES_PER_MIB",
    "LLAMA3_8B_HIDDEN_SIZE",
    "LLAMA3_8B_VOCAB_SIZE",
    "MAX_CONTEXT_TOKENS",
    "MIN_CONTEXT_TOKENS",
    "SUB3BIT_CODEC_BITS",
    "SUB3BIT_CODEC_BYTES_PER_KV_D128",
    "SUPPORTED_CONTEXT_TIERS",
    "TESLA_T4_NVML_TOTAL_VRAM_MIB",
    "TESLA_T4_USABLE_VRAM_MIB",
    "TURING_KV_CAPABILITY",
    "TURING_KV_CAPABILITY_ID",
    "UNTIED_FP16_EMBEDDINGS_MIB",
    "OneBitScaleMetadata",
    "TuringKvAdapterOutcome",
    "TuringKvResidencySummary",
    "adapt_turing_kv_summary",
    "consume_optional_turing_kv",
    "expected_sub3bit_bytes_per_kv_head",
    "expected_untied_fp16_embeddings_mib",
    "turing_kv_synthetic_fixture",
]
