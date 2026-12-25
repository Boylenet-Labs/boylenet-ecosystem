"""Additive v2.6 multi-adapter composition pipeline (standalone & integrated modes).

Pure standard library with zero sibling-repository imports. Composes the v2.6
optional capabilities while preserving 100% backward compatibility with all
existing v1/v2 contracts, schemas, and pipelines:

1. ``turing_kv`` (``boylenet.turing.kv_codec.v1``): SM75 sub-3-bit codec &
   32K-1M usable VRAM residency accounting (``15,095.1 MiB`` usable vs
   ``15,360.0 MiB`` NVML total, ``2,004.0 MiB`` untied FP16 embeddings,
   bounded 1-bit ``uip_eb50``/``uip_cn`` scale metadata).
2. ``fabric_magkv`` (``boylenet.fabric.magkv02.v1``): ``MAGKV02\\0`` wire
   framing (``4=k3v2``, ``5=k2v3``, ``6=k2v2``, wire FP16 ``mu_k`` flag,
   Castagnoli CRC32C verification receipt), cross-validated against Turing.
3. ``bench_byte_iso`` (``boylenet.bench.byte_iso.v1``): paired-stats byte-iso
   regression gate cross-validated against Turing & Fabric byte footprints.
4. ``ups_thermal_safety`` (``boylenet.safety.ups_thermal.v1``): fail-closed
   read-only safety envelope joining ``flight-recorder`` multi-UPS surge /
   runtime-cliff evidence, ``grid`` simulation-only Peukert rebalance plan, and
   ``thermal-digital-twin`` predictive admission plan.

Supports both:
* **Standalone isolated mode** (all sibling repos absent, zero network/Hub
  access, deterministic contract-verified fallback recorded as ``COULD_NOT_LOOK``),
* **Integrated multi-adapter mode** (all peer payloads supplied and
  cross-validated end-to-end; missing or bad peer inputs fail closed).
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from boylenet_ecosystem.adapters.fabric_magkv_adapter import (
    FABRIC_MAGKV_CAPABILITY_ID,
    Magkv02FrameSummary,
    adapt_fabric_magkv02_frame,
    fabric_magkv02_synthetic_fixture,
)
from boylenet_ecosystem.adapters.turing_kv_adapter import (
    TURING_KV_CAPABILITY_ID,
    TuringKvResidencySummary,
    adapt_turing_kv_summary,
    turing_kv_synthetic_fixture,
)
from boylenet_ecosystem.adapters.ups_thermal_safety_adapter import (
    DEFAULT_MAX_STALENESS_S,
    MAX_ALLOWED_STALENESS_S,
    MAX_EPOCH_S,
    MIN_EPOCH_S,
    UPS_THERMAL_SAFETY_CAPABILITY_ID,
    SafetyEnvelopeViolationError,
    UnifiedSafetyEnvelope,
    join_ups_thermal_safety_envelope,
    ups_thermal_synthetic_fixtures,
)
from boylenet_ecosystem.contracts import (
    ContractValidationError,
    NormalizedReceipt,
    SafetyViolationError,
    classify_schema_version,
    make_receipt,
    require_bool_field,
)
from boylenet_ecosystem.discovery import PeerStatus
from boylenet_ecosystem.integration_contracts import assert_integration_opsec_clean
from boylenet_ecosystem.integration_fixtures import DEFAULT_SEED, require_seed
from boylenet_ecosystem.opsec import OpsecViolationError, assert_opsec_clean
from boylenet_ecosystem.strict_json import (
    StrictJSONError,
    canonical_sha256,
    is_exact_int,
    is_finite_number,
    strict_loads,
)

V26_COMPOSITION_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.v26_composition.v1"
BENCH_BYTE_ISO_CAPABILITY_ID: Final[str] = "boylenet.bench.byte_iso.v1"

V26_CAPABILITY_IDS: Final[tuple[str, ...]] = (
    TURING_KV_CAPABILITY_ID,
    FABRIC_MAGKV_CAPABILITY_ID,
    BENCH_BYTE_ISO_CAPABILITY_ID,
    UPS_THERMAL_SAFETY_CAPABILITY_ID,
)
V26_STAGE_ORDER: Final[tuple[str, ...]] = (
    "turing_kv",
    "fabric_magkv",
    "bench_byte_iso",
    "ups_thermal_safety",
)
V26_MODES: Final[tuple[str, ...]] = ("auto", "standalone", "integrated")
DEFAULT_V26_NOW_EPOCH_S: Final[float] = 1_798_174_860.0

ALLOWED_BYTE_ISO_VERDICTS: Final[frozenset[str]] = frozenset(
    {"A_BETTER", "B_BETTER", "TIE", "MIXED_TRADEOFF", "NOT_BYTE_ISO"}
)
_ALLOWED_BYTE_ISO_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "schema",
        "workload_id",
        "arm_a_name",
        "arm_b_name",
        "bytes_per_entry_a",
        "bytes_per_entry_b",
        "byte_iso_verified",
        "n_pairs",
        "mean_loss_delta",
        "ci_low",
        "ci_high",
        "p_value",
        "alpha",
        "retrieval_mcnemar_p",
        "retrieval_pass_rate_a",
        "retrieval_pass_rate_b",
        "verdict",
        "synthetic",
        "timestamp_utc",
    }
)
_V26_SAFETY_BLOCK: Final[dict[str, Any]] = {
    "simulation_only": True,
    "live_actuator_writes": 0,
    "live_clearance_granted": False,
    "speculative_credit_w": 0.0,
    "live_side_effects": False,
    "read_only": True,
}


@dataclass(frozen=True, slots=True)
class BenchByteIsoGateSummary:
    """Validated pure-stdlib paired-stats & byte-iso gate summary."""

    schema_version: str
    workload_id: str
    arm_a_name: str
    arm_b_name: str
    bytes_per_entry_a: float
    bytes_per_entry_b: float
    byte_iso_verified: bool
    n_pairs: int
    mean_loss_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    alpha: float
    retrieval_mcnemar_p: float | None
    retrieval_pass_rate_a: float | None
    retrieval_pass_rate_b: float | None
    verdict: str
    synthetic: bool
    receipt: NormalizedReceipt

    def __post_init__(self) -> None:
        if (
            not isinstance(self.arm_a_name, str)
            or not self.arm_a_name.strip()
            or not isinstance(self.arm_b_name, str)
            or not self.arm_b_name.strip()
        ):
            raise ContractValidationError("bench_byte_iso arm names must be non-empty strings")
        if self.arm_a_name.strip().lower() == self.arm_b_name.strip().lower():
            raise ContractValidationError(
                f"bench_byte_iso arm_a_name ({self.arm_a_name!r}) and arm_b_name "
                f"({self.arm_b_name!r}) must be distinct arms"
            )
        if (
            not is_finite_number(self.bytes_per_entry_a)
            or float(self.bytes_per_entry_a) <= 0.0
        ):
            raise ContractValidationError("bytes_per_entry_a must be a positive finite number")
        if (
            not is_finite_number(self.bytes_per_entry_b)
            or float(self.bytes_per_entry_b) <= 0.0
        ):
            raise ContractValidationError("bytes_per_entry_b must be a positive finite number")
        actual_byte_iso = (
            abs(float(self.bytes_per_entry_a) - float(self.bytes_per_entry_b)) <= 1e-9
        )
        if (
            not isinstance(self.byte_iso_verified, bool)
            or self.byte_iso_verified != actual_byte_iso
        ):
            raise ContractValidationError(
                f"byte_iso_verified ({self.byte_iso_verified}) disagrees with "
                f"bytes_per_entry_a={self.bytes_per_entry_a} vs "
                f"bytes_per_entry_b={self.bytes_per_entry_b}"
            )
        if not is_exact_int(self.n_pairs) or self.n_pairs < 2 or self.n_pairs > 10_000_000:
            raise ContractValidationError("n_pairs must be an integer >= 2")
        if (
            not is_finite_number(self.mean_loss_delta)
            or not is_finite_number(self.ci_low)
            or not is_finite_number(self.ci_high)
        ):
            raise ContractValidationError("mean_loss_delta, ci_low, ci_high must be finite numbers")
        ci_lo = float(self.ci_low)
        ci_hi = float(self.ci_high)
        mean_d = float(self.mean_loss_delta)
        if not (ci_lo - 1e-9 <= mean_d <= ci_hi + 1e-9) or ci_lo > ci_hi:
            raise ContractValidationError(
                "CI ordering violated: expected ci_low <= mean <= ci_high"
            )
        p_val = _require_prob(self.p_value, "p_value", allow_zero=False)
        alpha_val = _require_prob(self.alpha, "alpha", allow_zero=False)
        if alpha_val > 0.5:
            raise ContractValidationError("alpha must be in (0.0, 0.5]")
        if self.retrieval_mcnemar_p is not None:
            _require_prob(self.retrieval_mcnemar_p, "retrieval_mcnemar_p", allow_zero=False)
        if self.retrieval_pass_rate_a is not None:
            _require_prob(self.retrieval_pass_rate_a, "retrieval_pass_rate_a", allow_zero=True)
        if self.retrieval_pass_rate_b is not None:
            _require_prob(self.retrieval_pass_rate_b, "retrieval_pass_rate_b", allow_zero=True)
        if not isinstance(self.verdict, str) or self.verdict not in ALLOWED_BYTE_ISO_VERDICTS:
            raise ContractValidationError(f"bench_byte_iso invalid verdict: {self.verdict!r}")
        if not actual_byte_iso and self.verdict != "NOT_BYTE_ISO":
            raise ContractValidationError(
                "non-byte-iso arms must fail closed with verdict='NOT_BYTE_ISO'"
            )
        if actual_byte_iso and self.verdict == "NOT_BYTE_ISO":
            raise ContractValidationError(
                "byte-iso arms cannot report verdict='NOT_BYTE_ISO'"
            )
        # Verdict-vs-statistics consistency (mean_loss_delta = loss_A - loss_B; lower is better).
        if ci_lo > 0.0 and self.verdict in {"TIE", "A_BETTER"}:
            raise ContractValidationError(
                f"bench_byte_iso verdict {self.verdict!r} contradicts strictly positive "
                f"loss delta CI [{ci_lo}, {ci_hi}]"
            )
        if ci_hi < 0.0 and self.verdict in {"TIE", "B_BETTER"}:
            raise ContractValidationError(
                f"bench_byte_iso verdict {self.verdict!r} contradicts strictly negative "
                f"loss delta CI [{ci_lo}, {ci_hi}]"
            )
        if self.verdict == "A_BETTER" and (
            mean_d >= 0.0 or ci_hi > 0.0 or p_val > alpha_val
        ):
            raise ContractValidationError(
                f"bench_byte_iso verdict 'A_BETTER' requires mean_loss_delta < 0.0, "
                f"ci_high <= 0.0, and p_value <= alpha (got mean={mean_d}, "
                f"ci=[{ci_lo}, {ci_hi}], p={p_val}, alpha={alpha_val})"
            )
        if self.verdict == "B_BETTER" and (
            mean_d <= 0.0 or ci_lo < 0.0 or p_val > alpha_val
        ):
            raise ContractValidationError(
                f"bench_byte_iso verdict 'B_BETTER' requires mean_loss_delta > 0.0, "
                f"ci_low >= 0.0, and p_value <= alpha (got mean={mean_d}, "
                f"ci=[{ci_lo}, {ci_hi}], p={p_val}, alpha={alpha_val})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workload_id": self.workload_id,
            "arm_a_name": self.arm_a_name,
            "arm_b_name": self.arm_b_name,
            "bytes_per_entry_a": self.bytes_per_entry_a,
            "bytes_per_entry_b": self.bytes_per_entry_b,
            "byte_iso_verified": self.byte_iso_verified,
            "n_pairs": self.n_pairs,
            "mean_loss_delta": round(self.mean_loss_delta, 9),
            "ci_low": round(self.ci_low, 9),
            "ci_high": round(self.ci_high, 9),
            "p_value": round(self.p_value, 9),
            "alpha": round(self.alpha, 6),
            "retrieval_mcnemar_p": (
                None if self.retrieval_mcnemar_p is None else round(self.retrieval_mcnemar_p, 9)
            ),
            "retrieval_pass_rate_a": (
                None if self.retrieval_pass_rate_a is None else round(self.retrieval_pass_rate_a, 6)
            ),
            "retrieval_pass_rate_b": (
                None if self.retrieval_pass_rate_b is None else round(self.retrieval_pass_rate_b, 6)
            ),
            "verdict": self.verdict,
            "synthetic": self.synthetic,
            "receipt": self.receipt.to_dict(),
        }


def _decode_mapping(raw: Mapping[str, Any] | str | bytes, label: str) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        try:
            parsed = strict_loads(raw)
        except StrictJSONError as exc:
            raise ContractValidationError(f"{label}: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise ContractValidationError(f"{label} root must be a JSON object")
        return parsed
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError(f"{label} must be a mapping or strict JSON")


def _require_prob(value: Any, field: str, *, allow_zero: bool) -> float:
    if not is_finite_number(value):
        raise ContractValidationError(f"{field} must be a finite number")
    num = float(value)
    if (allow_zero and num < 0.0) or (not allow_zero and num <= 0.0) or num > 1.0:
        lo_bracket = "[" if allow_zero else "("
        raise ContractValidationError(f"{field} must be in {lo_bracket}0.0, 1.0]")
    return num


def adapt_bench_byte_iso_gate(raw: Mapping[str, Any] | str | bytes) -> BenchByteIsoGateSummary:
    """Validate a ``boylenet.bench.byte_iso.v1`` paired-stats byte-iso gate summary."""
    data = _decode_mapping(raw, "bench_byte_iso")
    assert_opsec_clean(data, label="bench_byte_iso")
    unknown = set(data.keys()) - _ALLOWED_BYTE_ISO_KEYS
    if unknown:
        raise ContractValidationError(f"unexpected bench_byte_iso keys: {sorted(unknown)}")
    cls = classify_schema_version(data, family_hint="bench.byte_iso")

    workload_id = data.get("workload_id")
    arm_a_name = data.get("arm_a_name")
    arm_b_name = data.get("arm_b_name")
    for field_name, val in (
        ("workload_id", workload_id),
        ("arm_a_name", arm_a_name),
        ("arm_b_name", arm_b_name),
    ):
        if not isinstance(val, str) or not val.strip() or len(val) > 128:
            raise ContractValidationError(f"bench_byte_iso.{field_name} must be non-empty string")
    if not isinstance(workload_id, str) or not isinstance(arm_a_name, str) or not isinstance(
        arm_b_name, str
    ):
        raise ContractValidationError("bench_byte_iso names must be strings")
    if arm_a_name.strip().lower() == arm_b_name.strip().lower():
        raise ContractValidationError(
            f"bench_byte_iso arm_a_name ({arm_a_name!r}) and arm_b_name ({arm_b_name!r}) "
            f"must be distinct arms"
        )

    bpe_a_raw = data.get("bytes_per_entry_a")
    bpe_b_raw = data.get("bytes_per_entry_b")
    if not is_finite_number(bpe_a_raw) or float(bpe_a_raw) <= 0.0:
        raise ContractValidationError("bytes_per_entry_a must be a positive finite number")
    if not is_finite_number(bpe_b_raw) or float(bpe_b_raw) <= 0.0:
        raise ContractValidationError("bytes_per_entry_b must be a positive finite number")
    bpe_a = float(bpe_a_raw)
    bpe_b = float(bpe_b_raw)

    actual_byte_iso = abs(bpe_a - bpe_b) <= 1e-9
    declared_byte_iso = require_bool_field(
        data, "byte_iso_verified", default=actual_byte_iso, field="byte_iso_verified"
    )
    if declared_byte_iso != actual_byte_iso:
        raise ContractValidationError(
            f"byte_iso_verified ({declared_byte_iso}) disagrees with "
            f"bytes_per_entry_a={bpe_a} vs bytes_per_entry_b={bpe_b}"
        )

    n_pairs = data.get("n_pairs")
    if not is_exact_int(n_pairs) or n_pairs < 2 or n_pairs > 10_000_000:
        raise ContractValidationError("n_pairs must be an integer >= 2")

    mean_delta_raw = data.get("mean_loss_delta")
    ci_low_raw = data.get("ci_low")
    ci_high_raw = data.get("ci_high")
    if (
        not is_finite_number(mean_delta_raw)
        or not is_finite_number(ci_low_raw)
        or not is_finite_number(ci_high_raw)
    ):
        raise ContractValidationError("mean_loss_delta, ci_low, ci_high must be finite numbers")
    mean_delta = float(mean_delta_raw)
    ci_low = float(ci_low_raw)
    ci_high = float(ci_high_raw)
    if not (ci_low - 1e-9 <= mean_delta <= ci_high + 1e-9) or ci_low > ci_high:
        raise ContractValidationError("CI ordering violated: expected ci_low <= mean <= ci_high")

    p_value = _require_prob(data.get("p_value"), "p_value", allow_zero=False)
    alpha = _require_prob(data.get("alpha", 0.05), "alpha", allow_zero=False)
    if alpha > 0.5:
        raise ContractValidationError("alpha must be in (0.0, 0.5]")

    ret_p_raw = data.get("retrieval_mcnemar_p")
    ret_a_raw = data.get("retrieval_pass_rate_a")
    ret_b_raw = data.get("retrieval_pass_rate_b")
    ret_p = None if ret_p_raw is None else _require_prob(
        ret_p_raw, "retrieval_mcnemar_p", allow_zero=False
    )
    ret_a = None if ret_a_raw is None else _require_prob(
        ret_a_raw, "retrieval_pass_rate_a", allow_zero=True
    )
    ret_b = None if ret_b_raw is None else _require_prob(
        ret_b_raw, "retrieval_pass_rate_b", allow_zero=True
    )

    verdict = data.get("verdict")
    if not isinstance(verdict, str) or verdict not in ALLOWED_BYTE_ISO_VERDICTS:
        raise ContractValidationError(f"bench_byte_iso invalid verdict: {verdict!r}")
    if not actual_byte_iso and verdict != "NOT_BYTE_ISO":
        raise ContractValidationError(
            "non-byte-iso arms must fail closed with verdict='NOT_BYTE_ISO'"
        )
    if actual_byte_iso and verdict == "NOT_BYTE_ISO":
        raise ContractValidationError(
            "byte-iso arms cannot report verdict='NOT_BYTE_ISO'"
        )

    synthetic = require_bool_field(data, "synthetic", default=True, field="synthetic")
    raw_ts = data.get("timestamp_utc")
    if raw_ts is not None and not isinstance(raw_ts, str):
        raise ContractValidationError("timestamp_utc must be a string or null")

    receipt = make_receipt(
        receipt_id=f"bench-byte-iso:{workload_id}",
        producer="boylenet-bench",
        workload_id=workload_id,
        source_schema=cls.source_schema,
        schema_generation=cls.schema_generation,
        legacy_adapted=cls.legacy_adapted,
        status="simulated" if synthetic else "ok",
        synthetic=synthetic,
        execution_mode="offline_analysis",
        timestamp_utc=raw_ts,
        metrics={
            "arm_a_name": arm_a_name,
            "arm_b_name": arm_b_name,
            "bytes_per_entry_a": bpe_a,
            "bytes_per_entry_b": bpe_b,
            "byte_iso_verified": actual_byte_iso,
            "n_pairs": int(n_pairs),
            "mean_loss_delta": round(mean_delta, 9),
            "p_value": round(p_value, 9),
            "verdict": verdict,
        },
        notes="Normalized paired-stats byte-iso regression gate receipt.",
    )
    return BenchByteIsoGateSummary(
        schema_version=cls.source_schema,
        workload_id=workload_id,
        arm_a_name=arm_a_name,
        arm_b_name=arm_b_name,
        bytes_per_entry_a=bpe_a,
        bytes_per_entry_b=bpe_b,
        byte_iso_verified=actual_byte_iso,
        n_pairs=int(n_pairs),
        mean_loss_delta=mean_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        alpha=alpha,
        retrieval_mcnemar_p=ret_p,
        retrieval_pass_rate_a=ret_a,
        retrieval_pass_rate_b=ret_b,
        verdict=verdict,
        synthetic=synthetic,
        receipt=receipt,
    )


def bench_byte_iso_synthetic_fixture(
    *,
    arm_a_name: str = "k3v2",
    arm_b_name: str = "k2v3",
    bytes_per_entry: float = 84.0,
) -> dict[str, Any]:
    """Return an OPSEC-clean synthetic ``boylenet.bench.byte_iso.v1`` summary."""
    return {
        "schema_version": BENCH_BYTE_ISO_CAPABILITY_ID,
        "workload_id": f"byte-iso-{arm_a_name}-vs-{arm_b_name}",
        "arm_a_name": arm_a_name,
        "arm_b_name": arm_b_name,
        "bytes_per_entry_a": bytes_per_entry,
        "bytes_per_entry_b": bytes_per_entry,
        "byte_iso_verified": True,
        "n_pairs": 64,
        "mean_loss_delta": -0.0185,
        "ci_low": -0.0310,
        "ci_high": -0.0062,
        "p_value": 0.0039,
        "alpha": 0.05,
        "retrieval_mcnemar_p": 0.03125,
        "retrieval_pass_rate_a": 0.96875,
        "retrieval_pass_rate_b": 0.875,
        "verdict": "A_BETTER",
        "synthetic": True,
        "timestamp_utc": "2026-12-25T05:00:00Z",
    }


def build_v26_reference_bundle(
    *,
    now_epoch_s: float = DEFAULT_V26_NOW_EPOCH_S,
) -> dict[str, dict[str, Any]]:
    """Build deterministic, OPSEC-clean synthetic reference payloads for all v2.6 adapters."""
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=now_epoch_s)
    return {
        "turing_kv": turing_kv_synthetic_fixture(
            codec="k3v2", context_tokens=262_144, scale_mode="uip_eb50"
        ),
        "fabric_magkv": fabric_magkv02_synthetic_fixture(
            encoding_id=4, mu_k_wire_fp16=True, seq_len=32_768
        ),
        "bench_byte_iso": bench_byte_iso_synthetic_fixture(
            arm_a_name="k3v2", arm_b_name="k2v3", bytes_per_entry=84.0
        ),
        "flight_recorder_evidence": fr,
        "grid_rebalance_plan": grid,
        "thermal_admission_plan": thermal,
    }


def _classify_exception_code(exc: Exception) -> str:
    if isinstance(exc, OpsecViolationError):
        return "opsec_gate_rejected"
    if isinstance(exc, SafetyEnvelopeViolationError):
        return "safety_envelope_violation"
    if isinstance(exc, SafetyViolationError):
        return "safety_violation"
    if isinstance(exc, StrictJSONError):
        return "strict_json_rejected"
    if isinstance(exc, ContractValidationError):
        return "contract_validation_failed"
    return f"unexpected_error:{type(exc).__name__}"


def _stage_chain_link(
    previous: str,
    *,
    stage: str,
    capability_id: str,
    status: str,
    peer_status: str,
    source: str,
    reason: str,
    output_sha256: str | None,
) -> dict[str, Any]:
    link: dict[str, Any] = {
        "stage": stage,
        "capability_id": capability_id,
        "status": status,
        "peer_status": peer_status,
        "source": source,
        "reason": reason,
        "output_sha256": output_sha256,
    }
    link["chain_sha256"] = canonical_sha256({"previous": previous, **link})
    return link


def _validate_peer_opsec(raw: Any, label: str) -> None:
    if isinstance(raw, (str, bytes)):
        parsed = strict_loads(raw)
        assert_integration_opsec_clean(parsed, label=label)
    else:
        assert_integration_opsec_clean(raw, label=label)


def run_v26_composition_pipeline(
    *,
    mode: str = "auto",
    seed: int = DEFAULT_SEED,
    now_epoch_s: float | None = None,
    max_staleness_s: float = DEFAULT_MAX_STALENESS_S,
    turing_kv: Mapping[str, Any] | str | bytes | None = None,
    fabric_magkv: Mapping[str, Any] | str | bytes | None = None,
    bench_byte_iso: Mapping[str, Any] | str | bytes | None = None,
    flight_recorder_evidence: Mapping[str, Any] | str | bytes | None = None,
    grid_rebalance_plan: Mapping[str, Any] | str | bytes | None = None,
    thermal_admission_plan: Mapping[str, Any] | str | bytes | None = None,
) -> dict[str, Any]:
    """Run the v2.6 cross-adapter composition pipeline in standalone or integrated mode.

    Cross-validates:
      ``Turing SM75 KV residency``
        -> ``Fabric MAGKV02 wire framing``
        -> ``Bench paired-stats byte-iso gate``
        -> ``Grid + Flight-Recorder + Thermal-Twin simulation-only safety envelope``.

    * In ``standalone`` mode (or ``auto`` with all peer inputs absent), every
      optional peer resolves cleanly to ``COULD_NOT_LOOK`` and executes on the
      deterministic built-in synthetic reference bundle with zero network or
      sibling-repo access.
    * In ``integrated`` mode, all four capability feeds MUST be supplied by
      peers; any absent or invalid feed fails closed (never falls back to
      synthetic reference data). When ``now_epoch_s`` is omitted in integrated
      or real-peer mode, freshness checks use real current UTC time
      (``time.time()``) instead of a hardcoded epoch.
    * In ``auto`` mode with any real peer feed supplied, synthetic
      ``builtin_reference`` documents are NEVER substituted for any missing
      stage (Turing, Fabric, Bench, or UPS/thermal safety); missing stages are
      marked absent and fail closed.
    * Any safety invariant violation (``simulation_only=False``,
      ``live_actuator_writes!=0``, ``live_clearance_granted=True``, stale
      telemetry, NaN/Inf, duplicate feeds, OPSEC violations) ALWAYS fails
      closed.
    """
    if mode not in V26_MODES:
        raise ContractValidationError(f"mode must be one of {list(V26_MODES)}")
    seed = require_seed(seed)
    if not is_finite_number(max_staleness_s) or float(max_staleness_s) <= 0.0:
        raise ContractValidationError("max_staleness_s must be a positive finite number")
    if float(max_staleness_s) > MAX_ALLOWED_STALENESS_S:
        raise SafetyEnvelopeViolationError(
            f"max_staleness_s ({max_staleness_s}) exceeds immutable freshness ceiling "
            f"{MAX_ALLOWED_STALENESS_S} s"
        )

    any_peer_supplied = any(
        x is not None
        for x in (
            turing_kv,
            fabric_magkv,
            bench_byte_iso,
            flight_recorder_evidence,
            grid_rebalance_plan,
            thermal_admission_plan,
        )
    )
    if now_epoch_s is not None:
        if (
            not is_finite_number(now_epoch_s)
            or float(now_epoch_s) < MIN_EPOCH_S
            or float(now_epoch_s) > MAX_EPOCH_S
        ):
            raise ContractValidationError(
                f"now_epoch_s must be a finite epoch within [{MIN_EPOCH_S}, {MAX_EPOCH_S}]"
            )
        resolved_now = float(now_epoch_s)
    elif mode == "standalone" or (mode == "auto" and not any_peer_supplied):
        resolved_now = DEFAULT_V26_NOW_EPOCH_S
    else:
        resolved_now = time.time()

    # Resolve inputs per capability without ever substituting synthetic data once any peer exists.
    if mode == "standalone" or (mode == "auto" and not any_peer_supplied):
        ref = build_v26_reference_bundle(now_epoch_s=resolved_now)
        in_turing: Any = ref["turing_kv"]
        in_fabric: Any = ref["fabric_magkv"]
        in_bench: Any = ref["bench_byte_iso"]
        in_fr: Any = ref["flight_recorder_evidence"]
        in_grid: Any = ref["grid_rebalance_plan"]
        in_thermal: Any = ref["thermal_admission_plan"]
        sources = dict.fromkeys(V26_STAGE_ORDER, "builtin_reference")
        peer_statuses = dict.fromkeys(V26_STAGE_ORDER, str(PeerStatus.COULD_NOT_LOOK))
        missing_stage_reason: dict[str, str | None] = dict.fromkeys(V26_STAGE_ORDER, None)
    else:
        sources = {}
        peer_statuses = {}
        missing_stage_reason = {}

        def _resolve_single(stage: str, raw: Any) -> Any:
            if raw is not None:
                sources[stage] = "explicit_peer"
                peer_statuses[stage] = str(PeerStatus.DISCOVERED)
                missing_stage_reason[stage] = None
                return raw
            sources[stage] = "none"
            peer_statuses[stage] = str(PeerStatus.COULD_NOT_LOOK)
            if mode == "integrated":
                missing_stage_reason[stage] = f"integrated_mode_requires_peer_document:{stage}"
            else:
                missing_stage_reason[stage] = (
                    f"partial_peer_mode_forbids_synthetic_substitution:{stage}"
                )
            return None

        in_turing = _resolve_single("turing_kv", turing_kv)
        in_fabric = _resolve_single("fabric_magkv", fabric_magkv)
        in_bench = _resolve_single("bench_byte_iso", bench_byte_iso)

        safety_map = {
            "flight_recorder_evidence": flight_recorder_evidence,
            "grid_rebalance_plan": grid_rebalance_plan,
            "thermal_admission_plan": thermal_admission_plan,
        }
        present_safety = [k for k, v in safety_map.items() if v is not None]
        if len(present_safety) == 3:
            in_fr = flight_recorder_evidence
            in_grid = grid_rebalance_plan
            in_thermal = thermal_admission_plan
            sources["ups_thermal_safety"] = "explicit_peer"
            peer_statuses["ups_thermal_safety"] = str(PeerStatus.DISCOVERED)
            missing_stage_reason["ups_thermal_safety"] = None
        elif len(present_safety) == 0:
            in_fr = in_grid = in_thermal = None
            sources["ups_thermal_safety"] = "none"
            peer_statuses["ups_thermal_safety"] = str(PeerStatus.COULD_NOT_LOOK)
            if mode == "integrated":
                missing_stage_reason["ups_thermal_safety"] = (
                    "integrated_mode_requires_peer_document:ups_thermal_safety"
                )
            else:
                missing_stage_reason["ups_thermal_safety"] = (
                    "partial_peer_mode_forbids_synthetic_safety_substitution"
                )
        else:
            missing_names = ",".join(sorted(k for k, v in safety_map.items() if v is None))
            in_fr = in_grid = in_thermal = None
            sources["ups_thermal_safety"] = "explicit_peer"
            peer_statuses["ups_thermal_safety"] = str(PeerStatus.REJECTED)
            missing_stage_reason["ups_thermal_safety"] = f"incomplete_safety_feeds:{missing_names}"

    peer_stage_count = sum(1 for s in sources.values() if s == "explicit_peer")
    if peer_stage_count == 0:
        effective_mode = "standalone"
    elif peer_stage_count == len(V26_STAGE_ORDER):
        effective_mode = "integrated"
    else:
        effective_mode = "partial"

    previous = canonical_sha256(
        {
            "chain": V26_COMPOSITION_SCHEMA_VERSION,
            "seed": seed,
            "requested_mode": mode,
            "now_epoch_s": resolved_now,
        }
    )
    stage_chain: list[dict[str, Any]] = []
    stage_reports: dict[str, dict[str, Any] | None] = dict.fromkeys(V26_STAGE_ORDER, None)
    cross_checks: dict[str, bool] = {
        "turing_fits_usable_vram": False,
        "turing_fabric_codec_and_geometry_match": False,
        "bench_byte_iso_matches_codec": False,
        "safety_envelope_simulation_only_verified": False,
    }

    # --- Stage 1: Turing SM75 KV residency ---
    turing_summary: TuringKvResidencySummary | None = None
    s1_missing = missing_stage_reason["turing_kv"]
    if s1_missing is not None:
        s1_status, s1_reason, s1_sha = "FAIL_CLOSED", s1_missing, None
    else:
        try:
            _validate_peer_opsec(in_turing, "v26.turing_kv")
            turing_summary = adapt_turing_kv_summary(in_turing)
            if not turing_summary.fits_usable_vram:
                s1_status = "FAIL_CLOSED"
                s1_reason = "turing_kv_exceeds_usable_vram_ceiling"
                s1_sha = None
                stage_reports["turing_kv"] = turing_summary.to_dict()
            else:
                cross_checks["turing_fits_usable_vram"] = True
                report_dict = turing_summary.to_dict()
                stage_reports["turing_kv"] = report_dict
                s1_status, s1_reason, s1_sha = "OK", "ok", canonical_sha256(report_dict)
        except Exception as exc:
            peer_statuses["turing_kv"] = str(PeerStatus.REJECTED)
            s1_status, s1_reason, s1_sha = "FAIL_CLOSED", _classify_exception_code(exc), None

    link1 = _stage_chain_link(
        previous,
        stage="turing_kv",
        capability_id=TURING_KV_CAPABILITY_ID,
        status=s1_status,
        peer_status=peer_statuses["turing_kv"],
        source=sources["turing_kv"],
        reason=s1_reason,
        output_sha256=s1_sha,
    )
    previous = link1["chain_sha256"]
    stage_chain.append(link1)

    # --- Stage 2: Fabric MAGKV02 wire framing + Turing cross-validation ---
    fabric_summary: Magkv02FrameSummary | None = None
    s2_missing = missing_stage_reason["fabric_magkv"]
    if s2_missing is not None:
        s2_status, s2_reason, s2_sha = "FAIL_CLOSED", s2_missing, None
    elif s1_status != "OK" or turing_summary is None:
        s2_status, s2_reason, s2_sha = "BLOCKED", "blocked_by:turing_kv", None
    else:
        try:
            _validate_peer_opsec(in_fabric, "v26.fabric_magkv")
            fabric_summary = adapt_fabric_magkv02_frame(in_fabric)
            mismatches: list[str] = []
            if fabric_summary.codec != turing_summary.codec:
                mismatches.append("codec")
            if fabric_summary.bytes_per_kv_head != turing_summary.bytes_per_kv_head:
                mismatches.append("bytes_per_kv_head")
            if fabric_summary.num_layers != turing_summary.num_layers:
                mismatches.append("num_layers")
            if fabric_summary.num_kv_heads != turing_summary.num_kv_heads:
                mismatches.append("num_kv_heads")
            if fabric_summary.head_dim != turing_summary.head_dim:
                mismatches.append("head_dim")
            if fabric_summary.seq_len > turing_summary.context_tokens:
                mismatches.append("seq_len_exceeds_planned_context")

            report_dict = fabric_summary.to_dict()
            stage_reports["fabric_magkv"] = report_dict
            if mismatches:
                s2_status = "FAIL_CLOSED"
                s2_reason = f"turing_fabric_mismatch:{','.join(mismatches)}"
                s2_sha = None
            else:
                cross_checks["turing_fabric_codec_and_geometry_match"] = True
                s2_status, s2_reason, s2_sha = "OK", "ok", canonical_sha256(report_dict)
        except Exception as exc:
            peer_statuses["fabric_magkv"] = str(PeerStatus.REJECTED)
            s2_status, s2_reason, s2_sha = "FAIL_CLOSED", _classify_exception_code(exc), None

    link2 = _stage_chain_link(
        previous,
        stage="fabric_magkv",
        capability_id=FABRIC_MAGKV_CAPABILITY_ID,
        status=s2_status,
        peer_status=peer_statuses["fabric_magkv"],
        source=sources["fabric_magkv"],
        reason=s2_reason,
        output_sha256=s2_sha,
    )
    previous = link2["chain_sha256"]
    stage_chain.append(link2)

    # --- Stage 3: Bench paired-stats byte-iso gate + codec parity cross-check ---
    bench_summary: BenchByteIsoGateSummary | None = None
    s3_missing = missing_stage_reason["bench_byte_iso"]
    if s3_missing is not None:
        s3_status, s3_reason, s3_sha = "FAIL_CLOSED", s3_missing, None
    elif s2_status != "OK" or fabric_summary is None or turing_summary is None:
        s3_status, s3_reason, s3_sha = "BLOCKED", "blocked_by:fabric_magkv", None
    else:
        try:
            _validate_peer_opsec(in_bench, "v26.bench_byte_iso")
            bench_summary = adapt_bench_byte_iso_gate(in_bench)
            report_dict = bench_summary.to_dict()
            stage_reports["bench_byte_iso"] = report_dict
            active_is_a = fabric_summary.codec == bench_summary.arm_a_name.strip().lower()
            active_is_b = fabric_summary.codec == bench_summary.arm_b_name.strip().lower()
            if not bench_summary.byte_iso_verified or bench_summary.verdict == "NOT_BYTE_ISO":
                s3_status, s3_reason, s3_sha = "FAIL_CLOSED", "bench_not_byte_iso", None
            elif abs(bench_summary.bytes_per_entry_a - float(fabric_summary.bytes_per_kv_head)) > (
                1e-9
            ):
                s3_status = "FAIL_CLOSED"
                s3_reason = "bench_bytes_per_entry_mismatch_with_kv_codec"
                s3_sha = None
            elif not (active_is_a or active_is_b):
                s3_status = "FAIL_CLOSED"
                s3_reason = "bench_arms_do_not_include_active_codec"
                s3_sha = None
            elif (active_is_a and bench_summary.verdict == "B_BETTER") or (
                active_is_b and not active_is_a and bench_summary.verdict == "A_BETTER"
            ):
                s3_status = "FAIL_CLOSED"
                s3_reason = f"bench_active_codec_regression:{bench_summary.verdict}"
                s3_sha = None
            elif bench_summary.verdict == "MIXED_TRADEOFF":
                s3_status = "FAIL_CLOSED"
                s3_reason = "bench_byte_iso_mixed_tradeoff"
                s3_sha = None
            elif bench_summary.verdict == "TIE" and (
                (active_is_a and bench_summary.ci_low > 0.0)
                or (active_is_b and bench_summary.ci_high < 0.0)
            ):
                s3_status = "FAIL_CLOSED"
                s3_reason = "bench_tie_contradicts_regressing_ci"
                s3_sha = None
            elif (active_is_a and bench_summary.ci_low > 0.0) or (
                active_is_b and bench_summary.ci_high < 0.0
            ):
                s3_status = "FAIL_CLOSED"
                s3_reason = "bench_ci_strictly_regresses_active_codec"
                s3_sha = None
            else:
                cross_checks["bench_byte_iso_matches_codec"] = True
                s3_status, s3_reason, s3_sha = "OK", "ok", canonical_sha256(report_dict)
        except Exception as exc:
            peer_statuses["bench_byte_iso"] = str(PeerStatus.REJECTED)
            s3_status, s3_reason, s3_sha = "FAIL_CLOSED", _classify_exception_code(exc), None

    link3 = _stage_chain_link(
        previous,
        stage="bench_byte_iso",
        capability_id=BENCH_BYTE_ISO_CAPABILITY_ID,
        status=s3_status,
        peer_status=peer_statuses["bench_byte_iso"],
        source=sources["bench_byte_iso"],
        reason=s3_reason,
        output_sha256=s3_sha,
    )
    previous = link3["chain_sha256"]
    stage_chain.append(link3)

    # --- Stage 4: Grid + Flight-Recorder + Thermal-Twin simulation-only safety envelope ---
    safety_envelope: UnifiedSafetyEnvelope | None = None
    s4_missing = missing_stage_reason["ups_thermal_safety"]
    if s4_missing is not None:
        s4_status, s4_reason, s4_sha = "FAIL_CLOSED", s4_missing, None
    else:
        try:
            _validate_peer_opsec(in_fr, "v26.flight_recorder_evidence")
            _validate_peer_opsec(in_grid, "v26.grid_rebalance_plan")
            _validate_peer_opsec(in_thermal, "v26.thermal_admission_plan")
            safety_envelope = join_ups_thermal_safety_envelope(
                in_fr,
                in_grid,
                in_thermal,
                now_epoch_s=resolved_now,
                max_staleness_s=float(max_staleness_s),
            )
            report_dict = safety_envelope.to_dict()
            stage_reports["ups_thermal_safety"] = report_dict
            cross_checks["safety_envelope_simulation_only_verified"] = (
                safety_envelope.simulation_only is True
                and safety_envelope.live_actuator_writes == 0
                and safety_envelope.live_clearance_granted is False
                and safety_envelope.read_only is True
            )
            if safety_envelope.decision == "ADMIT_ADVISORY_SIMULATED":
                s4_status, s4_reason = "OK", "ok"
            else:
                s4_status = "HOLD"
                s4_reason = f"safety_hold:{','.join(safety_envelope.decision_reasons)}"
            s4_sha = canonical_sha256(report_dict)
        except Exception as exc:
            peer_statuses["ups_thermal_safety"] = str(PeerStatus.REJECTED)
            s4_status, s4_reason, s4_sha = "FAIL_CLOSED", _classify_exception_code(exc), None

    link4 = _stage_chain_link(
        previous,
        stage="ups_thermal_safety",
        capability_id=UPS_THERMAL_SAFETY_CAPABILITY_ID,
        status=s4_status,
        peer_status=peer_statuses["ups_thermal_safety"],
        source=sources["ups_thermal_safety"],
        reason=s4_reason,
        output_sha256=s4_sha,
    )
    previous = link4["chain_sha256"]
    stage_chain.append(link4)

    statuses = [link["status"] for link in stage_chain]
    if any(st in {"FAIL_CLOSED", "BLOCKED"} for st in statuses):
        pipeline_status = "FAIL_CLOSED"
    elif any(st == "HOLD" for st in statuses):
        pipeline_status = "HOLD_SAFETY_ENVELOPE"
    else:
        pipeline_status = "PASS"

    degradations: list[str] = []
    for link in stage_chain:
        if link["source"] == "builtin_reference":
            degradations.append(
                f"{link['stage']}: peer absent (COULD_NOT_LOOK), synthetic reference used"
            )
        elif link["status"] != "OK":
            degradations.append(f"{link['stage']}: {link['status']} ({link['reason']})")

    output: dict[str, Any] = {
        "schema_version": V26_COMPOSITION_SCHEMA_VERSION,
        "seed": seed,
        "requested_mode": mode,
        "mode": effective_mode,
        "pipeline_status": pipeline_status,
        "safety": dict(_V26_SAFETY_BLOCK),
        "cross_checks": cross_checks,
        "stage_chain": stage_chain,
        "chain_head_sha256": previous,
        "degradations": degradations,
        "stages": stage_reports,
    }
    output["composition_sha256"] = canonical_sha256(output)
    assert_integration_opsec_clean(output, label="v26_composition_output")
    return output


__all__ = [
    "ALLOWED_BYTE_ISO_VERDICTS",
    "BENCH_BYTE_ISO_CAPABILITY_ID",
    "DEFAULT_V26_NOW_EPOCH_S",
    "V26_CAPABILITY_IDS",
    "V26_COMPOSITION_SCHEMA_VERSION",
    "V26_MODES",
    "V26_STAGE_ORDER",
    "BenchByteIsoGateSummary",
    "adapt_bench_byte_iso_gate",
    "bench_byte_iso_synthetic_fixture",
    "build_v26_reference_bundle",
    "run_v26_composition_pipeline",
]
