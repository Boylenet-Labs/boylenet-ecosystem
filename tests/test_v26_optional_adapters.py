"""Comprehensive tests for v2.6 optional capability adapters and composition pipeline.

Proves:
1. Standalone zero-sibling isolation (all sibling imports blocked via sys.meta_path).
2. Turing SM75 sub-3-bit KV codec & 32K-1M usable VRAM accounting (15,095.1 vs
   15,360.0 MiB NVML total, 2,004.0 MiB untied FP16 embeddings, bounded 1-bit
   uip_eb50/uip_cn scale metadata under AM-GM sqrt(pi/2)).
3. Fabric MAGKV02 wire-frame metadata (encodings 4/5/6, wire FP16 mu_k flags,
   Castagnoli CRC32C receipts).
4. Fail-closed read-only UPS + Grid Peukert + Thermal Twin safety envelope
   strictly enforcing simulation_only=True, live_actuator_writes==0,
   live_clearance_granted=False, and rejecting NaN/Inf/stale/duplicate/forged inputs.
5. Integrated end-to-end cross-validation, v1/v2 backward compatibility,
   zero bare asserts in src/, and OPSEC hygiene (0 private IPs, 0 personal paths,
   0 internal codenames).
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import importlib
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from boylenet_ecosystem.adapters import (
    FABRIC_MAGKV_CAPABILITY,
    FABRIC_MAGKV_CAPABILITY_ID,
    TURING_KV_CAPABILITY,
    TURING_KV_CAPABILITY_ID,
    UPS_THERMAL_SAFETY_CAPABILITY,
    UPS_THERMAL_SAFETY_CAPABILITY_ID,
    SafetyEnvelopeViolationError,
    adapt_fabric_magkv02_frame,
    adapt_turing_kv_summary,
    adapt_ups_thermal_safety_bundle,
    consume_optional_fabric_magkv02,
    consume_optional_turing_kv,
    consume_optional_ups_thermal_safety,
    crc32c_u32,
    fabric_magkv02_synthetic_fixture,
    join_tagged_safety_feeds,
    join_ups_thermal_safety_envelope,
    turing_kv_synthetic_fixture,
    ups_thermal_synthetic_fixtures,
)
from boylenet_ecosystem.adapters.turing_kv_adapter import (
    AMGM_NORM_RATIO_BOUND,
    LLAMA3_8B_HIDDEN_SIZE,
    LLAMA3_8B_VOCAB_SIZE,
    TESLA_T4_NVML_TOTAL_VRAM_MIB,
    TESLA_T4_USABLE_VRAM_MIB,
    UNTIED_FP16_EMBEDDINGS_MIB,
    expected_sub3bit_bytes_per_kv_head,
    expected_untied_fp16_embeddings_mib,
)
from boylenet_ecosystem.cli import main as cli_main
from boylenet_ecosystem.contracts import (
    CapabilityManifest,
    ContractValidationError,
    SafetyViolationError,
    SideEffectFlags,
    validate_capability,
    validate_receipt,
)
from boylenet_ecosystem.discovery import PeerStatus
from boylenet_ecosystem.integration_contracts import integration_opsec_findings
from boylenet_ecosystem.integration_pipeline import (
    run_integration_pipeline,
    run_v26_composition_pipeline,
)
from boylenet_ecosystem.opsec import OpsecViolationError
from boylenet_ecosystem.pipeline import run_demo_pipeline
from boylenet_ecosystem.schemas import load_capability_schema, load_receipt_schema
from boylenet_ecosystem.strict_json import strict_dumps, strict_loads
from boylenet_ecosystem.v26_pipeline import (
    DEFAULT_V26_NOW_EPOCH_S,
    V26_COMPOSITION_SCHEMA_VERSION,
    adapt_bench_byte_iso_gate,
    bench_byte_iso_synthetic_fixture,
    build_v26_reference_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "boylenet_ecosystem"

ALL_SIBLING_ROOTS = frozenset(
    {
        "atlas",
        "grid",
        "boylenet_bench",
        "fabric",
        "triad",
        "multipath",
        "turing",
        "boylenet_multipath",
        "boylenet_turing",
        "boylenet_observatory_pub",
        "bulk_downloader",
        "bd_flight_recorder",
        "flight_recorder",
        "qbm_thermal_twin",
        "thermal_digital_twin",
    }
)


def _j(*parts: str) -> str:
    """Assemble test probe strings from fragments so literals stay clean."""
    return "".join(parts)


def _run_bundle(
    bundle: dict[str, Any],
    *,
    mode: str = "integrated",
    now_epoch_s: float = DEFAULT_V26_NOW_EPOCH_S,
) -> dict[str, Any]:
    return run_v26_composition_pipeline(
        mode=mode,
        now_epoch_s=now_epoch_s,
        turing_kv=bundle.get("turing_kv"),
        fabric_magkv=bundle.get("fabric_magkv"),
        bench_byte_iso=bundle.get("bench_byte_iso"),
        flight_recorder_evidence=bundle.get("flight_recorder_evidence"),
        grid_rebalance_plan=bundle.get("grid_rebalance_plan"),
        thermal_admission_plan=bundle.get("thermal_admission_plan"),
    )


class _StrictSiblingBlocker:
    """Block all sibling repository imports to prove standalone isolation."""

    def __init__(self) -> None:
        self.blocked: list[str] = []

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        root = fullname.split(".", 1)[0]
        if root in ALL_SIBLING_ROOTS:
            self.blocked.append(fullname)
            raise ModuleNotFoundError(f"blocked sibling import: {fullname}", name=fullname)
        return None


# ------------------------------------------------------------ standalone isolation & capabilities


def test_v26_standalone_zero_sibling_isolation_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """All v2.6 adapters, composition pipeline, and CLI run cleanly with siblings blocked."""
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))

    saved_modules = {
        mod_name: mod
        for mod_name, mod in sys.modules.items()
        if mod_name == "boylenet_ecosystem" or mod_name.startswith("boylenet_ecosystem.")
    }
    blocker = _StrictSiblingBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        for mod_name in list(sys.modules):
            if mod_name == "boylenet_ecosystem" or mod_name.startswith("boylenet_ecosystem."):
                del sys.modules[mod_name]

        for mod_name in (
            "boylenet_ecosystem",
            "boylenet_ecosystem.adapters",
            "boylenet_ecosystem.adapters.turing_kv_adapter",
            "boylenet_ecosystem.adapters.fabric_magkv_adapter",
            "boylenet_ecosystem.adapters.ups_thermal_safety_adapter",
            "boylenet_ecosystem.v26_pipeline",
            "boylenet_ecosystem.integration_pipeline",
            "boylenet_ecosystem.cli",
        ):
            importlib.import_module(mod_name)

        from boylenet_ecosystem.adapters import (
            consume_optional_fabric_magkv02 as opt_fabric,
        )
        from boylenet_ecosystem.adapters import (
            consume_optional_turing_kv as opt_turing,
        )
        from boylenet_ecosystem.adapters import (
            consume_optional_ups_thermal_safety as opt_safety,
        )
        from boylenet_ecosystem.cli import main as isolated_cli
        from boylenet_ecosystem.discovery import PeerStatus as IsoPeerStatus
        from boylenet_ecosystem.v26_pipeline import (
            DEFAULT_V26_NOW_EPOCH_S as ISO_NOW,
        )
        from boylenet_ecosystem.v26_pipeline import (
            build_v26_reference_bundle as iso_bundle,
        )
        from boylenet_ecosystem.v26_pipeline import (
            run_v26_composition_pipeline as iso_run,
        )

        # Clean degradation when every sibling peer is absent
        t_abs = opt_turing(None)
        assert t_abs.peer_status == IsoPeerStatus.COULD_NOT_LOOK
        assert t_abs.available is False
        assert t_abs.summary is None

        f_abs = opt_fabric(None)
        assert f_abs.peer_status == IsoPeerStatus.COULD_NOT_LOOK
        assert f_abs.available is False
        assert f_abs.summary is None

        s_abs = opt_safety(None, None, None, now_epoch_s=ISO_NOW)
        assert s_abs.peer_status == IsoPeerStatus.COULD_NOT_LOOK
        assert s_abs.available is False
        assert s_abs.envelope is None

        # Standalone composition is deterministic and uses built-in references cleanly
        run1 = iso_run(mode="standalone", now_epoch_s=ISO_NOW)
        run2 = iso_run(mode="auto", now_epoch_s=ISO_NOW)
        assert run1["pipeline_status"] == "PASS"
        assert run1["mode"] == "standalone"
        assert run2["pipeline_status"] == "PASS"
        assert run2["mode"] == "standalone"
        assert run1["stages"] == run2["stages"]
        assert all(link["peer_status"] == "COULD_NOT_LOOK" for link in run1["stage_chain"])
        assert all(link["source"] == "builtin_reference" for link in run1["stage_chain"])
        assert all(run1["cross_checks"].values())
        assert run1["safety"] == {
            "simulation_only": True,
            "live_actuator_writes": 0,
            "live_clearance_granted": False,
            "speculative_credit_w": 0.0,
            "live_side_effects": False,
            "read_only": True,
        }

        # CLI standalone + CLI integrated via --payload-dir + CLI validate kinds
        assert isolated_cli(["v26-compose", "--mode", "standalone", "--json"]) == 0
        cli_standalone = strict_loads(capsys.readouterr().out)
        assert cli_standalone["pipeline_status"] == "PASS"
        assert cli_standalone["mode"] == "standalone"

        pdir = tmp_path / "v26_peers"
        pdir.mkdir()
        for name, doc in iso_bundle(now_epoch_s=ISO_NOW).items():
            (pdir / f"{name}.json").write_text(strict_dumps(doc), encoding="utf-8")

        assert (
            isolated_cli(
                [
                    "v26-compose",
                    "--mode",
                    "integrated",
                    "--payload-dir",
                    str(pdir),
                    "--now-epoch-s",
                    str(ISO_NOW),
                    "--json",
                ]
            )
            == 0
        )
        cli_integrated = strict_loads(capsys.readouterr().out)
        assert cli_integrated["pipeline_status"] == "PASS"
        assert cli_integrated["mode"] == "integrated"
        assert all(link["peer_status"] == "DISCOVERED" for link in cli_integrated["stage_chain"])

        # Without --now-epoch-s, integrated mode enforces real UTC freshness (old ISO_NOW fails!)
        assert (
            isolated_cli(
                ["v26-compose", "--mode", "integrated", "--payload-dir", str(pdir), "--json"]
            )
            == 1
        )
        cli_stale = strict_loads(capsys.readouterr().out)
        assert cli_stale["pipeline_status"] == "FAIL_CLOSED"
        assert cli_stale["stage_chain"][3]["reason"] == "safety_envelope_violation"

        assert (
            isolated_cli(["validate", str(pdir / "turing_kv.json"), "--kind", "turing-kv"]) == 0
        )
        assert strict_loads(capsys.readouterr().out)["codec"] == "k3v2"

        assert (
            isolated_cli(
                ["validate", str(pdir / "fabric_magkv.json"), "--kind", "fabric-magkv02"]
            )
            == 0
        )
        assert strict_loads(capsys.readouterr().out)["encoding_id"] == 4

        assert (
            isolated_cli(
                ["validate", str(pdir / "bench_byte_iso.json"), "--kind", "bench-byte-iso"]
            )
            == 0
        )
        assert strict_loads(capsys.readouterr().out)["byte_iso_verified"] is True

        assert blocker.blocked == []
    finally:
        sys.meta_path.remove(blocker)
        for mod_name in list(sys.modules):
            if mod_name == "boylenet_ecosystem" or mod_name.startswith("boylenet_ecosystem."):
                del sys.modules[mod_name]
        sys.modules.update(saved_modules)


def test_v26_capabilities_and_receipts_match_bundled_draft_2020_12_schemas() -> None:
    cap_validator = jsonschema.Draft202012Validator(load_capability_schema())
    rec_validator = jsonschema.Draft202012Validator(load_receipt_schema())

    for cap in (TURING_KV_CAPABILITY, FABRIC_MAGKV_CAPABILITY, UPS_THERMAL_SAFETY_CAPABILITY):
        validated = validate_capability(cap)
        cap_validator.validate(validated.to_dict())

    assert TURING_KV_CAPABILITY_ID in TURING_KV_CAPABILITY.produces_schemas
    assert FABRIC_MAGKV_CAPABILITY_ID in FABRIC_MAGKV_CAPABILITY.produces_schemas
    assert UPS_THERMAL_SAFETY_CAPABILITY_ID in UPS_THERMAL_SAFETY_CAPABILITY.produces_schemas
    assert UPS_THERMAL_SAFETY_CAPABILITY.execution_mode == "simulation_only"

    # boylenet-ups-thermal-safety must never accept non-simulation_only mode or side effects
    for bad_mode in ("offline_analysis", "live_optional"):
        with pytest.raises(SafetyViolationError):
            validate_capability(
                CapabilityManifest(
                    project_id="boylenet-ups-thermal-safety",
                    version="2.6.0",
                    role="power_admission",
                    execution_mode=bad_mode,
                    side_effects=SideEffectFlags(),
                )
            )
    with pytest.raises(SafetyViolationError):
        validate_capability(
            CapabilityManifest(
                project_id="boylenet-ups-thermal-safety",
                version="2.6.0",
                role="power_admission",
                execution_mode="simulation_only",
                side_effects=SideEffectFlags(live_hardware_mutation=True),
            )
        )

    t_summary = adapt_turing_kv_summary(turing_kv_synthetic_fixture())
    f_summary = adapt_fabric_magkv02_frame(fabric_magkv02_synthetic_fixture())
    b_summary = adapt_bench_byte_iso_gate(bench_byte_iso_synthetic_fixture())
    fr, grid, thermal = ups_thermal_synthetic_fixtures()
    s_env = join_ups_thermal_safety_envelope(
        fr, grid, thermal, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
    )
    assert s_env.receipt is not None

    for receipt in (t_summary.receipt, f_summary.receipt, b_summary.receipt, s_env.receipt):
        validate_receipt(receipt)
        rec_validator.validate(receipt.to_dict())


# ------------------------------------------------------------ Turing SM75 KV codec adapter


@pytest.mark.parametrize(
    ("codec", "expected_bpkv"),
    [("k3v2", 84), ("k2v3", 84), ("k2v2", 68)],
)
def test_turing_kv_sub3bit_codecs_and_scale_modes(codec: str, expected_bpkv: int) -> None:
    assert expected_sub3bit_bytes_per_kv_head(codec, 128) == expected_bpkv
    for scale_mode in ("uip_eb50", "uip_cn"):
        fixture = turing_kv_synthetic_fixture(
            codec=codec, context_tokens=131_072, scale_mode=scale_mode
        )
        summary = adapt_turing_kv_summary(strict_dumps(fixture))
        assert summary.codec == codec
        assert summary.bytes_per_kv_head == expected_bpkv
        assert summary.usable_vram_mib == TESLA_T4_USABLE_VRAM_MIB
        assert summary.nvml_total_vram_mib == TESLA_T4_NVML_TOTAL_VRAM_MIB
        assert summary.untied_fp16_embeddings_mib == UNTIED_FP16_EMBEDDINGS_MIB
        assert summary.fits_usable_vram is True
        assert summary.one_bit_scale is not None
        assert summary.one_bit_scale.mode == scale_mode
        assert summary.one_bit_scale.norm_ratio <= AMGM_NORM_RATIO_BOUND


def test_turing_kv_usable_vs_nvml_total_and_untied_embeddings_boundary() -> None:
    """512K k2v2 with 2,004 MiB untied FP16 embeddings = 15,336 MiB: >15,095.1 usable, <15,360."""
    boundary = turing_kv_synthetic_fixture(
        codec="k2v2", context_tokens=524_288, embeddings_untied_fp16=True
    )
    # 3604 + 2004 + 1024 + (524288 * 32 * 8 * 68 / 1048576 = 8704) = 15336 MiB
    assert boundary["total_resident_mib"] == pytest.approx(15_336.0)
    assert boundary["total_resident_mib"] < TESLA_T4_NVML_TOTAL_VRAM_MIB
    assert boundary["total_resident_mib"] > TESLA_T4_USABLE_VRAM_MIB
    assert boundary["fits_usable_vram"] is False

    summary = adapt_turing_kv_summary(boundary)
    assert summary.fits_usable_vram is False
    assert summary.headroom_usable_mib < 0.0

    # Forged fits_usable_vram=True (pretending NVML total 15,360 MiB is usable) fails closed!
    forged = copy.deepcopy(boundary)
    forged["fits_usable_vram"] = True
    with pytest.raises(ContractValidationError, match="fits_usable_vram"):
        adapt_turing_kv_summary(forged)

    # Quantized/offloaded embeddings (0 MiB untied) makes 512K k2v2 fit comfortably in 15,095.1 MiB
    offloaded = turing_kv_synthetic_fixture(
        codec="k2v2", context_tokens=524_288, embeddings_untied_fp16=False
    )
    summary_off = adapt_turing_kv_summary(offloaded)
    assert summary_off.fits_usable_vram is True
    assert summary_off.untied_fp16_embeddings_mib == 0.0

    # Full 1M (1,048,576) context on compact GQA geometry with optional one_bit_scale=None
    one_m = {
        "schema_version": TURING_KV_CAPABILITY_ID,
        "workload_id": "turing-kv-k2v2-1m",
        "model_id": "compact-gqa-ref",
        "codec": "k2v2",
        "head_dim": 128,
        "num_layers": 16,
        "num_kv_heads": 4,
        "context_tokens": 1_048_576,
        "usable_vram_mib": TESLA_T4_USABLE_VRAM_MIB,
        "nvml_total_vram_mib": TESLA_T4_NVML_TOTAL_VRAM_MIB,
        "weights_non_embed_mib": 1_800.0,
        "embeddings_untied_fp16": True,
        "untied_fp16_embeddings_mib": UNTIED_FP16_EMBEDDINGS_MIB,
        "runtime_overhead_mib": 512.0,
        "one_bit_scale": None,
        "synthetic": True,
    }
    summary_1m = adapt_turing_kv_summary(one_m)
    assert summary_1m.context_tokens == 1_048_576
    assert summary_1m.kv_cache_mib == pytest.approx(4_352.0)
    assert summary_1m.fits_usable_vram is True
    assert summary_1m.one_bit_scale is None


def test_turing_kv_fail_closed_matrix() -> None:
    base = turing_kv_synthetic_fixture(codec="k3v2", context_tokens=262_144, scale_mode="uip_eb50")

    # 1-ULP overshoot above AM-GM sqrt(pi/2) bound rejected!
    overshoot = copy.deepcopy(base)
    overshoot["one_bit_scale"]["norm_ratio"] = math.nextafter(AMGM_NORM_RATIO_BOUND, math.inf)
    with pytest.raises(ContractValidationError, match="AM-GM bound"):
        adapt_turing_kv_summary(overshoot)

    # uip_cn norm_ratio > 1.0 rejected
    bad_cn = copy.deepcopy(base)
    bad_cn["one_bit_scale"]["mode"] = "uip_cn"
    bad_cn["one_bit_scale"]["norm_ratio"] = 1.05
    with pytest.raises(ContractValidationError, match="uip_cn"):
        adapt_turing_kv_summary(bad_cn)

    # usable_vram_mib > nvml_total_vram_mib rejected
    bad_vram = copy.deepcopy(base)
    bad_vram["usable_vram_mib"] = 16_000.0
    with pytest.raises(ContractValidationError, match="usable_vram_mib"):
        adapt_turing_kv_summary(bad_vram)

    # embeddings_untied_fp16=True with 0 MiB rejected
    missing_embed = copy.deepcopy(base)
    missing_embed["untied_fp16_embeddings_mib"] = 0.0
    with pytest.raises(ContractValidationError, match="untied_fp16_embeddings_mib"):
        adapt_turing_kv_summary(missing_embed)

    # Context outside 32K..1M rejected
    for bad_ctx in (16_384, 2_097_152, True, -1):
        bad_c = copy.deepcopy(base)
        bad_c["context_tokens"] = bad_ctx
        with pytest.raises(ContractValidationError):
            adapt_turing_kv_summary(bad_c)

    # Non-finite values rejected
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        bad_n = copy.deepcopy(base)
        bad_n["weights_non_embed_mib"] = bad_num
        with pytest.raises(ContractValidationError):
            adapt_turing_kv_summary(bad_n)

    # Optional consumer rejects bad peer without fabricating synthetic data
    outcome = consume_optional_turing_kv(overshoot)
    assert outcome.peer_status == PeerStatus.REJECTED
    assert outcome.available is False
    assert outcome.summary is None


# ------------------------------------------------------------ Fabric MAGKV02 adapter


def test_fabric_crc32c_rfc3720_vector_and_sub3bit_encodings() -> None:
    assert crc32c_u32(b"123456789") == 0xE3069283

    for enc_id, expected_codec, expected_bpkv in (
        (4, "k3v2", 84),
        (5, "k2v3", 84),
        (6, "k2v2", 68),
    ):
        for mu_k_flag in (True, False):
            fixture = fabric_magkv02_synthetic_fixture(
                encoding_id=enc_id, mu_k_wire_fp16=mu_k_flag, seq_len=32_768
            )
            summary = adapt_fabric_magkv02_frame(strict_dumps(fixture))
            assert summary.encoding_id == enc_id
            assert summary.codec == expected_codec
            assert summary.bytes_per_kv_head == expected_bpkv
            assert summary.mu_k_wire_fp16 is mu_k_flag
            assert summary.mu_k_slab_bytes == (65_536 if mu_k_flag else 0)
            assert summary.crc32c_receipt.verified is True

    # Async SHA-256 mode accepted when flags and digest match
    async_frame = fabric_magkv02_synthetic_fixture(encoding_id=4, mu_k_wire_fp16=True)
    async_frame["magic"] = "MAGKV02\x00"
    async_frame["flags"] = 2
    async_frame["crc32c_receipt"]["checksum_mode"] = "crc32c_async_sha256"
    async_frame["crc32c_receipt"]["async_digest_algo"] = "sha256"
    async_frame["crc32c_receipt"]["async_digest_hex"] = "a" * 64
    parsed_async = adapt_fabric_magkv02_frame(async_frame)
    assert parsed_async.magic == "MAGKV02\\0"
    assert parsed_async.crc32c_receipt.async_digest_algo == "sha256"


def test_fabric_magkv02_fail_closed_matrix() -> None:
    base = fabric_magkv02_synthetic_fixture(encoding_id=4, mu_k_wire_fp16=True)

    # MAGKV01 rejected for sub-3-bit encodings
    v1_magic = copy.deepcopy(base)
    v1_magic["magic"] = "MAGKV01\\0"
    with pytest.raises(ContractValidationError, match="MAGKV02"):
        adapt_fabric_magkv02_frame(v1_magic)

    # Encoding outside {4, 5, 6} rejected
    for bad_enc in (0, 1, 2, 3, 7, True, "4"):
        bad_e = copy.deepcopy(base)
        bad_e["encoding_id"] = bad_enc
        with pytest.raises(ContractValidationError):
            adapt_fabric_magkv02_frame(bad_e)

    # Reserved flag bits and sub-3-bit fp16_k_layers bits rejected
    bad_flags = copy.deepcopy(base)
    bad_flags["flags"] = 1 | (1 << 10)
    with pytest.raises(ContractValidationError, match="reserved flag"):
        adapt_fabric_magkv02_frame(bad_flags)

    bad_fp16_layers = copy.deepcopy(base)
    bad_fp16_layers["flags"] = 1 | (2 << 2)
    with pytest.raises(ContractValidationError, match="fp16_k_layers"):
        adapt_fabric_magkv02_frame(bad_fp16_layers)

    # ChecksumMode.NONE rejected
    none_crc = copy.deepcopy(base)
    none_crc["flags"] = 0
    none_crc["crc32c_receipt"]["checksum_mode"] = "none"
    with pytest.raises(ContractValidationError):
        adapt_fabric_magkv02_frame(none_crc)

    # CRC32C mismatch or verified=False rejected
    crc_mismatch = copy.deepcopy(base)
    crc_mismatch["crc32c_receipt"]["computed_crc32c"] = "00000000"
    with pytest.raises(ContractValidationError, match="CRC32C mismatch"):
        adapt_fabric_magkv02_frame(crc_mismatch)

    crc_unverified = copy.deepcopy(base)
    crc_unverified["crc32c_receipt"]["verified"] = False
    with pytest.raises(ContractValidationError, match="verified=True"):
        adapt_fabric_magkv02_frame(crc_unverified)

    # mu_k slab mismatch rejected
    bad_muk = copy.deepcopy(base)
    bad_muk["mu_k_slab_bytes"] = 0
    with pytest.raises(ContractValidationError, match="mu_k_slab_bytes"):
        adapt_fabric_magkv02_frame(bad_muk)

    # Unaligned frame_bytes rejected
    bad_align = copy.deepcopy(base)
    bad_align["frame_bytes"] += 1
    with pytest.raises(ContractValidationError, match="aligned"):
        adapt_fabric_magkv02_frame(bad_align)

    # Optional consumer degrades cleanly on None and fails closed on corrupt input
    assert consume_optional_fabric_magkv02(None).peer_status == PeerStatus.COULD_NOT_LOOK
    bad_out = consume_optional_fabric_magkv02(crc_mismatch)
    assert bad_out.peer_status == PeerStatus.REJECTED
    assert bad_out.available is False


# ------------------------------------------------------------ UPS + Grid + Thermal safety adapter


def test_ups_thermal_safety_envelope_admit_and_hold_paths() -> None:
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=DEFAULT_V26_NOW_EPOCH_S)
    env = join_ups_thermal_safety_envelope(
        fr, grid, thermal, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
    )
    assert env.decision == "ADMIT_ADVISORY_SIMULATED"
    assert env.simulation_only is True
    assert env.live_actuator_writes == 0
    assert env.live_clearance_granted is False
    assert env.speculative_credit_w == 0.0
    assert env.read_only is True
    assert env.receipt is not None
    assert env.receipt.execution_mode == "simulation_only"
    assert all(p.meter_source == "wall_ups" for p in env.receipt.power_provenance)
    assert all(p.includes_wall_overhead is True for p in env.receipt.power_provenance)

    # Bundle adapter works identically
    bundle = {
        "schema_version": UPS_THERMAL_SAFETY_CAPABILITY_ID,
        "workload_id": "bundle-sim",
        "simulation_only": True,
        "live_actuator_writes": 0,
        "live_clearance_granted": False,
        "speculative_credit_w": 0.0,
        "read_only": True,
        "now_epoch_s": DEFAULT_V26_NOW_EPOCH_S,
        "flight_recorder_evidence": fr,
        "grid_rebalance_plan": grid,
        "thermal_admission_plan": thermal,
        "synthetic": True,
    }
    env_bundle = adapt_ups_thermal_safety_bundle(strict_dumps(bundle))
    assert env_bundle.decision == "ADMIT_ADVISORY_SIMULATED"

    # Tagged feed join works cleanly
    env_tagged = join_tagged_safety_feeds(
        [
            {"feed_role": "flight_recorder_evidence", "payload": fr},
            {"feed_role": "grid_rebalance_plan", "payload": grid},
            {"feed_role": "thermal_admission_plan", "payload": thermal},
        ],
        now_epoch_s=DEFAULT_V26_NOW_EPOCH_S,
    )
    assert env_tagged.decision == "ADMIT_ADVISORY_SIMULATED"

    # Active runtime cliff -> HOLD_ADVISORY_SIMULATED (still simulation_only, never PASS)
    fr_cliff = copy.deepcopy(fr)
    fr_cliff["anomalies"].append(
        {
            "anomaly_id": "anom-cliff-01",
            "code": "UPS_RUNTIME_CLIFF",
            "severity": "critical",
            "target": "ups-bank-b",
            "offset_s": 130,
        }
    )
    env_hold = join_ups_thermal_safety_envelope(
        fr_cliff, grid, thermal, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
    )
    assert env_hold.decision == "HOLD_ADVISORY_SIMULATED"
    assert "ups_runtime_cliff_detected" in env_hold.decision_reasons
    assert env_hold.simulation_only is True
    assert env_hold.live_actuator_writes == 0
    assert env_hold.live_clearance_granted is False

    # Low-battery (OB LB) bank status or critical power-thermal couple -> HOLD_ADVISORY_SIMULATED
    fr_lb = copy.deepcopy(fr)
    fr_lb["ups_banks"][0]["status"] = "OB LB"
    fr_lb["anomalies"].append(
        {
            "anomaly_id": "anom-couple-01",
            "code": "CROSS_DOMAIN_POWER_THERMAL_COUPLE",
            "severity": "high",
            "target": "node-01",
            "offset_s": 140,
        }
    )
    env_lb = join_ups_thermal_safety_envelope(
        fr_lb, grid, thermal, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
    )
    assert env_lb.decision == "HOLD_ADVISORY_SIMULATED"
    assert "ups_runtime_cliff_detected" in env_lb.decision_reasons
    assert "cross_domain_power_thermal_couple" in env_lb.decision_reasons

    # Unknown UPS in move target fails closed
    bad_move = copy.deepcopy(grid)
    bad_move["moves"][0]["to_ups_id"] = "ups-ghost"
    with pytest.raises(SafetyEnvelopeViolationError, match="unknown UPS"):
        join_ups_thermal_safety_envelope(fr, bad_move, thermal, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S)


@pytest.mark.parametrize(
    ("target_feed", "field", "bad_value"),
    [
        ("grid", "simulation_only", False),
        ("grid", "simulation_only", None),
        ("grid", "simulation_only", 1),
        ("grid", "live_actuator_writes", 1),
        ("grid", "live_actuator_writes", -1),
        ("grid", "live_actuator_writes", True),
        ("grid", "live_actuator_writes", False),
        ("grid", "live_clearance_granted", True),
        ("grid", "live_clearance_granted", 0),
        ("grid", "speculative_credit_w", 10.0),
        ("grid", "speculative_credit_w", -0.0),
        ("thermal", "simulation_only", False),
        ("thermal", "live_actuator_writes", 1),
        ("thermal", "live_clearance_granted", True),
        ("thermal", "die_ceiling_c", 85.1),
        ("fr", "simulation_only", False),
        ("fr", "live_actuator_writes", 1),
        ("fr", "live_clearance_granted", True),
    ],
)
def test_ups_thermal_safety_rejects_forged_boundary_fields(
    target_feed: str, field: str, bad_value: Any
) -> None:
    """Every forged simulation_only / actuator_writes / clearance / ceiling fails closed."""
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=DEFAULT_V26_NOW_EPOCH_S)
    feeds = {"fr": fr, "grid": grid, "thermal": thermal}
    feeds[target_feed][field] = bad_value
    with pytest.raises(SafetyEnvelopeViolationError):
        join_ups_thermal_safety_envelope(
            feeds["fr"], feeds["grid"], feeds["thermal"], now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
        )

    # Also rejected via dataclasses.replace() on an existing valid envelope!
    valid_fr, valid_grid, valid_thermal = ups_thermal_synthetic_fixtures(
        now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
    )
    env = join_ups_thermal_safety_envelope(
        valid_fr, valid_grid, valid_thermal, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
    )
    with pytest.raises(SafetyEnvelopeViolationError):
        dataclasses.replace(env, simulation_only=False)
    with pytest.raises(SafetyEnvelopeViolationError):
        dataclasses.replace(env, live_actuator_writes=1)
    with pytest.raises(SafetyEnvelopeViolationError):
        dataclasses.replace(env, live_actuator_writes=False)
    with pytest.raises(SafetyEnvelopeViolationError):
        dataclasses.replace(env, live_clearance_granted=True)
    with pytest.raises(SafetyEnvelopeViolationError):
        dataclasses.replace(env, speculative_credit_w=5.0)
    with pytest.raises(SafetyEnvelopeViolationError):
        dataclasses.replace(env, read_only=False)
    with pytest.raises(SafetyEnvelopeViolationError):
        dataclasses.replace(env, thermal_die_ceiling_c=86.0)


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
def test_ups_thermal_safety_rejects_nan_and_inf_everywhere(bad_num: float) -> None:
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=DEFAULT_V26_NOW_EPOCH_S)

    fr_bad = copy.deepcopy(fr)
    fr_bad["ups_banks"][0]["realpower_w"] = bad_num
    with pytest.raises(SafetyEnvelopeViolationError):
        join_ups_thermal_safety_envelope(
            fr_bad, grid, thermal, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
        )

    grid_bad = copy.deepcopy(grid)
    grid_bad["ups_projections"][0]["peukert_runtime_after_s"] = bad_num
    with pytest.raises(SafetyEnvelopeViolationError):
        join_ups_thermal_safety_envelope(
            fr, grid_bad, thermal, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
        )

    thermal_bad = copy.deepcopy(thermal)
    thermal_bad["host_decisions"][0]["predicted_peak_die_c"] = bad_num
    with pytest.raises(SafetyEnvelopeViolationError):
        join_ups_thermal_safety_envelope(
            fr, grid, thermal_bad, now_epoch_s=DEFAULT_V26_NOW_EPOCH_S
        )


def test_ups_thermal_safety_rejects_stale_future_duplicate_and_forged_feasibility() -> None:
    now = DEFAULT_V26_NOW_EPOCH_S
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=now)

    # 1. Stale feed (> max_staleness_s = 120s)
    stale_fr = copy.deepcopy(fr)
    stale_fr["captured_epoch_s"] = now - 121.0
    with pytest.raises(SafetyEnvelopeViolationError, match="stale telemetry"):
        join_ups_thermal_safety_envelope(stale_fr, grid, thermal, now_epoch_s=now)

    # 2. Stale per-host sample_age_s
    stale_host = copy.deepcopy(thermal)
    stale_host["host_decisions"][0]["sample_age_s"] = 180.0
    with pytest.raises(SafetyEnvelopeViolationError, match="stale sample"):
        join_ups_thermal_safety_envelope(fr, grid, stale_host, now_epoch_s=now)

    # 3. Future-skewed telemetry (> 30s)
    future_grid = copy.deepcopy(grid)
    future_grid["captured_epoch_s"] = now + 60.0
    with pytest.raises(SafetyEnvelopeViolationError, match="future-skewed"):
        join_ups_thermal_safety_envelope(fr, future_grid, thermal, now_epoch_s=now)

    # 4. Duplicate feeds (tagged feed list, duplicate ups_id, duplicate host_id, duplicate JSON key)
    with pytest.raises(SafetyEnvelopeViolationError, match="duplicate safety feed"):
        join_tagged_safety_feeds(
            [
                {"feed_role": "flight_recorder_evidence", "payload": fr},
                {"feed_role": "grid_rebalance_plan", "payload": grid},
                {"feed_role": "grid_rebalance_plan", "payload": grid},
                {"feed_role": "thermal_admission_plan", "payload": thermal},
            ],
            now_epoch_s=now,
        )

    dup_ups = copy.deepcopy(fr)
    dup_ups["ups_banks"].append(copy.deepcopy(dup_ups["ups_banks"][0]))
    with pytest.raises(SafetyEnvelopeViolationError, match="duplicate ups_id"):
        join_ups_thermal_safety_envelope(dup_ups, grid, thermal, now_epoch_s=now)

    dup_host = copy.deepcopy(thermal)
    dup_host["host_decisions"].append(copy.deepcopy(dup_host["host_decisions"][0]))
    with pytest.raises(SafetyEnvelopeViolationError, match="duplicate host_id"):
        join_ups_thermal_safety_envelope(fr, grid, dup_host, now_epoch_s=now)

    dup_json = '{"simulation_only": true, "simulation_only": true}'
    with pytest.raises(SafetyEnvelopeViolationError, match="strict JSON"):
        join_ups_thermal_safety_envelope(dup_json, grid, thermal, now_epoch_s=now)

    # 5. Forged feasible=True violating Peukert runtime floor
    forged_peukert = copy.deepcopy(grid)
    forged_peukert["ups_projections"][0]["peukert_runtime_after_s"] = 100.0
    with pytest.raises(SafetyEnvelopeViolationError, match="forged feasible=True"):
        join_ups_thermal_safety_envelope(fr, forged_peukert, thermal, now_epoch_s=now)

    # 6. Forged ADMIT above die ceiling
    forged_admit = copy.deepcopy(thermal)
    forged_admit["host_decisions"][0]["predicted_peak_die_c"] = 86.0
    forged_admit["host_decisions"][0]["headroom_c"] = -1.0
    with pytest.raises(SafetyEnvelopeViolationError, match="forged ADMIT"):
        join_ups_thermal_safety_envelope(fr, grid, forged_admit, now_epoch_s=now)

    # 7. Partial optional safety feeds fail closed (never silently ignore missing safety feed!)
    partial_out = consume_optional_ups_thermal_safety(fr, grid, None, now_epoch_s=now)
    assert partial_out.peer_status == PeerStatus.REJECTED
    assert partial_out.available is False
    assert "incomplete_safety_feeds" in partial_out.reason


# ------------------------------------------------------------ Integrated composition & v1/v2 compat


def test_v26_integrated_composition_and_cross_validation_gates() -> None:
    now = DEFAULT_V26_NOW_EPOCH_S
    bundle = build_v26_reference_bundle(now_epoch_s=now)

    # 1. Full integrated run PASS
    ok = _run_bundle(bundle, mode="integrated", now_epoch_s=now)
    assert ok["schema_version"] == V26_COMPOSITION_SCHEMA_VERSION
    assert ok["pipeline_status"] == "PASS"
    assert ok["mode"] == "integrated"
    assert all(ok["cross_checks"].values())
    assert all(link["status"] == "OK" for link in ok["stage_chain"])
    assert all(link["peer_status"] == "DISCOVERED" for link in ok["stage_chain"])

    # 2. Missing peer in integrated mode -> FAIL_CLOSED (never falls back to synthetic!)
    missing_one: dict[str, Any] = dict(bundle)
    missing_one["fabric_magkv"] = None
    res_missing = _run_bundle(missing_one, mode="integrated", now_epoch_s=now)
    assert res_missing["pipeline_status"] == "FAIL_CLOSED"
    chain_map = {link["stage"]: link for link in res_missing["stage_chain"]}
    assert chain_map["fabric_magkv"]["status"] == "FAIL_CLOSED"
    assert chain_map["fabric_magkv"]["source"] == "none"

    # 3. Cross-validation: Turing k3v2 vs Fabric encoding 5 (k2v3) mismatch -> FAIL_CLOSED
    codec_mismatch = copy.deepcopy(bundle)
    codec_mismatch["fabric_magkv"] = fabric_magkv02_synthetic_fixture(encoding_id=5)
    res_codec = _run_bundle(codec_mismatch, mode="integrated", now_epoch_s=now)
    assert res_codec["pipeline_status"] == "FAIL_CLOSED"
    c_map = {link["stage"]: link for link in res_codec["stage_chain"]}
    assert c_map["fabric_magkv"]["reason"] == "turing_fabric_mismatch:codec"
    assert c_map["bench_byte_iso"]["status"] == "BLOCKED"

    # 4. Cross-validation: Bench NOT_BYTE_ISO (84 vs 68 B/kv) -> FAIL_CLOSED
    not_iso = copy.deepcopy(bundle)
    not_iso["bench_byte_iso"]["bytes_per_entry_b"] = 68.0
    not_iso["bench_byte_iso"]["byte_iso_verified"] = False
    not_iso["bench_byte_iso"]["verdict"] = "NOT_BYTE_ISO"
    res_not_iso = _run_bundle(not_iso, mode="integrated", now_epoch_s=now)
    assert res_not_iso["pipeline_status"] == "FAIL_CLOSED"
    assert res_not_iso["stage_chain"][2]["reason"] == "bench_not_byte_iso"

    # 5. Cross-validation: Bench byte-iso 68 B/kv disagrees with 84 B/kv codec -> FAIL_CLOSED
    wrong_bytes = copy.deepcopy(bundle)
    wrong_bytes["bench_byte_iso"] = bench_byte_iso_synthetic_fixture(
        arm_a_name="k3v2", arm_b_name="k2v3", bytes_per_entry=68.0
    )
    res_wb = _run_bundle(wrong_bytes, mode="integrated", now_epoch_s=now)
    assert res_wb["pipeline_status"] == "FAIL_CLOSED"
    assert res_wb["stage_chain"][2]["reason"] == "bench_bytes_per_entry_mismatch_with_kv_codec"

    # 6. Cross-validation: Turing exceeds usable VRAM (15,336 > 15,095.1 MiB) -> FAIL_CLOSED
    over_vram = copy.deepcopy(bundle)
    over_vram["turing_kv"] = turing_kv_synthetic_fixture(
        codec="k2v2", context_tokens=524_288, embeddings_untied_fp16=True
    )
    res_ov = _run_bundle(over_vram, mode="integrated", now_epoch_s=now)
    assert res_ov["pipeline_status"] == "FAIL_CLOSED"
    assert res_ov["stage_chain"][0]["reason"] == "turing_kv_exceeds_usable_vram_ceiling"
    assert res_ov["stage_chain"][1]["status"] == "BLOCKED"

    # 7. Forged live_clearance_granted=True in integrated pipeline -> Stage 4 FAIL_CLOSED
    forged_safety = copy.deepcopy(bundle)
    forged_safety["grid_rebalance_plan"]["live_clearance_granted"] = True
    res_fs = _run_bundle(forged_safety, mode="integrated", now_epoch_s=now)
    assert res_fs["pipeline_status"] == "FAIL_CLOSED"
    assert res_fs["stage_chain"][3]["status"] == "FAIL_CLOSED"
    assert res_fs["stage_chain"][3]["reason"] == "safety_envelope_violation"
    assert res_fs["safety"]["live_clearance_granted"] is False
    assert res_fs["safety"]["simulation_only"] is True
    assert res_fs["safety"]["live_actuator_writes"] == 0


def test_v1_v2_backward_compatibility_preserved_byte_for_byte() -> None:
    """Existing v1/v2 integration pipeline and demo pipeline hashes remain untouched."""
    v2_run = run_integration_pipeline(
        seed=20261225,
        mode="auto",
        reader_version=2,
        entry_points_fn=lambda _g: (),
    )
    assert v2_run["pipeline_status"] == "PASS"
    assert v2_run["manifest"]["mode"] == "standalone"
    assert v2_run["manifest"]["manifest_sha256"] == (
        "f042c52f82d53e3de8b26999b2c0d224ff390f48208deb2355afa96c019ad1e7"
    )

    v1_run = run_integration_pipeline(
        seed=20261225,
        mode="standalone",
        reader_version=1,
        entry_points_fn=lambda _g: (),
    )
    assert v1_run["pipeline_status"] == "PASS"

    demo = run_demo_pipeline(entry_points_fn=lambda _g: ())
    assert demo["pipeline_status"] == "PASS"
    assert demo["grid_admission"]["decision"] == "ADMIT_SIMULATED"


# ------------------------------------------------------------ Zero-assert & OPSEC hygiene audit


def test_zero_bare_assert_statements_in_src() -> None:
    """Every shipped module under src/boylenet_ecosystem is -O safe with zero bare asserts."""
    found: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                found.append(f"{py_file.name}:{node.lineno}")
    assert found == [], f"bare assert statements forbidden under src/: {found}"


def test_v26_opsec_and_internal_codename_hygiene() -> None:
    """Zero private IPs, personal paths/hostnames, or internal codenames in files or outputs."""
    codename_re = re.compile(
        r"\b" + _j("E", "4[4-9]") + r"\b|\b" + _j("E", "50") + r"\b|"
        + r"\b" + _j("Batch", "-?9") + r"\b",
        re.IGNORECASE,
    )
    # Positive controls proving the codename regex triggers on planted samples
    for planted in (
        _j("E", "44"),
        _j("E", "47"),
        _j("E", "50"),
        _j("Batch", "-9"),
        _j("batch", "9"),
    ):
        assert codename_re.search(planted) is not None, planted

    files_to_scan = [
        SRC_ROOT / "contracts.py",
        SRC_ROOT / "__init__.py",
        SRC_ROOT / "cli.py",
        SRC_ROOT / "integration_pipeline.py",
        SRC_ROOT / "v26_pipeline.py",
        SRC_ROOT / "adapters" / "__init__.py",
        SRC_ROOT / "adapters" / "turing_kv_adapter.py",
        SRC_ROOT / "adapters" / "fabric_magkv_adapter.py",
        SRC_ROOT / "adapters" / "ups_thermal_safety_adapter.py",
        REPO_ROOT / "tests" / "test_v26_optional_adapters.py",
        REPO_ROOT / "README.md",
    ]
    for path in files_to_scan:
        text = path.read_text(encoding="utf-8")
        assert integration_opsec_findings(text) == [], f"OPSEC hit in {path.name}"
        assert codename_re.search(text) is None, f"internal codename hit in {path.name}"

    # Scan emitted outputs from both standalone and integrated runs
    bundle = build_v26_reference_bundle()
    for result in (
        run_v26_composition_pipeline(mode="standalone"),
        _run_bundle(bundle, mode="integrated"),
    ):
        wire = strict_dumps(result)
        assert integration_opsec_findings(wire) == []
        assert codename_re.search(wire) is None

    # Hostile peer OPSEC leak is rejected fail-closed and never echoed
    leaked_ip = _j("192.", "168.", "42.", "99")
    hostile_bundle = copy.deepcopy(bundle)
    hostile_bundle["turing_kv"]["workload_id"] = f"host-{leaked_ip}"
    with pytest.raises(OpsecViolationError):
        adapt_turing_kv_summary(hostile_bundle["turing_kv"])

    out_hostile = _run_bundle(hostile_bundle, mode="integrated")
    assert out_hostile["pipeline_status"] == "FAIL_CLOSED"
    assert out_hostile["stage_chain"][0]["reason"] == "opsec_gate_rejected"
    assert leaked_ip not in strict_dumps(out_hostile)


def test_cli_v26_compose_text_output_and_fail_closed_exit_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli_main(["v26-compose", "--mode", "standalone"]) == 0
    out = capsys.readouterr().out
    assert "pipeline_status=PASS" in out
    assert "simulation_only=true" in out
    assert "live_actuator_writes=0" in out
    assert "live_clearance_granted=false" in out

    # Integrated mode without --payload-dir fails closed with exit code 1
    assert cli_main(["v26-compose", "--mode", "integrated"]) == 1
    out_fail = capsys.readouterr().out
    assert "pipeline_status=FAIL_CLOSED" in out_fail


# -------------------------------------------------------- Security regression tests (B1-B4 & A1-A6)


def test_b1_critical_high_anomalies_unsafe_banks_and_runtime_floor_hold() -> None:
    """B1: Critical/high anomalies, unsafe UPS statuses/load >= 80%, and runtime < floor HOLD."""
    now = DEFAULT_V26_NOW_EPOCH_S
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=now)

    # 1. Every critical/high anomaly (including the 4 named breach codes and arbitrary codes) holds
    for code, severity in (
        ("THERMAL_THRESHOLD_BREACH", "critical"),
        ("THERMAL_THRESHOLD_BREACH", "warning"),
        ("FROZEN_TELEMETRY_SENSOR", "high"),
        ("FROZEN_TELEMETRY_SENSOR", "warning"),
        ("KILL_SLA_BREACH", "critical"),
        ("KILL_SLA_BREACH", "warning"),
        ("MANUAL_PWM_FAN_LOCK", "high"),
        ("MANUAL_PWM_FAN_LOCK", "warning"),
        ("ARBITRARY_CRITICAL_EVENT", "critical"),
        ("ARBITRARY_HIGH_EVENT", "high"),
        ("UPS_LOAD_SURGE_ABORT", "critical"),
    ):
        fr_anom = copy.deepcopy(fr)
        entry: dict[str, Any] = {
            "anomaly_id": f"anom-{code.lower()}-{severity}",
            "code": code,
            "severity": severity,
            "target": "node-01",
            "offset_s": 10,
        }
        if code == "UPS_LOAD_SURGE_ABORT":
            entry["abort_verified"] = True
        fr_anom["anomalies"].append(entry)
        env = join_ups_thermal_safety_envelope(fr_anom, grid, thermal, now_epoch_s=now)
        assert env.critical_anomaly_count >= 1
        assert env.decision == "HOLD_ADVISORY_SIMULATED", (code, severity)
        assert "critical_anomaly_detected" in env.decision_reasons

    # 2. Unsafe UPS bank statuses MUST hold; strictly "OL" and "OL CHRG" admit within safe load
    for unsafe_status in (
        "FSD",
        "OL FSD",
        "OB",
        "OB DISCHRG",
        "DISCHRG",
        "OL DISCHRG",
        "OVER",
        "OL OVER",
        "LB",
        "OL LB",
        "RB",
        "OL RB",
        "OFF",
        "BYPASS",
        "ALARM",
    ):
        fr_bad_status = copy.deepcopy(fr)
        fr_bad_status["ups_banks"][0]["status"] = unsafe_status
        env = join_ups_thermal_safety_envelope(fr_bad_status, grid, thermal, now_epoch_s=now)
        assert env.decision == "HOLD_ADVISORY_SIMULATED", unsafe_status
        assert env.unsafe_ups_bank_count >= 1
        assert "unsafe_ups_bank_status" in env.decision_reasons

    # Missing bank status fails closed (never silently defaults to "OL")
    fr_no_status = copy.deepcopy(fr)
    del fr_no_status["ups_banks"][0]["status"]
    with pytest.raises(SafetyEnvelopeViolationError, match="status"):
        join_ups_thermal_safety_envelope(fr_no_status, grid, thermal, now_epoch_s=now)

    # Strictly "OL CHRG" at 79.9% load admits cleanly
    fr_ol_chrg = copy.deepcopy(fr)
    fr_ol_chrg["ups_banks"][0]["status"] = "OL CHRG"
    fr_ol_chrg["ups_banks"][0]["load_pct"] = 79.9
    env_chrg = join_ups_thermal_safety_envelope(fr_ol_chrg, grid, thermal, now_epoch_s=now)
    assert env_chrg.decision == "ADMIT_ADVISORY_SIMULATED"

    # 3. Load >= 80% (including > 100%) MUST hold
    for bad_load in (80.0, 92.5, 100.0, 115.0):
        fr_load = copy.deepcopy(fr)
        fr_load["ups_banks"][1]["load_pct"] = bad_load
        env = join_ups_thermal_safety_envelope(fr_load, grid, thermal, now_epoch_s=now)
        assert env.decision == "HOLD_ADVISORY_SIMULATED", bad_load
        assert env.unsafe_ups_bank_count >= 1
        assert "ups_bank_load_exceeds_safe_threshold" in env.decision_reasons

    # 4. Every bank's observed runtime_s must satisfy the runtime floor (300 + 15 = 315 s)
    for bad_runtime in (0.0, 60.0, 314.9):
        fr_rt = copy.deepcopy(fr)
        fr_rt["ups_banks"][1]["runtime_s"] = bad_runtime
        env = join_ups_thermal_safety_envelope(fr_rt, grid, thermal, now_epoch_s=now)
        assert env.decision == "HOLD_ADVISORY_SIMULATED", bad_runtime
        assert "ups_bank_runtime_below_floor" in env.decision_reasons

    fr_rt_exact = copy.deepcopy(fr)
    fr_rt_exact["ups_banks"][1]["runtime_s"] = 315.0
    env_rt_ok = join_ups_thermal_safety_envelope(fr_rt_exact, grid, thermal, now_epoch_s=now)
    assert env_rt_ok.decision == "ADMIT_ADVISORY_SIMULATED"


def test_b2_unified_safety_envelope_post_init_blocks_replace_forgery() -> None:
    """B2: __post_init__ re-derives decision and rejects contradictory field pairs."""
    now = DEFAULT_V26_NOW_EPOCH_S
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=now)
    env = join_ups_thermal_safety_envelope(fr, grid, thermal, now_epoch_s=now)
    assert env.decision == "ADMIT_ADVISORY_SIMULATED"

    # Cannot forge ADMIT_ADVISORY_SIMULATED via dataclasses.replace() on ANY unsafe state
    forged_admit_mutations: list[dict[str, Any]] = [
        {"grid_feasible": False, "grid_status": "INFEASIBLE", "advisory_move_count": 0},
        {"max_predicted_die_c": 85.0, "min_thermal_headroom_c": 0.0},
        {"max_predicted_die_c": 88.0, "min_thermal_headroom_c": -3.0},
        {"admitted_thermal_hosts": 0, "total_admitted_slots": 0},
        {"critical_anomaly_count": 1},
        {"uncontained_surge_count": 1},
        {"runtime_cliff_count": 1},
        {"audit_chain_verified": False},
        {"unsafe_ups_bank_count": 1},
        {"max_ups_load_pct": 85.0, "unsafe_ups_bank_count": 1},
        {"min_observed_ups_runtime_s": 0.0},
        {"min_observed_ups_runtime_s": 100.0},
    ]
    for mut in forged_admit_mutations:
        with pytest.raises(SafetyEnvelopeViolationError):
            dataclasses.replace(env, decision="ADMIT_ADVISORY_SIMULATED", **mut)

    # Cannot flip a real HOLD envelope into ADMIT_ADVISORY_SIMULATED
    fr_hold = copy.deepcopy(fr)
    fr_hold["ups_banks"][0]["status"] = "OB"
    env_hold = join_ups_thermal_safety_envelope(fr_hold, grid, thermal, now_epoch_s=now)
    assert env_hold.decision == "HOLD_ADVISORY_SIMULATED"
    with pytest.raises(SafetyEnvelopeViolationError):
        dataclasses.replace(env_hold, decision="ADMIT_ADVISORY_SIMULATED")

    # Contradictory field pairs and invalid ceilings/staleness bounds rejected unconditionally
    contradictions: list[dict[str, Any]] = [
        {"grid_feasible": True, "grid_status": "INFEASIBLE"},
        {"grid_feasible": False, "grid_status": "REBALANCED"},
        {"thermal_die_ceiling_c": 0.0},
        {"thermal_die_ceiling_c": -10.0},
        {"thermal_die_ceiling_c": 85.1},
        {"max_staleness_s": 1e9},
        {"max_staleness_s": 0.0},
        {"max_feed_age_s": 121.0},
        {"admitted_thermal_hosts": 0, "total_admitted_slots": 2},
        {"admitted_thermal_hosts": 1, "total_admitted_slots": 0},
        {"max_predicted_die_c": 80.0},  # disagrees with min_thermal_headroom_c
    ]
    for bad in contradictions:
        with pytest.raises(SafetyEnvelopeViolationError):
            dataclasses.replace(env, **bad)


def test_b3_staleness_cap_cumulative_sample_age_and_live_clock_freshness(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """B3 + Advisory 1: Cap max_staleness_s <= 120s, add plan_age+sample_age, enforce live UTC."""
    now = DEFAULT_V26_NOW_EPOCH_S
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=now)

    # 1. Payload max_staleness_s cannot relax above 120.0 s (e.g., 1e9 or 120.1)
    for bad_stale in (1e9, 120.1, 3600.0):
        bundle_bad = {
            "schema_version": UPS_THERMAL_SAFETY_CAPABILITY_ID,
            "workload_id": "forged-staleness",
            "simulation_only": True,
            "live_actuator_writes": 0,
            "live_clearance_granted": False,
            "speculative_credit_w": 0.0,
            "read_only": True,
            "now_epoch_s": now,
            "max_staleness_s": bad_stale,
            "flight_recorder_evidence": fr,
            "grid_rebalance_plan": grid,
            "thermal_admission_plan": thermal,
            "synthetic": True,
        }
        with pytest.raises(SafetyEnvelopeViolationError, match="freshness ceiling"):
            adapt_ups_thermal_safety_bundle(bundle_bad)
        with pytest.raises(SafetyEnvelopeViolationError, match="freshness ceiling"):
            adapt_ups_thermal_safety_bundle(bundle_bad, max_staleness_s=60.0)
        with pytest.raises(SafetyEnvelopeViolationError, match="freshness ceiling"):
            join_ups_thermal_safety_envelope(
                fr, grid, thermal, now_epoch_s=now, max_staleness_s=bad_stale
            )
        with pytest.raises(SafetyEnvelopeViolationError, match="freshness ceiling"):
            run_v26_composition_pipeline(mode="standalone", max_staleness_s=bad_stale)

    # Payload MAY tighten max_staleness_s below 120.0 s (e.g., 60.0 s rejects 65 s old telemetry)
    fr_65s = copy.deepcopy(fr)
    fr_65s["captured_epoch_s"] = now - 65.0
    bundle_tight = {
        "schema_version": UPS_THERMAL_SAFETY_CAPABILITY_ID,
        "workload_id": "tight-staleness",
        "simulation_only": True,
        "live_actuator_writes": 0,
        "live_clearance_granted": False,
        "speculative_credit_w": 0.0,
        "read_only": True,
        "now_epoch_s": now,
        "max_staleness_s": 60.0,
        "flight_recorder_evidence": fr_65s,
        "grid_rebalance_plan": grid,
        "thermal_admission_plan": thermal,
        "synthetic": True,
    }
    with pytest.raises(SafetyEnvelopeViolationError, match="stale telemetry"):
        adapt_ups_thermal_safety_bundle(bundle_tight)

    # 2. Advisory 1 exact reproducer: plan_age_s=100s + sample_age_s=110s = 210s > 120s MUST FAIL
    thermal_cumulative = copy.deepcopy(thermal)
    thermal_cumulative["captured_epoch_s"] = now - 100.0
    thermal_cumulative["host_decisions"][0]["sample_age_s"] = 110.0
    with pytest.raises(SafetyEnvelopeViolationError, match="stale sample"):
        join_ups_thermal_safety_envelope(fr, grid, thermal_cumulative, now_epoch_s=now)

    # Sum <= 120s passes (50s + 60s = 110s <= 120s)
    thermal_ok_sum = copy.deepcopy(thermal)
    thermal_ok_sum["captured_epoch_s"] = now - 50.0
    thermal_ok_sum["host_decisions"][0]["sample_age_s"] = 60.0
    thermal_ok_sum["host_decisions"][1]["sample_age_s"] = 60.0
    env_sum = join_ups_thermal_safety_envelope(fr, grid, thermal_ok_sum, now_epoch_s=now)
    assert env_sum.decision == "ADMIT_ADVISORY_SIMULATED"
    assert env_sum.max_feed_age_s == pytest.approx(110.0)

    # 3. Integrated mode without now_epoch_s enforces live UTC time (stale hardcoded epoch fails!)
    old_bundle = build_v26_reference_bundle(now_epoch_s=DEFAULT_V26_NOW_EPOCH_S)
    res_old_live = run_v26_composition_pipeline(
        mode="integrated",
        turing_kv=old_bundle["turing_kv"],
        fabric_magkv=old_bundle["fabric_magkv"],
        bench_byte_iso=old_bundle["bench_byte_iso"],
        flight_recorder_evidence=old_bundle["flight_recorder_evidence"],
        grid_rebalance_plan=old_bundle["grid_rebalance_plan"],
        thermal_admission_plan=old_bundle["thermal_admission_plan"],
    )
    assert res_old_live["pipeline_status"] == "FAIL_CLOSED"
    assert res_old_live["stage_chain"][3]["reason"] == "safety_envelope_violation"

    # Freshly stamped bundle against current live UTC time passes without --now-epoch-s
    live_dir = tmp_path / "live_peers"
    live_dir.mkdir()
    live_bundle = build_v26_reference_bundle(now_epoch_s=time.time())
    for name, doc in live_bundle.items():
        (live_dir / f"{name}.json").write_text(strict_dumps(doc), encoding="utf-8")
    assert (
        cli_main(["v26-compose", "--mode", "integrated", "--payload-dir", str(live_dir), "--json"])
        == 0
    )
    live_out = strict_loads(capsys.readouterr().out)
    assert live_out["pipeline_status"] == "PASS"


def test_b4_turing_vram_ceilings_and_untied_embedding_floor_pinned() -> None:
    """B4: Pin SM75 T4 VRAM ceilings (15,095.1 / 15,360.0 MiB) & untied FP16 embedding floor."""
    boundary = turing_kv_synthetic_fixture(
        codec="k2v2", context_tokens=524_288, embeddings_untied_fp16=True
    )

    # 1. Forged usable_vram_mib = 15,360.0 (claiming NVML total as usable) rejected
    forged_usable = copy.deepcopy(boundary)
    forged_usable["usable_vram_mib"] = TESLA_T4_NVML_TOTAL_VRAM_MIB
    forged_usable["fits_usable_vram"] = True
    with pytest.raises(ContractValidationError, match="usable_vram_mib"):
        adapt_turing_kv_summary(forged_usable)

    # Slight overshoot 15,095.2 MiB rejected
    slight_over = copy.deepcopy(boundary)
    slight_over["usable_vram_mib"] = 15_095.2
    with pytest.raises(ContractValidationError, match="usable_vram_mib"):
        adapt_turing_kv_summary(slight_over)

    # 2. Implausible 1e9 VRAM ceiling or modified NVML total rejected
    for bad_nvml, bad_usable in ((1e9, 1e9), (15_361.0, 15_360.0), (24_576.0, 15_095.1)):
        forged_nvml = copy.deepcopy(boundary)
        forged_nvml["nvml_total_vram_mib"] = bad_nvml
        forged_nvml["usable_vram_mib"] = bad_usable
        forged_nvml["fits_usable_vram"] = True
        with pytest.raises(ContractValidationError, match="nvml_total_vram_mib"):
            adapt_turing_kv_summary(forged_nvml)

    # Tighter usable_vram_mib <= 15,095.1 MiB is allowed
    tighter = turing_kv_synthetic_fixture(codec="k3v2", context_tokens=131_072)
    tighter["usable_vram_mib"] = 14_000.0
    tighter["fits_usable_vram"] = tighter["total_resident_mib"] <= 14_000.0
    summary_tight = adapt_turing_kv_summary(tighter)
    assert summary_tight.usable_vram_mib == 14_000.0

    # 3. Forged untied_fp16_embeddings_mib < 2,004.0 MiB rejected (e.g. 0.001, 500.0, 2003.9)
    for bad_embed in (0.001, 500.0, 2_003.9):
        forged_emb = copy.deepcopy(boundary)
        forged_emb["untied_fp16_embeddings_mib"] = bad_embed
        forged_emb["total_resident_mib"] = (
            forged_emb["weights_non_embed_mib"]
            + bad_embed
            + forged_emb["runtime_overhead_mib"]
            + forged_emb["kv_cache_mib"]
        )
        forged_emb["fits_usable_vram"] = (
            forged_emb["total_resident_mib"] <= TESLA_T4_USABLE_VRAM_MIB
        )
        with pytest.raises(ContractValidationError, match="untied_fp16_embeddings_mib"):
            adapt_turing_kv_summary(forged_emb)

    # Forged shrunk vocab_size/hidden_size on Llama-3-8B rejected
    forged_llama_dims = turing_kv_synthetic_fixture(codec="k3v2", context_tokens=131_072)
    forged_llama_dims["vocab_size"] = 32_768
    forged_llama_dims["hidden_size"] = 2_048
    forged_llama_dims["untied_fp16_embeddings_mib"] = 256.0
    del forged_llama_dims["total_resident_mib"]
    del forged_llama_dims["fits_usable_vram"]
    with pytest.raises(ContractValidationError, match="Llama-3-8B"):
        adapt_turing_kv_summary(forged_llama_dims)

    # Exact formula consistency 2 * vocab_size * hidden_size * 2 / 2**20
    assert expected_untied_fp16_embeddings_mib(
        LLAMA3_8B_VOCAB_SIZE, LLAMA3_8B_HIDDEN_SIZE
    ) == pytest.approx(UNTIED_FP16_EMBEDDINGS_MIB)
    non_llama = turing_kv_synthetic_fixture(codec="k3v2", context_tokens=131_072)
    non_llama["model_id"] = "compact-7b-ref"
    non_llama["vocab_size"] = 32_768
    non_llama["hidden_size"] = 2_048
    non_llama["untied_fp16_embeddings_mib"] = 256.0
    del non_llama["total_resident_mib"]
    del non_llama["fits_usable_vram"]
    parsed_non_llama = adapt_turing_kv_summary(non_llama)
    assert parsed_non_llama.untied_fp16_embeddings_mib == pytest.approx(256.0)

    # Disagreement with formula rejected
    non_llama_bad = copy.deepcopy(non_llama)
    non_llama_bad["untied_fp16_embeddings_mib"] = 128.0
    with pytest.raises(ContractValidationError, match="2\\*vocab_size\\*hidden_size"):
        adapt_turing_kv_summary(non_llama_bad)

    # dataclasses.replace() cannot forge T4 usable ceiling on a validated summary
    with pytest.raises(ContractValidationError, match="usable_vram_mib"):
        dataclasses.replace(summary_tight, usable_vram_mib=TESLA_T4_NVML_TOTAL_VRAM_MIB)


def test_advisories_2_to_6_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Advisories 2-6: nested fields, SHED slots, required flags, B_BETTER gate, CLI fail-closed."""
    now = DEFAULT_V26_NOW_EPOCH_S
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=now)

    # Advisory 2: Reject nested forbidden safety overrides inside moves and host_decisions
    for forbidden_key, forbidden_val in (
        ("live_clearance_granted", True),
        ("live_actuator_writes", 1),
        ("simulation_only", False),
        ("read_only", False),
        ("speculative_credit_w", 10.0),
    ):
        grid_nested = copy.deepcopy(grid)
        grid_nested["moves"][0][forbidden_key] = forbidden_val
        with pytest.raises(SafetyEnvelopeViolationError):
            join_ups_thermal_safety_envelope(fr, grid_nested, thermal, now_epoch_s=now)

        thermal_nested = copy.deepcopy(thermal)
        thermal_nested["host_decisions"][0][forbidden_key] = forbidden_val
        with pytest.raises(SafetyEnvelopeViolationError):
            join_ups_thermal_safety_envelope(fr, grid, thermal_nested, now_epoch_s=now)

    # Advisory 3: SHED/HOLD/DEFER with admitted_slots > 0 rejected; zero-slot HOLD admitted
    for non_admit in ("SHED", "HOLD", "DEFER"):
        thermal_nonzero = copy.deepcopy(thermal)
        thermal_nonzero["host_decisions"][1]["admission"] = non_admit
        thermal_nonzero["host_decisions"][1]["admitted_slots"] = 2
        with pytest.raises(SafetyEnvelopeViolationError, match=f"forged {non_admit}"):
            join_ups_thermal_safety_envelope(fr, grid, thermal_nonzero, now_epoch_s=now)

    thermal_deny = copy.deepcopy(thermal)
    thermal_deny["host_decisions"][1]["admission"] = "DENY_THERMAL"
    with pytest.raises(SafetyEnvelopeViolationError, match="admission invalid"):
        join_ups_thermal_safety_envelope(fr, grid, thermal_deny, now_epoch_s=now)

    # Mixed ADMIT (2 slots) + HOLD (0 slots) admits only the ADMIT host's slots
    thermal_hold_mix = copy.deepcopy(thermal)
    thermal_hold_mix["host_decisions"][0]["admission"] = "ADMIT"
    thermal_hold_mix["host_decisions"][0]["admitted_slots"] = 2
    thermal_hold_mix["host_decisions"][1]["admission"] = "HOLD"
    thermal_hold_mix["host_decisions"][1]["admitted_slots"] = 0
    env_mix = join_ups_thermal_safety_envelope(fr, grid, thermal_hold_mix, now_epoch_s=now)
    assert env_mix.admitted_thermal_hosts == 1
    assert env_mix.total_admitted_slots == 2

    # Advisory 4: Required flight-recorder safety flags & grid speculative_credit_w (no silent omit)
    for omitted_fr_flag in ("simulation_only", "live_actuator_writes", "live_clearance_granted"):
        fr_missing = copy.deepcopy(fr)
        del fr_missing[omitted_fr_flag]
        with pytest.raises(SafetyEnvelopeViolationError, match=omitted_fr_flag):
            join_ups_thermal_safety_envelope(fr_missing, grid, thermal, now_epoch_s=now)

    grid_missing_credit = copy.deepcopy(grid)
    del grid_missing_credit["speculative_credit_w"]
    with pytest.raises(SafetyEnvelopeViolationError, match="speculative_credit_w"):
        join_ups_thermal_safety_envelope(fr, grid_missing_credit, thermal, now_epoch_s=now)

    # Advisory 5: Bench byte-iso gate fails closed when active codec regresses (B_BETTER)
    bundle = build_v26_reference_bundle(now_epoch_s=now)
    regressed_b = copy.deepcopy(bundle)
    regressed_b["bench_byte_iso"]["mean_loss_delta"] = 0.0185
    regressed_b["bench_byte_iso"]["ci_low"] = 0.0062
    regressed_b["bench_byte_iso"]["ci_high"] = 0.0310
    regressed_b["bench_byte_iso"]["verdict"] = "B_BETTER"
    res_reg_b = _run_bundle(regressed_b, mode="integrated", now_epoch_s=now)
    assert res_reg_b["pipeline_status"] == "FAIL_CLOSED"
    assert res_reg_b["stage_chain"][2]["status"] == "FAIL_CLOSED"
    assert res_reg_b["stage_chain"][2]["reason"] == "bench_active_codec_regression:B_BETTER"
    assert res_reg_b["cross_checks"]["bench_byte_iso_matches_codec"] is False

    # Active codec in Arm B losing to Arm A also fails closed
    regressed_a = copy.deepcopy(bundle)
    regressed_a["bench_byte_iso"]["arm_a_name"] = "k2v3"
    regressed_a["bench_byte_iso"]["arm_b_name"] = "k3v2"
    regressed_a["bench_byte_iso"]["verdict"] = "A_BETTER"
    res_reg_a = _run_bundle(regressed_a, mode="integrated", now_epoch_s=now)
    assert res_reg_a["pipeline_status"] == "FAIL_CLOSED"
    assert res_reg_a["stage_chain"][2]["reason"] == "bench_active_codec_regression:A_BETTER"

    # MIXED_TRADEOFF fails closed; statistically consistent TIE passes cleanly
    mixed_iso = copy.deepcopy(bundle)
    mixed_iso["bench_byte_iso"]["verdict"] = "MIXED_TRADEOFF"
    res_mixed = _run_bundle(mixed_iso, mode="integrated", now_epoch_s=now)
    assert res_mixed["pipeline_status"] == "FAIL_CLOSED"
    assert res_mixed["stage_chain"][2]["reason"] == "bench_byte_iso_mixed_tradeoff"

    tie_iso = copy.deepcopy(bundle)
    tie_iso["bench_byte_iso"]["mean_loss_delta"] = 0.001
    tie_iso["bench_byte_iso"]["ci_low"] = -0.010
    tie_iso["bench_byte_iso"]["ci_high"] = 0.012
    tie_iso["bench_byte_iso"]["p_value"] = 0.42
    tie_iso["bench_byte_iso"]["verdict"] = "TIE"
    res_tie = _run_bundle(tie_iso, mode="integrated", now_epoch_s=now)
    assert res_tie["pipeline_status"] == "PASS"

    # Advisory 6: Nonexistent --payload-dir fails closed & partial real feeds in auto mode
    # NEVER silently substitute synthetic safety feeds!
    missing_dir = tmp_path / "does_not_exist_dir"
    for mode_arg in ("auto", "integrated", "standalone"):
        rc = cli_main(["v26-compose", "--mode", mode_arg, "--payload-dir", str(missing_dir)])
        assert rc != 0
        assert "does not exist" in capsys.readouterr().err

    empty_dir = tmp_path / "empty_payload_dir"
    empty_dir.mkdir()
    assert cli_main(["v26-compose", "--mode", "auto", "--payload-dir", str(empty_dir)]) != 0
    assert "no v2.6 peer payloads" in capsys.readouterr().err

    partial_dir = tmp_path / "partial_peers_only_turing"
    partial_dir.mkdir()
    (partial_dir / "turing_kv.json").write_text(
        strict_dumps(bundle["turing_kv"]), encoding="utf-8"
    )
    rc_partial = cli_main(
        [
            "v26-compose",
            "--mode",
            "auto",
            "--payload-dir",
            str(partial_dir),
            "--now-epoch-s",
            str(now),
            "--json",
        ]
    )
    assert rc_partial == 1
    partial_out = strict_loads(capsys.readouterr().out)
    assert partial_out["pipeline_status"] == "FAIL_CLOSED"
    assert (
        partial_out["stage_chain"][3]["reason"]
        == "partial_peer_mode_forbids_synthetic_safety_substitution"
    )

    # Same guarantee via direct Python API in auto mode
    py_partial = run_v26_composition_pipeline(
        mode="auto",
        now_epoch_s=now,
        turing_kv=bundle["turing_kv"],
    )
    assert py_partial["pipeline_status"] == "FAIL_CLOSED"
    assert py_partial["stage_chain"][3]["status"] == "FAIL_CLOSED"
    assert (
        py_partial["stage_chain"][3]["reason"]
        == "partial_peer_mode_forbids_synthetic_safety_substitution"
    )


# ------------------------------------------------------------ R3 security hardening regressions


def test_r3_blocker1_ups_thermal_safety_hardening(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R3 Blocker 1: anomaly normalization, required anomalies, strip dupes, floor, epoch, CLI."""
    now = DEFAULT_V26_NOW_EPOCH_S
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=now)

    # 1. Lowercase and whitespace-padded anomaly codes MUST HOLD
    for raw_code, extra_reason in (
        ("thermal_threshold_breach", "critical_anomaly_detected"),
        ("THERMAL_THRESHOLD_BREACH ", "critical_anomaly_detected"),
        ("  frozen_telemetry_sensor  ", "critical_anomaly_detected"),
        ("kill_sla_breach ", "critical_anomaly_detected"),
        (" manual_pwm_fan_lock", "critical_anomaly_detected"),
        ("ups_runtime_cliff", "ups_runtime_cliff_detected"),
        (" UPS_RUNTIME_CLIFF ", "ups_runtime_cliff_detected"),
        ("cross_domain_power_thermal_couple ", "cross_domain_power_thermal_couple"),
    ):
        fr_case = copy.deepcopy(fr)
        fr_case["anomalies"].append(
            {
                "anomaly_id": f"anom-norm-{raw_code.strip().lower()}",
                "code": raw_code,
                "severity": "warning",
                "target": "node-01",
                "offset_s": 15,
            }
        )
        env_case = join_ups_thermal_safety_envelope(fr_case, grid, thermal, now_epoch_s=now)
        assert env_case.decision == "HOLD_ADVISORY_SIMULATED", raw_code
        assert extra_reason in env_case.decision_reasons, raw_code

    for surge_code in ("UPS_LOAD_SURGE_ABORT ", " ups_load_surge_abort"):
        fr_surge = copy.deepcopy(fr)
        fr_surge["anomalies"].append(
            {
                "anomaly_id": "anom-surge-uncontained-padded",
                "code": surge_code,
                "severity": "warning",
                "target": "ups-bank-b",
                "offset_s": 20,
                "abort_verified": False,
            }
        )
        env_surge = join_ups_thermal_safety_envelope(fr_surge, grid, thermal, now_epoch_s=now)
        assert env_surge.decision == "HOLD_ADVISORY_SIMULATED", surge_code
        assert env_surge.uncontained_surge_count == 1
        assert "uncontained_ups_load_surge" in env_surge.decision_reasons

    # 2. Missing "anomalies" key fails closed (no silent [] default); explicit [] succeeds
    fr_no_anoms = copy.deepcopy(fr)
    del fr_no_anoms["anomalies"]
    with pytest.raises(SafetyEnvelopeViolationError, match="anomalies"):
        join_ups_thermal_safety_envelope(fr_no_anoms, grid, thermal, now_epoch_s=now)

    fr_empty_anoms = copy.deepcopy(fr)
    fr_empty_anoms["anomalies"] = []
    env_empty = join_ups_thermal_safety_envelope(fr_empty_anoms, grid, thermal, now_epoch_s=now)
    assert env_empty.decision == "ADMIT_ADVISORY_SIMULATED"

    # 3. Whitespace-padded duplicate entity IDs collide and raise
    dup_host_ws = copy.deepcopy(thermal)
    dup_host_entry = copy.deepcopy(dup_host_ws["host_decisions"][0])
    dup_host_entry["host_id"] = dup_host_entry["host_id"] + " "
    dup_host_ws["host_decisions"].append(dup_host_entry)
    with pytest.raises(SafetyEnvelopeViolationError, match="duplicate host_id"):
        join_ups_thermal_safety_envelope(fr, grid, dup_host_ws, now_epoch_s=now)

    dup_ups_fr_ws = copy.deepcopy(fr)
    dup_ups_entry = copy.deepcopy(dup_ups_fr_ws["ups_banks"][0])
    dup_ups_entry["ups_id"] = " " + dup_ups_entry["ups_id"] + " "
    dup_ups_fr_ws["ups_banks"].append(dup_ups_entry)
    with pytest.raises(SafetyEnvelopeViolationError, match="duplicate ups_id"):
        join_ups_thermal_safety_envelope(dup_ups_fr_ws, grid, thermal, now_epoch_s=now)

    dup_ups_grid_ws = copy.deepcopy(grid)
    dup_proj_entry = copy.deepcopy(dup_ups_grid_ws["ups_projections"][0])
    dup_proj_entry["ups_id"] = dup_proj_entry["ups_id"] + " "
    dup_ups_grid_ws["ups_projections"].append(dup_proj_entry)
    with pytest.raises(SafetyEnvelopeViolationError, match="duplicate ups_id"):
        join_ups_thermal_safety_envelope(fr, dup_ups_grid_ws, thermal, now_epoch_s=now)

    dup_anom_ws = copy.deepcopy(fr)
    dup_anom_entry = copy.deepcopy(dup_anom_ws["anomalies"][0])
    dup_anom_entry["anomaly_id"] = " " + dup_anom_entry["anomaly_id"]
    dup_anom_ws["anomalies"].append(dup_anom_entry)
    with pytest.raises(SafetyEnvelopeViolationError, match="duplicate anomaly_id"):
        join_ups_thermal_safety_envelope(dup_anom_ws, grid, thermal, now_epoch_s=now)

    dup_load_ws = copy.deepcopy(grid)
    dup_move_entry = copy.deepcopy(dup_load_ws["moves"][0])
    dup_move_entry["load_id"] = dup_move_entry["load_id"] + " "
    dup_load_ws["moves"].append(dup_move_entry)
    with pytest.raises(SafetyEnvelopeViolationError, match="duplicate load_id"):
        join_ups_thermal_safety_envelope(fr, dup_load_ws, thermal, now_epoch_s=now)

    # 4. Grid min_runtime_floor_s < 60.0 s (e.g. 1e-9 s trying to admit 1 s runtime) raises
    for bad_floor in (1e-9, 1.0, 59.999):
        fr_1s = copy.deepcopy(fr)
        grid_tiny_floor = copy.deepcopy(grid)
        grid_tiny_floor["min_runtime_floor_s"] = bad_floor
        grid_tiny_floor["polling_lag_margin_s"] = 0.0
        for bank in fr_1s["ups_banks"]:
            bank["runtime_s"] = 1.0
        for proj in grid_tiny_floor["ups_projections"]:
            proj["peukert_runtime_after_s"] = 1.0
        with pytest.raises(SafetyEnvelopeViolationError, match="min_runtime_floor_s"):
            join_ups_thermal_safety_envelope(fr_1s, grid_tiny_floor, thermal, now_epoch_s=now)

    grid_exact_floor = copy.deepcopy(grid)
    grid_exact_floor["min_runtime_floor_s"] = 60.0
    env_floor_ok = join_ups_thermal_safety_envelope(fr, grid_exact_floor, thermal, now_epoch_s=now)
    assert env_floor_ok.decision == "ADMIT_ADVISORY_SIMULATED"
    assert env_floor_ok.required_runtime_floor_s == pytest.approx(75.0)

    # 5. Pre-2020 bogus epoch timestamps (1970 replay) rejected in Python API and CLI validate
    for bogus_now in (0.0, 100.0, 1_577_836_799.0):
        fr_old, grid_old, thermal_old = ups_thermal_synthetic_fixtures(now_epoch_s=bogus_now)
        # Ensure captured_epoch_s stays non-negative for 0.0 case
        if bogus_now < 15.0:
            fr_old["captured_epoch_s"] = 0.0
            grid_old["captured_epoch_s"] = 0.0
            thermal_old["captured_epoch_s"] = 0.0
        with pytest.raises(SafetyEnvelopeViolationError, match="valid epoch bounds"):
            join_ups_thermal_safety_envelope(fr_old, grid_old, thermal_old, now_epoch_s=bogus_now)

        bundle_1970 = {
            "schema_version": UPS_THERMAL_SAFETY_CAPABILITY_ID,
            "workload_id": "replay-1970",
            "simulation_only": True,
            "live_actuator_writes": 0,
            "live_clearance_granted": False,
            "speculative_credit_w": 0.0,
            "read_only": True,
            "now_epoch_s": bogus_now,
            "flight_recorder_evidence": fr_old,
            "grid_rebalance_plan": grid_old,
            "thermal_admission_plan": thermal_old,
            "synthetic": True,
        }
        with pytest.raises(SafetyEnvelopeViolationError, match="valid epoch bounds"):
            adapt_ups_thermal_safety_bundle(bundle_1970)

    bundle_1970_path = tmp_path / "bundle_1970.json"
    fr_70, grid_70, thermal_70 = ups_thermal_synthetic_fixtures(now_epoch_s=100.0)
    bundle_1970_path.write_text(
        strict_dumps(
            {
                "schema_version": UPS_THERMAL_SAFETY_CAPABILITY_ID,
                "workload_id": "replay-1970-cli",
                "simulation_only": True,
                "live_actuator_writes": 0,
                "live_clearance_granted": False,
                "speculative_credit_w": 0.0,
                "read_only": True,
                "now_epoch_s": 100.0,
                "flight_recorder_evidence": fr_70,
                "grid_rebalance_plan": grid_70,
                "thermal_admission_plan": thermal_70,
                "synthetic": True,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["validate", str(bundle_1970_path), "--kind", "ups-thermal-safety"]) == 2
    assert "valid epoch bounds" in capsys.readouterr().err

    # 6. Optional --now-epoch-s on validate overrides bundle's now_epoch_s
    valid_bundle_path = tmp_path / "bundle_2026.json"
    valid_bundle_path.write_text(
        strict_dumps(
            {
                "schema_version": UPS_THERMAL_SAFETY_CAPABILITY_ID,
                "workload_id": "bundle-override-test",
                "simulation_only": True,
                "live_actuator_writes": 0,
                "live_clearance_granted": False,
                "speculative_credit_w": 0.0,
                "read_only": True,
                "now_epoch_s": now,
                "flight_recorder_evidence": fr,
                "grid_rebalance_plan": grid,
                "thermal_admission_plan": thermal,
                "synthetic": True,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["validate", str(valid_bundle_path), "--kind", "ups-thermal-safety"]) == 0
    assert strict_loads(capsys.readouterr().out)["decision"] == "ADMIT_ADVISORY_SIMULATED"

    # Overriding now_epoch_s with +500s makes the bundle stale and fails validation
    assert (
        cli_main(
            [
                "validate",
                str(valid_bundle_path),
                "--kind",
                "ups-thermal-safety",
                "--now-epoch-s",
                str(now + 500.0),
            ]
        )
        == 2
    )
    assert "stale telemetry" in capsys.readouterr().err

    # --now-epoch-s rejected on non-ups-thermal-safety kinds
    turing_path = tmp_path / "turing_only.json"
    turing_path.write_text(strict_dumps(turing_kv_synthetic_fixture()), encoding="utf-8")
    assert (
        cli_main(
            [
                "validate",
                str(turing_path),
                "--kind",
                "turing-kv",
                "--now-epoch-s",
                str(now),
            ]
        )
        == 2
    )
    assert "--now-epoch-s" in capsys.readouterr().err

    # 7. ADMIT_ADVISORY_SIMULATED envelope cannot carry hold reasons or bogus epoch/floor
    env_ok = join_ups_thermal_safety_envelope(fr, grid, thermal, now_epoch_s=now)
    for bad_reasons in (
        ("ups_runtime_cliff_detected",),
        ("all_safety_gates_satisfied", "thermal_ceiling_exceeded"),
        ("critical_anomaly_detected",),
    ):
        with pytest.raises(SafetyEnvelopeViolationError, match="ADMIT_ADVISORY_SIMULATED"):
            dataclasses.replace(env_ok, decision_reasons=bad_reasons)
    with pytest.raises(SafetyEnvelopeViolationError, match="valid epoch bounds"):
        dataclasses.replace(env_ok, now_epoch_s=100.0)
    with pytest.raises(SafetyEnvelopeViolationError, match="required_runtime_floor_s"):
        dataclasses.replace(env_ok, required_runtime_floor_s=10.0)


def test_r3_blocker2_auto_mode_no_synthetic_substitution_and_bench_gate_hardening(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R3 Blocker 2: partial real feeds in auto mode FAIL CLOSED; identical arms & bad TIE fail."""
    now = DEFAULT_V26_NOW_EPOCH_S
    bundle = build_v26_reference_bundle(now_epoch_s=now)

    # 1. All 6 feeds with misnamed bench-byte-iso.json in auto mode MUST FAIL_CLOSED (rc=1)!
    misnamed_dir = tmp_path / "misnamed_bench_dir"
    misnamed_dir.mkdir()
    for name, doc in bundle.items():
        fname = "bench-byte-iso.json" if name == "bench_byte_iso" else f"{name}.json"
        (misnamed_dir / fname).write_text(strict_dumps(doc), encoding="utf-8")

    rc_misnamed = cli_main(
        [
            "v26-compose",
            "--mode",
            "auto",
            "--payload-dir",
            str(misnamed_dir),
            "--now-epoch-s",
            str(now),
            "--json",
        ]
    )
    assert rc_misnamed == 1
    out_misnamed = strict_loads(capsys.readouterr().out)
    assert out_misnamed["pipeline_status"] == "FAIL_CLOSED"
    assert out_misnamed["mode"] == "partial"
    assert out_misnamed["cross_checks"]["bench_byte_iso_matches_codec"] is False
    chain_by_stage = {link["stage"]: link for link in out_misnamed["stage_chain"]}
    assert chain_by_stage["bench_byte_iso"]["status"] == "FAIL_CLOSED"
    assert chain_by_stage["bench_byte_iso"]["source"] == "none"
    assert chain_by_stage["bench_byte_iso"]["peer_status"] == "COULD_NOT_LOOK"
    assert all(link["source"] != "builtin_reference" for link in out_misnamed["stage_chain"])

    # 2. Missing bench_byte_iso, turing_kv, or fabric_magkv in auto mode (Python API + CLI)
    for omitted_key, omitted_stage in (
        ("bench_byte_iso", "bench_byte_iso"),
        ("turing_kv", "turing_kv"),
        ("fabric_magkv", "fabric_magkv"),
    ):
        partial_bundle: dict[str, Any] = dict(bundle)
        partial_bundle[omitted_key] = None
        res_auto = _run_bundle(partial_bundle, mode="auto", now_epoch_s=now)
        assert res_auto["pipeline_status"] == "FAIL_CLOSED", omitted_key
        st_map = {link["stage"]: link for link in res_auto["stage_chain"]}
        assert st_map[omitted_stage]["status"] == "FAIL_CLOSED"
        assert st_map[omitted_stage]["source"] == "none"
        assert st_map[omitted_stage]["peer_status"] == "COULD_NOT_LOOK"
        assert all(link["source"] != "builtin_reference" for link in res_auto["stage_chain"])

        pdir = tmp_path / f"auto_missing_{omitted_key}"
        pdir.mkdir()
        for name, doc in bundle.items():
            if name != omitted_key:
                (pdir / f"{name}.json").write_text(strict_dumps(doc), encoding="utf-8")
        rc = cli_main(
            [
                "v26-compose",
                "--mode",
                "auto",
                "--payload-dir",
                str(pdir),
                "--now-epoch-s",
                str(now),
                "--json",
            ]
        )
        assert rc == 1, omitted_key
        cli_out = strict_loads(capsys.readouterr().out)
        assert cli_out["pipeline_status"] == "FAIL_CLOSED", omitted_key

    # 3. Identical bench arms (exact, case, whitespace) raise and fail closed in Stage 3
    for arm_a, arm_b in (("k3v2", "k3v2"), ("k3v2", "K3V2"), ("k3v2", " k3v2 ")):
        same_arms = bench_byte_iso_synthetic_fixture(arm_a_name=arm_a, arm_b_name=arm_b)
        with pytest.raises(ContractValidationError, match="distinct arms"):
            adapt_bench_byte_iso_gate(same_arms)

        same_bundle = copy.deepcopy(bundle)
        same_bundle["bench_byte_iso"] = same_arms
        res_same = _run_bundle(same_bundle, mode="integrated", now_epoch_s=now)
        assert res_same["pipeline_status"] == "FAIL_CLOSED"
        assert res_same["stage_chain"][2]["status"] == "FAIL_CLOSED"
        assert res_same["stage_chain"][2]["reason"] == "contract_validation_failed"

    # 4. TIE rejected directly in BenchByteIsoGateSummary.__post_init__ & Stage 3 when CI != 0.0
    tie_reg_a = copy.deepcopy(bundle)
    tie_reg_a["bench_byte_iso"]["arm_a_name"] = "k3v2"
    tie_reg_a["bench_byte_iso"]["arm_b_name"] = "k2v3"
    tie_reg_a["bench_byte_iso"]["mean_loss_delta"] = 0.025
    tie_reg_a["bench_byte_iso"]["ci_low"] = 0.008
    tie_reg_a["bench_byte_iso"]["ci_high"] = 0.042
    tie_reg_a["bench_byte_iso"]["verdict"] = "TIE"
    with pytest.raises(ContractValidationError, match="contradicts strictly positive"):
        adapt_bench_byte_iso_gate(tie_reg_a["bench_byte_iso"])
    res_tie_a = _run_bundle(tie_reg_a, mode="integrated", now_epoch_s=now)
    assert res_tie_a["pipeline_status"] == "FAIL_CLOSED"
    assert res_tie_a["stage_chain"][2]["peer_status"] == "REJECTED"
    assert res_tie_a["stage_chain"][2]["reason"] == "contract_validation_failed"

    tie_reg_b = copy.deepcopy(bundle)
    tie_reg_b["bench_byte_iso"]["arm_a_name"] = "k2v3"
    tie_reg_b["bench_byte_iso"]["arm_b_name"] = "k3v2"
    tie_reg_b["bench_byte_iso"]["mean_loss_delta"] = -0.0185
    tie_reg_b["bench_byte_iso"]["ci_low"] = -0.0310
    tie_reg_b["bench_byte_iso"]["ci_high"] = -0.0062
    tie_reg_b["bench_byte_iso"]["verdict"] = "TIE"
    with pytest.raises(ContractValidationError, match="contradicts strictly negative"):
        adapt_bench_byte_iso_gate(tie_reg_b["bench_byte_iso"])
    res_tie_b = _run_bundle(tie_reg_b, mode="integrated", now_epoch_s=now)
    assert res_tie_b["pipeline_status"] == "FAIL_CLOSED"
    assert res_tie_b["stage_chain"][2]["peer_status"] == "REJECTED"
    assert res_tie_b["stage_chain"][2]["reason"] == "contract_validation_failed"

    # Genuine TIE whose CI includes 0.0 passes cleanly
    tie_zero = copy.deepcopy(bundle)
    tie_zero["bench_byte_iso"]["mean_loss_delta"] = 0.001
    tie_zero["bench_byte_iso"]["ci_low"] = -0.010
    tie_zero["bench_byte_iso"]["ci_high"] = 0.012
    tie_zero["bench_byte_iso"]["verdict"] = "TIE"
    res_tie_zero = _run_bundle(tie_zero, mode="integrated", now_epoch_s=now)
    assert res_tie_zero["pipeline_status"] == "PASS"


def test_r3_turing_kv_residency_post_init_defense_in_depth() -> None:
    """R3 Defense-in-Depth: TuringKvResidencySummary.__post_init__ blocks replace() forgery."""
    over_vram = turing_kv_synthetic_fixture(
        codec="k2v2", context_tokens=524_288, embeddings_untied_fp16=True
    )
    tk = adapt_turing_kv_summary(over_vram)
    assert tk.fits_usable_vram is False

    # Forging total_resident_mib=1.0 and fits_usable_vram=True must fail closed!
    with pytest.raises(ContractValidationError, match="component sum"):
        dataclasses.replace(tk, total_resident_mib=1.0, fits_usable_vram=True)

    # Even adjusting headroom_usable_mib alongside total_resident_mib still fails component sum!
    with pytest.raises(ContractValidationError, match="component sum"):
        dataclasses.replace(
            tk,
            total_resident_mib=1.0,
            headroom_usable_mib=tk.usable_vram_mib - 1.0,
            fits_usable_vram=True,
        )

    # Forging headroom_usable_mib alone fails closed!
    with pytest.raises(ContractValidationError, match="headroom_usable_mib"):
        dataclasses.replace(tk, headroom_usable_mib=9_999.0)

    # Forging kv_cache_mib to make total_resident_mib appear small also fails closed!
    shrunk_total = (
        tk.weights_non_embed_mib + tk.untied_fp16_embeddings_mib + tk.runtime_overhead_mib
    )
    with pytest.raises(ContractValidationError, match="kv_cache_mib"):
        dataclasses.replace(
            tk,
            kv_cache_mib=0.0,
            total_resident_mib=shrunk_total,
            headroom_usable_mib=tk.usable_vram_mib - shrunk_total,
            fits_usable_vram=True,
        )


# ------------------------------------------------------------ R4 verdict-stats & defense-in-depth


def test_r4_bench_byte_iso_verdict_stats_consistency_cli_and_stage3(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R4: BenchByteIsoGateSummary, CLI validate, and Stage 3 reject verdict contradictions."""
    now = DEFAULT_V26_NOW_EPOCH_S
    bundle = build_v26_reference_bundle(now_epoch_s=now)

    contradictory_cases: list[tuple[str, dict[str, Any]]] = [
        (
            "tie_strictly_positive_ci",
            {
                "mean_loss_delta": 0.02,
                "ci_low": 0.005,
                "ci_high": 0.035,
                "p_value": 0.0039,
                "verdict": "TIE",
            },
        ),
        (
            "tie_strictly_negative_ci",
            {
                "mean_loss_delta": -0.0185,
                "ci_low": -0.0310,
                "ci_high": -0.0062,
                "p_value": 0.0039,
                "verdict": "TIE",
            },
        ),
        (
            "a_better_strictly_positive_ci",
            {
                "mean_loss_delta": 0.02,
                "ci_low": 0.005,
                "ci_high": 0.035,
                "p_value": 0.0039,
                "verdict": "A_BETTER",
            },
        ),
        (
            "a_better_wrong_sign_and_nonsignificant",
            {
                "mean_loss_delta": 0.025,
                "ci_low": 0.0,
                "ci_high": 0.05,
                "p_value": 0.08,
                "verdict": "A_BETTER",
            },
        ),
        (
            "a_better_nonsignificant_p_gt_alpha",
            {
                "mean_loss_delta": -0.015,
                "ci_low": -0.03,
                "ci_high": 0.0,
                "p_value": 0.08,
                "verdict": "A_BETTER",
            },
        ),
        (
            "a_better_ci_crosses_zero",
            {
                "mean_loss_delta": -0.01,
                "ci_low": -0.03,
                "ci_high": 0.01,
                "p_value": 0.02,
                "verdict": "A_BETTER",
            },
        ),
        (
            "b_better_strictly_negative_ci",
            {
                "mean_loss_delta": -0.0185,
                "ci_low": -0.0310,
                "ci_high": -0.0062,
                "p_value": 0.0039,
                "verdict": "B_BETTER",
            },
        ),
        (
            "b_better_wrong_sign_and_nonsignificant",
            {
                "mean_loss_delta": -0.025,
                "ci_low": -0.05,
                "ci_high": 0.0,
                "p_value": 0.08,
                "verdict": "B_BETTER",
            },
        ),
        (
            "b_better_nonsignificant_p_gt_alpha",
            {
                "mean_loss_delta": 0.015,
                "ci_low": 0.0,
                "ci_high": 0.03,
                "p_value": 0.08,
                "verdict": "B_BETTER",
            },
        ),
        (
            "b_better_ci_crosses_zero",
            {
                "mean_loss_delta": 0.01,
                "ci_low": -0.01,
                "ci_high": 0.03,
                "p_value": 0.02,
                "verdict": "B_BETTER",
            },
        ),
    ]

    for case_name, overrides in contradictory_cases:
        doc = bench_byte_iso_synthetic_fixture(arm_a_name="k3v2", arm_b_name="k2v3")
        doc.update(overrides)

        # 1. Direct adapter rejects with ContractValidationError
        with pytest.raises(ContractValidationError):
            adapt_bench_byte_iso_gate(doc)

        # 2. CLI `validate --kind bench-byte-iso` rejects with exit code 2
        doc_path = tmp_path / f"{case_name}.json"
        doc_path.write_text(strict_dumps(doc), encoding="utf-8")
        rc = cli_main(["validate", str(doc_path), "--kind", "bench-byte-iso"])
        assert rc == 2, case_name
        assert "bench_byte_iso verdict" in capsys.readouterr().err, case_name

        # 3. Stage 3 of integrated v2.6 pipeline rejects fail-closed
        bad_bundle = copy.deepcopy(bundle)
        bad_bundle["bench_byte_iso"] = doc
        res = _run_bundle(bad_bundle, mode="integrated", now_epoch_s=now)
        assert res["pipeline_status"] == "FAIL_CLOSED", case_name
        assert res["stage_chain"][2]["status"] == "FAIL_CLOSED", case_name
        assert res["stage_chain"][2]["peer_status"] == "REJECTED", case_name
        assert res["stage_chain"][2]["reason"] == "contract_validation_failed", case_name

    # 4. Direct dataclasses.replace() on a valid BenchByteIsoGateSummary fails closed
    valid_summary = adapt_bench_byte_iso_gate(bench_byte_iso_synthetic_fixture())
    with pytest.raises(ContractValidationError, match="contradicts strictly negative"):
        dataclasses.replace(valid_summary, verdict="TIE")
    with pytest.raises(ContractValidationError, match="contradicts strictly negative"):
        dataclasses.replace(valid_summary, verdict="B_BETTER")
    with pytest.raises(ContractValidationError, match=r"requires mean_loss_delta < 0\.0"):
        dataclasses.replace(
            valid_summary,
            mean_loss_delta=0.025,
            ci_low=0.0,
            ci_high=0.05,
            p_value=0.08,
            verdict="A_BETTER",
        )
    with pytest.raises(ContractValidationError, match=r"requires mean_loss_delta < 0\.0"):
        dataclasses.replace(valid_summary, p_value=0.09)

    # 5. Positive control: valid B_BETTER passes CLI validate & passes Stage 3 when active is Arm B
    b_better_doc = bench_byte_iso_synthetic_fixture(arm_a_name="k2v3", arm_b_name="k3v2")
    b_better_doc.update(
        {
            "mean_loss_delta": 0.02,
            "ci_low": 0.005,
            "ci_high": 0.035,
            "p_value": 0.0039,
            "verdict": "B_BETTER",
        }
    )
    b_path = tmp_path / "valid_b_better.json"
    b_path.write_text(strict_dumps(b_better_doc), encoding="utf-8")
    assert cli_main(["validate", str(b_path), "--kind", "bench-byte-iso"]) == 0
    assert strict_loads(capsys.readouterr().out)["verdict"] == "B_BETTER"

    ok_b_bundle = copy.deepcopy(bundle)
    ok_b_bundle["bench_byte_iso"] = b_better_doc
    res_ok_b = _run_bundle(ok_b_bundle, mode="integrated", now_epoch_s=now)
    assert res_ok_b["pipeline_status"] == "PASS"
    assert res_ok_b["cross_checks"]["bench_byte_iso_matches_codec"] is True


def test_r4_turing_kv_llama308b_and_ups_circuit_id_cross_check() -> None:
    """R4 Defense-in-Depth: llama-3.0-8b recognition & UPS circuit_id cross-check."""
    # 1. llama-3.0-8b / Meta-Llama-3.0-8B-Instruct enforces pinned Llama-3-8B floor & geometry
    for model_id in ("llama-3.0-8b", "Meta-Llama-3.0-8B-Instruct"):
        forged_dims = turing_kv_synthetic_fixture(codec="k3v2", context_tokens=131_072)
        forged_dims["model_id"] = model_id
        forged_dims["vocab_size"] = 32_768
        forged_dims["hidden_size"] = 2_048
        forged_dims["untied_fp16_embeddings_mib"] = 256.0
        del forged_dims["total_resident_mib"]
        del forged_dims["fits_usable_vram"]
        with pytest.raises(ContractValidationError, match="Llama-3-8B"):
            adapt_turing_kv_summary(forged_dims)

        valid_30 = turing_kv_synthetic_fixture(codec="k3v2", context_tokens=131_072)
        valid_30["model_id"] = model_id
        valid_30["vocab_size"] = LLAMA3_8B_VOCAB_SIZE
        valid_30["hidden_size"] = LLAMA3_8B_HIDDEN_SIZE
        parsed_30 = adapt_turing_kv_summary(valid_30)
        assert parsed_30.model_id == model_id
        assert parsed_30.untied_fp16_embeddings_mib == pytest.approx(UNTIED_FP16_EMBEDDINGS_MIB)

        # dataclasses.replace() also enforces Llama-3-8B floor on llama-3.0-8b
        shrunk_total = (
            parsed_30.weights_non_embed_mib
            + 512.0
            + parsed_30.runtime_overhead_mib
            + parsed_30.kv_cache_mib
        )
        with pytest.raises(ContractValidationError, match="Llama-3-8B floor"):
            dataclasses.replace(
                parsed_30,
                untied_fp16_embeddings_mib=512.0,
                total_resident_mib=shrunk_total,
                headroom_usable_mib=parsed_30.usable_vram_mib - shrunk_total,
                fits_usable_vram=shrunk_total <= parsed_30.usable_vram_mib,
            )

    # 2. Mismatched circuit_id between flight_recorder ups_banks and grid ups_projections fails
    now = DEFAULT_V26_NOW_EPOCH_S
    fr, grid, thermal = ups_thermal_synthetic_fixtures(now_epoch_s=now)

    bad_grid = copy.deepcopy(grid)
    bad_grid["ups_projections"][0]["circuit_id"] = "circuit-20a"  # FR says circuit-15a
    with pytest.raises(SafetyEnvelopeViolationError, match="circuit_id mismatch"):
        join_ups_thermal_safety_envelope(fr, bad_grid, thermal, now_epoch_s=now)

    bad_bundle = build_v26_reference_bundle(now_epoch_s=now)
    bad_bundle["grid_rebalance_plan"]["ups_projections"][1]["circuit_id"] = "circuit-15a"
    res_mismatch = _run_bundle(bad_bundle, mode="integrated", now_epoch_s=now)
    assert res_mismatch["pipeline_status"] == "FAIL_CLOSED"
    assert res_mismatch["stage_chain"][3]["status"] == "FAIL_CLOSED"
    assert res_mismatch["stage_chain"][3]["peer_status"] == "REJECTED"
    assert res_mismatch["stage_chain"][3]["reason"] == "safety_envelope_violation"

    # Matching whitespace-padded circuit_id strips cleanly and admits
    ws_grid = copy.deepcopy(grid)
    ws_grid["ups_projections"][0]["circuit_id"] = "  circuit-15a  "
    env_ws = join_ups_thermal_safety_envelope(fr, ws_grid, thermal, now_epoch_s=now)
    assert env_ws.decision == "ADMIT_ADVISORY_SIMULATED"
