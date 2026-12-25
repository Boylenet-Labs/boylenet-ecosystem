"""Tests proving current (v1) and previous (v0/legacy) compatibility and fail-closed rejection."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from boylenet_ecosystem.adapters import (
    adapt_atlas_manifest,
    adapt_bd_workload_receipt,
    adapt_bench_receipt,
    adapt_fabric_receipt,
    adapt_grid_policy,
    adapt_multipath_receipt,
    adapt_observatory_snapshot,
    adapt_triad_receipt,
    adapt_turing_receipt,
    atlas_synthetic_fixture,
    bd_synthetic_fixture,
    bench_synthetic_fixture,
    grid_synthetic_fixtures,
    observatory_synthetic_snapshot,
    simulate_dry_run_admission,
)
from boylenet_ecosystem.contracts import (
    SILICON_METER_SOURCES,
    WALL_METER_SOURCES,
    ContractValidationError,
    build_power_provenance,
    classify_schema_version,
    validate_receipt,
)
from boylenet_ecosystem.opsec import OpsecViolationError, assert_opsec_clean, scan_text_for_opsec
from boylenet_ecosystem.strict_json import canonical_sha256


def test_atlas_current_v1_and_previous_legacy() -> None:
    v1 = adapt_atlas_manifest(atlas_synthetic_fixture())
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False
    assert v1.metrics["node_count"] == 2

    v0 = adapt_atlas_manifest(
        {"schema_version": "atlas.v0", "node_id": "node-leg-01", "cpu_cores": 8}
    )
    assert v0.schema_generation == "previous_v0_legacy"
    assert v0.legacy_adapted is True
    assert v0.metrics["total_logical_processors"] == 8

    unversioned = adapt_atlas_manifest({"node_id": "node-old-01", "cpu_cores": 4})
    assert unversioned.schema_generation == "previous_v0_legacy"
    assert unversioned.legacy_adapted is True


def test_grid_current_v1_and_previous_legacy() -> None:
    policy, _, _ = grid_synthetic_fixtures()
    v1 = adapt_grid_policy(policy)
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False
    assert v1.execution_mode == "simulation_only"

    v0 = adapt_grid_policy(
        {
            "schema_version": "0.9.0",
            "policy_id": "legacy-policy-01",
            "defaults": {"shadow_mode": True},
            "circuits": [{"id": "c1", "rated_amps": 15.0}],
        }
    )
    assert v0.schema_generation == "previous_v0_legacy"
    assert v0.legacy_adapted is True
    assert v0.execution_mode == "simulation_only"


def test_bench_current_v1_and_previous_legacy() -> None:
    v1 = adapt_bench_receipt(bench_synthetic_fixture())
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False
    assert len(v1.power_provenance) == 3

    legacy = adapt_bench_receipt(
        {
            "schema_version": "boylenet-bench/v0",
            "run_id": "legacy-run-01",
            "trials": [
                {
                    "status": "ok",
                    "duration_s": 1.0,
                    "rapl_power": {
                        "meter_source": "rapl_psys",
                        "includes_wall_overhead": False,
                        "mean_power_w": 20.0,
                    },
                }
            ],
        }
    )
    assert legacy.schema_generation == "previous_v0_legacy"
    assert legacy.legacy_adapted is True
    assert legacy.power_provenance[0].provenance_class == "silicon"


def test_fabric_current_and_previous() -> None:
    v1 = adapt_fabric_receipt(
        {
            "schema": "fabric.dual_t4_gpu_codec_ab.v1",
            "mode": "synthetic",
            "gpu_touched": False,
            "model_profile": "ref-codec",
            "codec_backend": "cpu-ref",
            "results": [{"trial": 1, "ms": 2.1}],
        }
    )
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False
    assert v1.source_schema == "fabric.dual_t4_gpu_codec_ab.v1"

    v0 = adapt_fabric_receipt({"results": [{"trial": 1, "ms": 3.0}]})
    assert v0.schema_generation == "previous_v0_legacy"
    assert v0.legacy_adapted is True


def test_triad_int_v1_and_previous_legacy() -> None:
    v1 = adapt_triad_receipt(
        {
            "schema_version": 1,
            "date": "2026-12-25",
            "platform": "Synthetic Hybrid SoC",
            "meter_methodology": (
                "Intel RAPL counters. These are NOT external wall-meter measurements."
            ),
            "derived_comparisons": {
                "npu_vs_cpu_minilm_fp32": {"npu_total_pkg_w": 17.2, "speedup_ratio": 1.033}
            },
        }
    )
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False
    assert v1.power_provenance[0].includes_wall_overhead is False

    v0 = adapt_triad_receipt({"schema_version": 0, "platform": "Legacy Hybrid SoC"})
    assert v0.schema_generation == "previous_v0_legacy"
    assert v0.legacy_adapted is True

    with pytest.raises(ContractValidationError):
        adapt_triad_receipt(
            {
                "schema_version": 1,
                "platform": "Bad Triad",
                "meter_methodology": "Measured as external wall meter overhead included",
            }
        )


def test_multipath_current_v1_and_netns_asym_previous() -> None:
    v1 = adapt_multipath_receipt(
        {
            "schema": "boylenet.multipath.netns_inverted_and_4modes.v1",
            "timestamp_utc": "2026-12-20T14:44:33Z",
            "joined_mp_join_verified_runs": [{"id": 1}],
            "extended_suite_runs": [{"id": 2}],
        }
    )
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False
    assert v1.metrics["run_count"] == 2

    prev = adapt_multipath_receipt(
        {
            "schema": "netns-asym-bench-v1",
            "measured": True,
            "results": [{"scheduler": "blest", "mbps": 900.0}],
        }
    )
    assert prev.schema_generation == "previous_v0_legacy"
    assert prev.legacy_adapted is True
    assert prev.source_schema == "netns-asym-bench-v1"


def test_turing_v1_and_unversioned_legacy() -> None:
    v1 = adapt_turing_receipt(
        {
            "schema_version": "boylenet.turing.v1",
            "device": "Synthetic Turing GPU",
            "compute_capability": "7.5",
            "qwen3_1_7b_e2e": {"tok_s": 50.0},
        }
    )
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False

    unv = adapt_turing_receipt(
        {
            "device": "Synthetic Turing GPU",
            "compute_capability": "7.5",
            "sparse_qsa_28layer_e2e": {"tok_s": 40.0},
        }
    )
    assert unv.schema_generation == "previous_v0_legacy"
    assert unv.legacy_adapted is True


def test_bd_current_v1_and_previous_legacy() -> None:
    v1 = adapt_bd_workload_receipt(bd_synthetic_fixture())
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False

    v0 = adapt_bd_workload_receipt({"job_id": "bd-legacy-01", "completed": 50, "bytes": 1024})
    assert v0.schema_generation == "previous_v0_legacy"
    assert v0.legacy_adapted is True
    assert v0.metrics["items_completed"] == 50


def test_observatory_current_v1_and_previous_legacy() -> None:
    v1 = adapt_observatory_snapshot(observatory_synthetic_snapshot())
    assert v1.schema_generation == "current_v1"
    assert v1.legacy_adapted is False

    v0 = adapt_observatory_snapshot(
        {
            "schema_version": "boylenet.observatory.public_snapshot.v0",
            "cluster_utilization_pct": 55,
            "active_workloads_count": 3,
        }
    )
    assert v0.schema_generation == "previous_v0_legacy"
    assert v0.legacy_adapted is True


def test_power_provenance_mapping_fails_closed() -> None:
    for meter in SILICON_METER_SOURCES:
        prov = build_power_provenance(meter, power_w=25.0)
        assert prov.provenance_class == "silicon"
        assert prov.includes_wall_overhead is False
        with pytest.raises(ContractValidationError):
            build_power_provenance(meter, includes_wall_overhead=True, power_w=25.0)

    for meter in WALL_METER_SOURCES:
        prov = build_power_provenance(meter, power_w=120.0)
        assert prov.provenance_class == "wall"
        assert prov.includes_wall_overhead is True
        with pytest.raises(ContractValidationError):
            build_power_provenance(meter, includes_wall_overhead=False, power_w=120.0)

    with pytest.raises(ContractValidationError):
        build_power_provenance("mystery_clamp", power_w=10.0)
    with pytest.raises(ContractValidationError):
        build_power_provenance("rapl_pkg", power_w=-1.0)
    with pytest.raises(ContractValidationError):
        build_power_provenance("rapl_pkg", power_w=float("nan"))


def test_malformed_contradictory_tampered_and_opsec_leaking_payloads_rejected() -> None:
    with pytest.raises(ContractValidationError):
        classify_schema_version({"schema": "atlas.v1", "schema_version": "boylenet-bench/v1"})

    with pytest.raises(ContractValidationError):
        classify_schema_version({"schema_version": True})
    with pytest.raises(ContractValidationError):
        classify_schema_version({"schema": True, "schema_version": 1})
    with pytest.raises(ContractValidationError):
        classify_schema_version({"schema_version": None}, family_hint="boylenet-bench")
    with pytest.raises(ContractValidationError):
        classify_schema_version({"schema_version": "atlas.v1"}, family_hint="unknown-family")

    # Tampered SHA-256 digest
    rec_dict = adapt_bd_workload_receipt(bd_synthetic_fixture()).to_dict()
    rec_dict["payload_sha256"] = "0" * 64
    with pytest.raises(ContractValidationError):
        validate_receipt(rec_dict)

    # OPSEC leaks (generic RFC 1918 / home path fixtures; zero real host/user literals)
    private_ip = "192.168.10.20"
    user_path = "/home/" + "testuser/secret.json"
    leaked_atlas = atlas_synthetic_fixture()
    leaked_atlas["notes"] = f"host {private_ip}"
    with pytest.raises(OpsecViolationError):
        adapt_atlas_manifest(leaked_atlas)

    leaked_bd = bd_synthetic_fixture()
    leaked_bd["workload_id"] = user_path
    with pytest.raises(OpsecViolationError):
        adapt_bd_workload_receipt(leaked_bd)

    # RFC 5737 documentation IPs and RFC 3849 documentation IPv6 are public-safe
    doc_atlas = atlas_synthetic_fixture()
    doc_atlas["notes"] = "example peers 192.0.2.1, 198.51.100.7, 2001:db8::1"
    assert adapt_atlas_manifest(doc_atlas).producer == "boylenet-atlas"

    leaked_bench: dict[str, Any] = bench_synthetic_fixture()
    leaked_bench["trials"][0]["rapl_power"]["includes_wall_overhead"] = True
    with pytest.raises(ContractValidationError):
        adapt_bench_receipt(leaked_bench)


def test_opsec_extended_ipv6_pat_google_and_pgp_markers() -> None:
    """OPSEC scanner flags IPv6 ULA/link-local, github_pat_, AIza, and PGP private keys."""
    expected_hits: list[tuple[str, str]] = [
        ("peer fd00::1 reachable", "ipv6_ula"),
        ("prefix fd00::/8", "ipv6_ula"),
        ("ula fd12:3456:789a::42", "ipv6_ula"),
        ("ula fc00:0:0:0:0:0:0:1", "ipv6_ula"),
        ("link fe80::1%eth0", "ipv6_link_local"),
        ("link fe80::", "ipv6_link_local"),
        ("link febf::a1b2:c3d4", "ipv6_link_local"),
        ("token github_pat_11ABCDEFG_0123456789abcdef", "token_prefix_github_pat"),
        ("key AIzaSyDummyTestKey1234567890", "token_prefix_google_api"),
        ("-----BEGIN PGP PRIVATE KEY BLOCK-----", "pgp_private_key_header"),
        ("BEGIN PGP PRIVATE KEY BLOCK", "pgp_private_key_header"),
        ("masked 192.168.x.x", "masked_lan_ip"),
        ("masked 10.0.*.1", "masked_lan_ip"),
        ("path /home/" + "testuser/work", "user_home_path"),
    ]
    for sample, expected_code in expected_hits:
        codes = scan_text_for_opsec(sample)
        assert expected_code in codes, f"expected {expected_code!r} for {sample!r}, got {codes}"
        with pytest.raises(OpsecViolationError):
            assert_opsec_clean({"note": sample}, label="opsec_test")

    # RFC 5737 / RFC 3849 documentation addresses must not trigger false positives
    for clean_sample in (
        "example host 192.0.2.1",
        "example host 198.51.100.7",
        "example host 203.0.113.42",
        "example ipv6 2001:db8::1",
    ):
        assert scan_text_for_opsec(clean_sample) == []
        assert_opsec_clean({"note": clean_sample}, label="opsec_clean_test")


@pytest.mark.parametrize("bad_status", ["failed", "error", "unknown", "", None, 123, True])
def test_bd_unknown_status_rejected_fail_closed(bad_status: Any) -> None:
    """adapt_bd_workload_receipt rejects unknown/non-str status instead of defaulting degraded."""
    payload = bd_synthetic_fixture()
    payload["status"] = bad_status
    with pytest.raises(ContractValidationError, match="invalid status"):
        adapt_bd_workload_receipt(payload)


@pytest.mark.parametrize("bad_bool", ["false", "true", 0, 1, None, []])
def test_non_bool_flags_rejected_across_all_adapters(bad_bool: Any) -> None:
    """Non-bool synthetic/is_hybrid/measured/gpu_touched raise ContractValidationError."""
    # Atlas v1 cpu.is_hybrid & top-level synthetic
    atlas_v1_hybrid = atlas_synthetic_fixture()
    atlas_v1_hybrid["nodes"][0]["cpu"]["is_hybrid"] = bad_bool
    with pytest.raises(ContractValidationError):
        adapt_atlas_manifest(atlas_v1_hybrid)

    atlas_v1_syn = atlas_synthetic_fixture()
    atlas_v1_syn["synthetic"] = bad_bool
    with pytest.raises(ContractValidationError):
        adapt_atlas_manifest(atlas_v1_syn)

    # Atlas legacy node.is_hybrid & synthetic
    with pytest.raises(ContractValidationError):
        adapt_atlas_manifest(
            {"schema_version": "atlas.v0", "node_id": "n1", "cpu_cores": 4, "is_hybrid": bad_bool}
        )
    with pytest.raises(ContractValidationError):
        adapt_atlas_manifest(
            {"schema_version": "atlas.v0", "node_id": "n1", "cpu_cores": 4, "synthetic": bad_bool}
        )

    # BD synthetic
    bd_bad = bd_synthetic_fixture()
    bd_bad["synthetic"] = bad_bool
    with pytest.raises(ContractValidationError):
        adapt_bd_workload_receipt(bd_bad)

    # Bench metadata.synthetic & top-level synthetic
    bench_meta_bad = bench_synthetic_fixture()
    bench_meta_bad["metadata"]["synthetic"] = bad_bool
    with pytest.raises(ContractValidationError):
        adapt_bench_receipt(bench_meta_bad)

    bench_top_bad = bench_synthetic_fixture()
    bench_top_bad["synthetic"] = bad_bool
    with pytest.raises(ContractValidationError):
        adapt_bench_receipt(bench_top_bad)

    # Fabric synthetic & gpu_touched
    fabric_base: dict[str, Any] = {
        "schema": "fabric.dual_t4_gpu_codec_ab.v1",
        "mode": "synthetic",
        "results": [{"trial": 1}],
    }
    with pytest.raises(ContractValidationError):
        adapt_fabric_receipt(dict(fabric_base, synthetic=bad_bool))
    with pytest.raises(ContractValidationError):
        adapt_fabric_receipt(dict(fabric_base, gpu_touched=bad_bool))

    # Triad synthetic
    with pytest.raises(ContractValidationError):
        adapt_triad_receipt({"schema_version": 1, "platform": "Hybrid", "synthetic": bad_bool})

    # Multipath synthetic & measured
    mp_base: dict[str, Any] = {
        "schema": "netns-asym-bench-v1",
        "results": [{"scheduler": "blest", "mbps": 900.0}],
    }
    with pytest.raises(ContractValidationError):
        adapt_multipath_receipt(dict(mp_base, synthetic=bad_bool))
    with pytest.raises(ContractValidationError):
        adapt_multipath_receipt(dict(mp_base, measured=bad_bool))

    # Turing synthetic
    with pytest.raises(ContractValidationError):
        adapt_turing_receipt(
            {
                "schema_version": "boylenet.turing.v1",
                "device": "Synthetic GPU",
                "compute_capability": "7.5",
                "synthetic": bad_bool,
            }
        )

    # Observatory legacy synthetic
    with pytest.raises(ContractValidationError):
        adapt_observatory_snapshot(
            {
                "schema_version": "boylenet.observatory.public_snapshot.v0",
                "cluster_utilization_pct": 50,
                "synthetic": bad_bool,
            }
        )


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-02-30T00:00:00Z",  # impossible calendar day
        "2025-02-29T00:00:00Z",  # non-leap year Feb 29
        "2026-13-01T00:00:00Z",  # invalid month
        "2026-00-10T00:00:00Z",  # month 0
        "2026-12-25T24:00:00Z",  # hour 24
        "2026-12-25T12:60:00Z",  # minute 60
        "2026-12-25T12:00:60Z",  # second 60
        "0000-01-01T00:00:00Z",  # year 0
    ],
)
def test_validate_receipt_rejects_invalid_calendar_timestamps(bad_ts: str) -> None:
    """validate_receipt rejects regex-matching but impossible calendar timestamps."""
    rec = adapt_bd_workload_receipt(bd_synthetic_fixture()).to_dict()
    rec["timestamp_utc"] = bad_ts
    body = {k: v for k, v in rec.items() if k != "payload_sha256"}
    rec["payload_sha256"] = canonical_sha256(body)

    with pytest.raises(ContractValidationError, match="calendar timestamp_utc"):
        validate_receipt(rec, verify_digest=True)
    with pytest.raises(ContractValidationError, match="calendar timestamp_utc"):
        validate_receipt(rec, verify_digest=False)

    # Also rejected when flowing through adapters
    bd_bad = bd_synthetic_fixture()
    bd_bad["timestamp_utc"] = bad_ts
    with pytest.raises(ContractValidationError, match="calendar timestamp_utc"):
        adapt_bd_workload_receipt(bd_bad)


def test_validate_receipt_accepts_valid_leap_day_timestamp() -> None:
    bd_leap = bd_synthetic_fixture()
    bd_leap["timestamp_utc"] = "2024-02-29T23:59:59Z"
    rec = adapt_bd_workload_receipt(bd_leap)
    assert rec.timestamp_utc == "2024-02-29T23:59:59Z"


def test_cross_family_schema_tags_rejected_by_every_adapter() -> None:
    """Every adapter enforces strict project-scoped allowlists for both v1 and legacy v0 tags."""
    grid_pol, _, _ = grid_synthetic_fixtures()
    cases: list[tuple[str, Any, dict[str, Any], tuple[Any, ...]]] = [
        (
            "atlas",
            adapt_atlas_manifest,
            atlas_synthetic_fixture(),
            (
                "triad.v0",
                "triad.v1",
                "1.0.0",
                "0.9.0",
                "boylenet-bench/v1",
                "boylenet.turing.v1",
                1,
                None,
            ),
        ),
        (
            "grid.policy",
            adapt_grid_policy,
            grid_pol,
            (
                "boylenet-bench/v1",
                "triad.v0",
                "atlas.v1",
                "2.0.0",
                "0.99.7",
                "boylenet.turing.v1",
                1,
                None,
            ),
        ),
        (
            "boylenet-bench",
            adapt_bench_receipt,
            bench_synthetic_fixture(),
            (
                "atlas.v1",
                "atlas.v0",
                "1.0.0",
                "0.9.0",
                "triad.v0",
                "boylenet.turing.v1",
                "boylenet-bench/v2",
                1,
                None,
            ),
        ),
        (
            "fabric",
            adapt_fabric_receipt,
            {"mode": "synthetic", "results": [{"trial": 1}]},
            ("atlas.v1", "triad.v0", "1.0.0", "boylenet-bench/v1", "boylenet.turing.v1", 1, None),
        ),
        (
            "triad",
            adapt_triad_receipt,
            {"platform": "Synthetic Hybrid SoC"},
            (
                "atlas.v1",
                "boylenet-bench/v1",
                "1.0.0",
                "0.9.0",
                "boylenet.turing.v1",
                "fabric.v0",
                None,
            ),
        ),
        (
            "multipath",
            adapt_multipath_receipt,
            {"results": [{"scheduler": "blest", "mbps": 900.0}]},
            ("atlas.v1", "triad.v0", "1.0.0", "boylenet-bench/v1", "fabric.v0", 1, None),
        ),
        (
            "turing",
            adapt_turing_receipt,
            {"device": "Synthetic Turing GPU", "compute_capability": "7.5"},
            ("atlas.v1", "triad.v0", "1.0.0", "boylenet-bench/v1", "fabric.v0", 1, None),
        ),
        (
            "observatory",
            adapt_observatory_snapshot,
            observatory_synthetic_snapshot(),
            ("triad.v0", "triad.v1", "atlas.v1", "1.0.0", "0.9.0", "boylenet-bench/v1", 1, None),
        ),
        (
            "bd.workload",
            adapt_bd_workload_receipt,
            bd_synthetic_fixture(),
            (
                "triad.v1",
                "triad.v0",
                "atlas.v1",
                "1.0.0",
                "boylenet-bench/v1",
                "boylenet.turing.v1",
                1,
                None,
            ),
        ),
    ]
    for _family, adapter, base_payload, bad_tags in cases:
        for tag in bad_tags:
            payload = dict(base_payload)
            payload.pop("schema", None)
            payload["schema_version"] = tag
            with pytest.raises(ContractValidationError, match=r".+"):
                adapter(payload)
            # Also verify via "schema" key
            payload2 = dict(base_payload)
            payload2.pop("schema_version", None)
            payload2["schema"] = tag
            with pytest.raises(ContractValidationError, match=r".+"):
                adapter(payload2)

    # Families disallowing unversioned payloads reject omitted schema/schema_version
    no_ver_grid = dict(grid_pol)
    no_ver_grid.pop("schema_version", None)
    with pytest.raises(ContractValidationError):
        adapt_grid_policy(no_ver_grid)
    with pytest.raises(ContractValidationError):
        adapt_multipath_receipt({"results": [{"scheduler": "blest", "mbps": 900.0}]})


def test_null_includes_wall_overhead_rejected_everywhere() -> None:
    """Explicit null includes_wall_overhead fails closed in receipt and adapters."""
    rec = adapt_bd_workload_receipt(bd_synthetic_fixture()).to_dict()
    rec["power_provenance"][0]["includes_wall_overhead"] = None
    body = {k: v for k, v in rec.items() if k != "payload_sha256"}
    rec["payload_sha256"] = canonical_sha256(body)
    with pytest.raises(ContractValidationError, match="includes_wall_overhead"):
        validate_receipt(rec, verify_digest=True)

    bd_null = bd_synthetic_fixture()
    bd_null["includes_wall_overhead"] = None
    with pytest.raises(ContractValidationError, match="includes_wall_overhead"):
        adapt_bd_workload_receipt(bd_null)

    for section in ("rapl_power", "nvml_thermal"):
        bench_null: dict[str, Any] = bench_synthetic_fixture()
        bench_null["trials"][0][section]["includes_wall_overhead"] = None
        with pytest.raises(ContractValidationError, match="includes_wall_overhead"):
            adapt_bench_receipt(bench_null)

    bench_wall_null: dict[str, Any] = bench_synthetic_fixture()
    bench_wall_null["trials"][1]["wall_power"]["includes_wall_overhead"] = None
    with pytest.raises(ContractValidationError, match="includes_wall_overhead"):
        adapt_bench_receipt(bench_wall_null)

    with pytest.raises(ContractValidationError, match="includes_wall_overhead"):
        adapt_triad_receipt(
            {
                "schema_version": 1,
                "platform": "Hybrid SoC",
                "derived_comparisons": {
                    "npu_vs_cpu_minilm_fp32": {
                        "npu_total_pkg_w": 17.2,
                        "includes_wall_overhead": None,
                    }
                },
            }
        )


def test_opsec_dns_suffix_linear_and_adapter_hardening() -> None:
    """Linear-time DNS regex, strict bench timestamp/NaN, triad and observatory checks."""
    import time

    t0 = time.monotonic()
    assert scan_text_for_opsec("a-" * 8000) == []
    elapsed = time.monotonic() - t0
    assert elapsed < 0.25, f"internal_dns_suffix regex regressed to quadratic: {elapsed:.3f}s"

    for bad_host in ("node.local", "srv-01.lan", "box.home.arpa", "db.internal", "gw.corp"):
        assert "internal_dns_suffix" in scan_text_for_opsec(f"host {bad_host}")

    # Bench timestamp offset accepted; garbage rejected; NaN summary metric rejected
    offset_bench = bench_synthetic_fixture()
    offset_bench["created_utc"] = "2026-12-25T05:00:00+00:00"
    assert adapt_bench_receipt(offset_bench).timestamp_utc == "2026-12-25T05:00:00Z"

    garbage_bench = bench_synthetic_fixture()
    garbage_bench["created_utc"] = "garbage"
    with pytest.raises(ContractValidationError):
        adapt_bench_receipt(garbage_bench)

    nan_bench = bench_synthetic_fixture()
    nan_bench["summary_metrics"]["bad_metric"] = float("nan")
    with pytest.raises(ContractValidationError):
        adapt_bench_receipt(nan_bench)

    # Triad methodology contradiction bypass rejected
    with pytest.raises(ContractValidationError):
        adapt_triad_receipt(
            {
                "schema_version": 1,
                "platform": "Bypass Triad",
                "meter_methodology": "not external wall-meter; actually includes wall overhead",
            }
        )

    # Legacy observatory rejects bool/non-int active_workloads_count
    for bad_wl in (True, False, "3", -1, 1.5):
        with pytest.raises(ContractValidationError):
            adapt_observatory_snapshot(
                {
                    "schema_version": "boylenet.observatory.public_snapshot.v0",
                    "cluster_utilization_pct": 50,
                    "active_workloads_count": bad_wl,
                }
            )


# Hand-written synthetic receipts in shapes the adapters accept; no value is a measurement.
_SYNTHETIC_RECEIPTS: dict[str, dict[str, Any]] = {
    "atlas_cluster": {
        "schema_version": "atlas.v1",
        "manifest_type": "cluster",
        "provenance": "SYNTHETIC_ILLUSTRATIVE_EXAMPLE",
        "cluster_id": "example-cluster",
        "captured_at_utc": "2026-12-25T05:00:00Z",
        "nodes": [
            {"node_id": "node-a", "cpu": {"is_hybrid": True, "total_logical_processors": 14}},
            {"node_id": "node-b", "cpu": {"is_hybrid": False, "total_logical_processors": 32}},
        ],
        "inter_node_links": [{"from_node": "node-a", "to_node": "node-b", "nominal_gbps": 25.0}],
    },
    "grid_policy": {
        "schema_version": "1.0.0",
        "policy_id": "example-dual-circuit",
        "defaults": {"shadow_mode": True},
        "circuits": [
            {"id": "circuit_a_15a", "rated_amps": 15.0, "unmeasured_allowance_w": 50.0},
            {"id": "circuit_b_20a", "rated_amps": 20.0, "unmeasured_allowance_w": 50.0},
        ],
        "nodes": [
            {
                "id": "node_build_1",
                "circuit_id": "circuit_b_20a",
                "ups_id": "ups_secondary_1500va",
            },
            {"id": "node_edge_1", "circuit_id": "circuit_a_15a", "ups_id": "ups_primary_1500va"},
        ],
        "workload_classes": [{"id": "rust_compile_heavy", "base_delta_w": 260.0}],
    },
    "bench": {
        "schema_version": "boylenet-bench/v1",
        "run_id": "example-run-01",
        "created_utc": "2026-12-25T05:00:00Z",
        "metadata": {"synthetic": True},
        "trials": [
            {
                "status": "ok",
                "duration_s": 2.0,
                "rapl_power": {
                    "meter_source": "rapl_pkg",
                    "includes_wall_overhead": False,
                    "mean_power_w": 40.0,
                },
            }
        ],
    },
    "fabric": {
        "schema": "fabric.dual_t4_gpu_codec_ab.v1",
        "mode": "synthetic",
        "gpu_touched": False,
        "model_profile": "example-codec-ab",
        "codec_backend": "reference-cpu",
        "results": [{"trial": 1, "ms": 2.0}],
    },
    "triad": {
        "schema_version": 1,
        "date": "2026-12-25",
        "platform": "Synthetic Hybrid SoC",
        "synthetic": True,
        "meter_methodology": "RAPL counters. These are NOT external wall-meter measurements.",
        "derived_comparisons": {
            "npu_vs_cpu_minilm_fp32": {"npu_total_pkg_w": 15.0, "speedup_ratio": 1.0}
        },
    },
    "multipath_asym": {
        "schema": "netns-asym-bench-v1",
        "synthetic": True,
        "measured": False,
        "results": [{"scheduler": "blest", "mbps": 900.0}],
    },
    "multipath_4modes": {
        "schema": "boylenet.multipath.netns_inverted_and_4modes.v1",
        "synthetic": True,
        "measured": False,
        "timestamp_utc": "2026-12-25T05:00:00Z",
        "joined_mp_join_verified_runs": [{"id": 1}],
        "extended_suite_runs": [{"id": 2}],
    },
    "turing": {
        "device": "Synthetic Turing GPU",
        "compute_capability": "7.5",
        "synthetic": True,
        "qwen3_1_7b_e2e": {"tok_s": 50.0},
    },
}


def test_synthetic_receipt_fixtures_adapt_without_mutating_input() -> None:
    """Every synthetic receipt fixture adapts through its adapter and is left unmodified."""
    fixtures = copy.deepcopy(_SYNTHETIC_RECEIPTS)

    assert adapt_atlas_manifest(fixtures["atlas_cluster"]).source_schema == "atlas.v1"
    grid_policy = fixtures["grid_policy"]
    assert adapt_grid_policy(grid_policy).execution_mode == "simulation_only"

    job = {
        "job_id": "example-sim-01",
        "node_id": "node_build_1",
        "workload_class": "rust_compile_heavy",
        "count": 1,
    }
    telem = {
        "ups": {
            "ups_primary_1500va": {"realpower_w": 185.0},
            "ups_secondary_1500va": {"realpower_w": 230.0},
        }
    }
    job_before, telem_before = copy.deepcopy(job), copy.deepcopy(telem)
    admission = simulate_dry_run_admission(grid_policy, job, telem)
    assert admission.decision == "ADMIT_SIMULATED"
    assert admission.projected_w == 540.0  # 50 unmeasured + 230 ups + 260 base_delta_w
    assert admission.effective_cap_w == 1920.0  # 20 A * 120 V * 0.80
    assert admission.receipt.timestamp_utc is None
    assert (job, telem) == (job_before, telem_before)

    assert adapt_bench_receipt(fixtures["bench"]).source_schema == "boylenet-bench/v1"
    assert (
        adapt_fabric_receipt(fixtures["fabric"]).source_schema == "fabric.dual_t4_gpu_codec_ab.v1"
    )
    assert adapt_triad_receipt(fixtures["triad"]).schema_generation == "current_v1"
    assert adapt_multipath_receipt(fixtures["multipath_asym"]).legacy_adapted is True
    assert (
        adapt_multipath_receipt(fixtures["multipath_4modes"]).schema_generation == "current_v1"
    )
    assert adapt_turing_receipt(fixtures["turing"]).legacy_adapted is True

    assert fixtures == _SYNTHETIC_RECEIPTS
