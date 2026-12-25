"""End-to-end integrated ecosystem pipeline + ClientVerifier + cross-check tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from boylenet_ecosystem.adapters import (
    ATLAS_CAPABILITY,
    GRID_CAPABILITY,
    ClientState,
    DataMode,
    build_public_snapshot_v1,
    verify_public_snapshot,
)
from boylenet_ecosystem.opsec import assert_opsec_clean
from boylenet_ecosystem.pipeline import run_demo_pipeline
from boylenet_ecosystem.strict_json import canonical_dumps, strict_dumps


def test_integrated_pipeline_e2e_no_peers_and_with_manifests(tmp_path: Path) -> None:
    # 1. Completely standalone (no peers installed, no manifest dir)
    result = run_demo_pipeline(entry_points_fn=lambda _g: ())
    assert result["pipeline_status"] == "PASS"
    assert result["atlas"]["producer"] == "boylenet-atlas"
    assert result["atlas"]["schema_generation"] == "current_v1"
    assert all(d["status"] == "COULD_NOT_LOOK" for d in result["discovery"])
    assert result["grid_admission"]["decision"] == "ADMIT_SIMULATED"
    assert result["bench_bundle_validation"]["valid"] is True
    assert result["bench_bundle_validation"]["receipt_count"] == 6
    assert result["bench_bundle_validation"]["silicon_meter_readings"] >= 3
    assert result["bench_bundle_validation"]["wall_meter_readings"] >= 2

    snap = result["observatory_snapshot"]
    assert snap["schema_version"] == "boylenet.observatory.public_snapshot.v1"
    assert len(snap) == 14
    assert snap["data_mode"] == "SIMULATED"

    cv = result["client_verification"]
    assert cv["state"] == "ACTIVE"
    assert cv["is_fresh"] is True
    assert cv["reason"] == "verified"
    assert cv["data_mode"] == "SIMULATED"

    assert_opsec_clean(strict_dumps(result), label="e2e_result")

    # 2. With manifest dir providing Atlas and Grid capabilities
    mdir = tmp_path / "caps"
    mdir.mkdir()
    (mdir / "atlas.json").write_text(strict_dumps(ATLAS_CAPABILITY.to_dict()), encoding="utf-8")
    (mdir / "grid.json").write_text(strict_dumps(GRID_CAPABILITY.to_dict()), encoding="utf-8")

    result2 = run_demo_pipeline(manifest_dir=mdir, entry_points_fn=lambda _g: ())
    disc_map = {d["project_id"]: d["status"] for d in result2["discovery"]}
    assert disc_map["boylenet-atlas"] == "DISCOVERED"
    assert disc_map["boylenet-grid"] == "DISCOVERED"
    assert disc_map["bulk-downloader"] == "COULD_NOT_LOOK"


def test_client_verifier_fail_closed_matrix() -> None:
    pub_epoch = 1_798_174_800
    snap = build_public_snapshot_v1(
        published_epoch=pub_epoch,
        data_mode="SIMULATED",
        aggregate_fabric_gbps=1.4,
    )
    raw = canonical_dumps(snap)

    ok = verify_public_snapshot(raw, now_epoch=pub_epoch + 60)
    assert ok.state == ClientState.ACTIVE
    assert ok.is_fresh is True
    assert ok.data_mode == DataMode.SIMULATED

    # Stale after freshness_ttl_seconds (180s)
    stale = verify_public_snapshot(raw, now_epoch=pub_epoch + 240)
    assert stale.state == ClientState.STALE
    assert stale.is_fresh is False
    assert stale.snapshot is None

    # Future skew beyond max_clock_skew_seconds (30s)
    future = verify_public_snapshot(raw, now_epoch=pub_epoch - 60)
    assert future.state == ClientState.OFFLINE
    assert future.reason == "future_timestamp_skew"

    # Rollback detected
    rollback = verify_public_snapshot(
        raw,
        now_epoch=pub_epoch + 60,
        last_seen_published_epoch=pub_epoch + 60,
    )
    assert rollback.state == ClientState.OFFLINE
    assert rollback.reason == "rollback_detected"

    # Extra key rejected (strict allowlist)
    extra = dict(snap)
    extra["node_id"] = "leak-01"
    assert (
        verify_public_snapshot(canonical_dumps(extra), now_epoch=pub_epoch + 60).state
        == ClientState.OFFLINE
    )

    # Tampered SHA-256 rejected
    tampered = dict(snap)
    tampered["snapshot_sha256"] = "a" * 64
    assert (
        verify_public_snapshot(canonical_dumps(tampered), now_epoch=pub_epoch + 60).state
        == ClientState.OFFLINE
    )

    # Duplicate key rejected
    dup_raw = '{"snapshot_id":"x","snapshot_id":"y"}'
    assert verify_public_snapshot(dup_raw, now_epoch=pub_epoch + 60).state == ClientState.OFFLINE

    # OPSEC leak rejected
    leaked_ip = "192." + "168.1.5"
    opsec_bad = verify_public_snapshot(f'{{"leak":"{leaked_ip}"}}', now_epoch=pub_epoch + 60)
    assert opsec_bad.state == ClientState.OFFLINE
    assert opsec_bad.reason == "opsec_gate_rejected"


def test_r3_verify_public_snapshot_fail_closed_untrusted_edge_payloads() -> None:
    """Opus B2 + Neon B1/B2: huge ints, lone surrogates, and unexpected errors -> OFFLINE."""
    pub_epoch = 1_798_174_800
    snap = build_public_snapshot_v1(published_epoch=pub_epoch, data_mode="SIMULATED")

    # 400-digit integer in aggregate_fabric_gbps (overflows float)
    big_400 = dict(snap)
    big_400["aggregate_fabric_gbps"] = 10**400
    raw_400 = canonical_dumps(big_400)
    assert len(raw_400) < 16384
    assert verify_public_snapshot(raw_400, now_epoch=pub_epoch + 60).state == ClientState.OFFLINE
    assert verify_public_snapshot(big_400, now_epoch=pub_epoch + 60).state == ClientState.OFFLINE

    # 5000-digit integer (exceeds Python int_max_str_digits)
    raw_5000 = '{"aggregate_fabric_gbps":' + ("9" * 5000) + "}"
    assert len(raw_5000) < 16384
    assert verify_public_snapshot(raw_5000, now_epoch=pub_epoch + 60).state == ClientState.OFFLINE

    # Lone surrogate (raw str and JSON-escaped)
    assert verify_public_snapshot('{"a":"\ud800"}', now_epoch=pub_epoch + 60).state == (
        ClientState.OFFLINE
    )
    assert verify_public_snapshot('{"a":"\\ud800"}', now_epoch=pub_epoch + 60).state == (
        ClientState.OFFLINE
    )

    # Unexpected type in last_seen_published_epoch falls through safely to OFFLINE
    bad_last = verify_public_snapshot(
        canonical_dumps(snap),
        now_epoch=pub_epoch + 60,
        last_seen_published_epoch="not-an-int",  # type: ignore[arg-type]
    )
    assert bad_last.state == ClientState.OFFLINE


def test_r3_build_public_snapshot_rejects_bool_overflow_and_empty_layers() -> None:
    """Helium B3 + Opus A6: strict numeric checks and no silent empty layer_activity default."""
    from boylenet_ecosystem.contracts import ContractValidationError

    pub_epoch = 1_798_174_800
    for kw in (
        {"published_epoch": True},
        {"published_epoch": pub_epoch, "min_delay_seconds": True},
        {"published_epoch": pub_epoch, "freshness_ttl_seconds": False},
        {"published_epoch": pub_epoch, "cluster_utilization_pct": True},
        {"published_epoch": pub_epoch, "power_envelope_pct": True},
        {"published_epoch": pub_epoch, "aggregate_envelope_w": True},
        {"published_epoch": pub_epoch, "active_workloads_count": False},
        {"published_epoch": pub_epoch, "aggregate_fabric_gbps": True},
        {"published_epoch": pub_epoch, "power_envelope_pct": 10**400},
        {"published_epoch": pub_epoch, "aggregate_envelope_w": 10**400},
        {"published_epoch": pub_epoch, "aggregate_fabric_gbps": 10**400},
        {"published_epoch": pub_epoch, "layer_activity": {}},
    ):
        with pytest.raises(ContractValidationError):
            build_public_snapshot_v1(**kw)


def test_public_snapshot_cross_verifies_with_real_observatory_verifier() -> None:
    """Confirm bit-for-bit JCS ID/SHA-256 interop with staging boylenet-observatory-pub."""
    staging_env = os.environ.get("BOYLENET_STAGING_DIR")
    obs_src = (
        Path(staging_env) / "boylenet-observatory-pub" / "src" if staging_env else None
    )
    if obs_src is None or not obs_src.is_dir():
        pytest.skip("staging boylenet-observatory-pub absent (set BOYLENET_STAGING_DIR)")

    sys.path.insert(0, str(obs_src))
    try:
        from boylenet_observatory_pub.client_verifier import (  # type: ignore[import-not-found]
            verify_snapshot as real_verify_snapshot,
        )
    finally:
        sys.path.remove(str(obs_src))

    pub_epoch = 1_798_174_800
    for gbps in (0.3, 1.4, 4.3, 14.0):
        snap = build_public_snapshot_v1(
            published_epoch=pub_epoch,
            data_mode="SIMULATED",
            aggregate_fabric_gbps=gbps,
        )
        res = real_verify_snapshot(canonical_dumps(snap), now_epoch=pub_epoch + 60)
        assert res.state == "ACTIVE", f"real verifier rejected gbps={gbps}: {res.reason}"
        assert res.is_fresh is True
        assert res.reason == "verified"
