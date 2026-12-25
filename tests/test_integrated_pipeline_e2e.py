"""End-to-end integrated ecosystem pipeline + ClientVerifier + cross-check tests."""

from __future__ import annotations

import hashlib
import json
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


def test_verify_public_snapshot_fail_closed_untrusted_edge_payloads() -> None:
    """Untrusted payloads (huge ints, lone surrogates, unexpected types) -> OFFLINE."""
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


def test_build_public_snapshot_rejects_bool_overflow_and_empty_layers() -> None:
    """Strict numeric checks and no silent default for an empty layer_activity."""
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


def _reference_verify_snapshot(raw: str) -> bool:
    """Recompute both digests from the wire text using only stdlib ``json`` and ``hashlib``.

    Deliberately shares no code with ``boylenet_ecosystem`` so the two can disagree.
    """

    def _digest(body: dict[str, object]) -> str:
        wire = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(wire.encode("ascii")).hexdigest()

    body = json.loads(raw)
    claimed_sha = body.pop("snapshot_sha256")
    if _digest(body) != claimed_sha:
        return False
    claimed_id = body.pop("snapshot_id")
    compact = body["published_utc"].replace("-", "").replace(":", "")[:13] + "Z"
    return bool(claimed_id == f"pub-{compact}-{_digest(body)[:12]}")


@pytest.mark.parametrize("gbps", [0.3, 1.4, 4.3, 14.0])
def test_public_snapshot_cross_verifies_with_independent_reference_verifier(gbps: float) -> None:
    """Built snapshots satisfy an independent ID/SHA-256 verifier as well as the package one.

    This checks the in-repo wire construction; it does not test interop with another repository.
    """
    pub_epoch = 1_798_174_800
    snap = build_public_snapshot_v1(
        published_epoch=pub_epoch,
        data_mode="SIMULATED",
        aggregate_fabric_gbps=gbps,
    )
    raw = canonical_dumps(snap)
    assert _reference_verify_snapshot(raw) is True

    res = verify_public_snapshot(raw, now_epoch=pub_epoch + 60)
    assert res.state == ClientState.ACTIVE, f"verifier rejected gbps={gbps}: {res.reason}"
    assert res.is_fresh is True
    assert res.reason == "verified"

    # Negative control: both verifiers reject the same altered body
    altered = canonical_dumps(dict(snap, active_workloads_count=999))
    assert _reference_verify_snapshot(altered) is False
    assert verify_public_snapshot(altered, now_epoch=pub_epoch + 60).state == ClientState.OFFLINE


def test_public_snapshot_matches_golden_wire_vector() -> None:
    """Pin the exact wire bytes; both digests below were derived with coreutils ``sha256sum``."""
    golden = (
        '{"active_workloads_count":4,"aggregate_envelope_w":1000,"aggregate_fabric_gbps":1.4,'
        '"cluster_utilization_pct":42,"data_mode":"SIMULATED","freshness_ttl_seconds":180,'
        '"layer_activity":{"l1":"ACTIVE","l2":"ACTIVE","l3":"ACTIVE","l4":"ACTIVE"},'
        '"min_delay_seconds":300,"power_envelope_pct":35,'
        '"published_utc":"2026-12-25T05:00:00Z",'
        '"schema_version":"boylenet.observatory.public_snapshot.v1",'
        '"snapshot_id":"pub-20261225T0500Z-2b376826d57d",'
        '"snapshot_sha256":"1eb8accf31ca4d9c37e8d9b522b17ca50a9cd6f6f5266305d3f8d61264add7d4",'
        '"status":"ACTIVE"}'
    )
    snap = build_public_snapshot_v1(published_epoch=1_798_174_800, aggregate_fabric_gbps=1.4)
    assert canonical_dumps(snap) == golden
