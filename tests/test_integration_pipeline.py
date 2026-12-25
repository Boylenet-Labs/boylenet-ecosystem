"""Cross-repo integration benchmark: standalone and integrated five-project pipeline.

Stage arithmetic is checked against hand-computed values on a small synthetic
cluster, so the expected numbers here are derived independently of the package.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import textwrap
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from boylenet_ecosystem.cli import main as cli_main
from boylenet_ecosystem.contracts import ContractValidationError, SafetyViolationError
from boylenet_ecosystem.integration_contracts import (
    FAMILY_PEERS,
    INTEGRATION_FAMILIES,
    MAX_LIST_ITEMS,
    MAX_WORKLOADS,
    read_contract,
    schema_version_for,
)
from boylenet_ecosystem.integration_fixtures import (
    DEFAULT_SEED,
    DeterministicStream,
    build_reference_documents,
)
from boylenet_ecosystem.integration_pipeline import (
    INTEGRATION_ENTRY_POINT_GROUP,
    STAGE_ORDER,
    evaluate_atlas,
    evaluate_grid,
    evaluate_placement,
    evaluate_turing,
    run_integration_pipeline,
    verify_bench_manifest,
)
from boylenet_ecosystem.strict_json import strict_dumps, strict_loads

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
GENERIC_HOSTS = {f"node-{i:02d}" for i in range(1, 9)} | {f"hv-{i:02d}" for i in range(1, 5)}


def _no_entry_points(_group: str) -> Iterable[Any]:
    return ()


def _run(**kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("entry_points_fn", _no_entry_points)
    return run_integration_pipeline(**kwargs)


def _peer_docs(version: int = 2, seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    return build_reference_documents(seed, version=version, as_peers=True)


def _chain(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {link["stage"]: link for link in result["manifest"]["stage_chain"]}


def _pins(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {pin["family"]: pin for pin in result["manifest"]["contract_pins"]}


def _doc(family: str, body: dict[str, Any], critical: Iterable[str] = ()) -> dict[str, Any]:
    return {
        "schema_version": schema_version_for(family, 2),
        "producer": FAMILY_PEERS[family][0],
        "synthetic": True,
        "critical_extensions": list(critical),
        "body": body,
    }


def _mini_docs() -> dict[str, dict[str, Any]]:
    """A two-node cluster with round numbers, small enough to evaluate by hand."""
    atlas = {
        "cluster_id": "mini",
        "devices": [
            {
                "device_id": "gpu",
                "kind": "gpu_sm75",
                "peak_gflops": {"fp32": 1000.0, "fp16": 1000.0},
                "mem_bandwidth_gbs": 100.0,
                "active_power_w": 100.0,
                "idle_power_w": 20.0,
                "tensor_core_gflops": {"fp16": 8000.0},
                "memory_gb": 16.0,
            },
            {
                "device_id": "cpu",
                "kind": "cpu_hybrid",
                "peak_gflops": {"fp32": 100.0},
                "mem_bandwidth_gbs": 50.0,
                "active_power_w": 5.0,
                "idle_power_w": 1.0,
                "tensor_core_gflops": {},
                "memory_gb": 64.0,
            },
        ],
        "nodes": [
            {
                "node_id": "hv-01",
                "circuit_id": "c20",
                "device_ids": ["gpu"],
                "platform_idle_w": 50.0,
            },
            {
                "node_id": "node-01",
                "circuit_id": "c15",
                "device_ids": ["cpu"],
                "platform_idle_w": 10.0,
            },
        ],
        "circuits": [
            {
                "circuit_id": "c15",
                "rated_amps": 15.0,
                "nominal_voltage_v": 120.0,
                "continuous_load_factor": 0.8,
            },
            {
                "circuit_id": "c20",
                "rated_amps": 20.0,
                "nominal_voltage_v": 120.0,
                "continuous_load_factor": 0.8,
            },
        ],
        "model_profiles": [
            {
                "model_id": "moe",
                "total_params_b": 30.0,
                "active_params_b": 3.0,
                "bits_per_weight": 4.0,
            }
        ],
    }
    grid = {
        "simulation_only": True,
        "speculative_credit_w": 0.0,
        "circuit_baseline_w": {"c15": 1000.0, "c20": 1000.0},
        "unmeasured_allowance_w": 20.0,
        "thermal": {
            "inlet_c": 25.0,
            "limit_c": 90.0,
            "guard_band_c": 10.0,
            "theta_c_per_w": {"gpu_sm75": 0.5, "cpu_hybrid": 1.0, "npu": 1.0},
        },
        "transient_margin_w": 0.0,
        "ambient_derate_factor": 1.0,
    }
    turing = {
        "kernels": [
            {
                "kernel_id": "dense",
                "flops": 8.0e12,
                "bytes": 1.0e9,
                "precision": "fp16",
                "tensor_core_fraction": 1.0,
            },
            {
                "kernel_id": "mixed",
                "flops": 8.0e12,
                "bytes": 1.0e9,
                "precision": "fp16",
                "tensor_core_fraction": 0.5,
            },
            {
                "kernel_id": "membound",
                "flops": 1.0e9,
                "bytes": 1.0e12,
                "precision": "fp16",
                "tensor_core_fraction": 1.0,
            },
            {
                "kernel_id": "scalar",
                "flops": 1.0e12,
                "bytes": 1.0e9,
                "precision": "fp32",
                "tensor_core_fraction": 1.0,
            },
        ],
        "min_hybrid_speedup": 1.05,
    }
    placement = {
        "paths": [
            {
                "path_id": "p1",
                "bandwidth_gbps": 8.0,
                "latency_ms": 1.0,
                "node_ids": ["hv-01", "node-01"],
                "nj_per_bit": 1.0,
            },
            {
                "path_id": "p2",
                "bandwidth_gbps": 2.0,
                "latency_ms": 3.0,
                "node_ids": ["hv-01", "node-01"],
                "nj_per_bit": 2.0,
            },
        ],
        "weights": {"latency": 1.0, "joule": 1.0},
        "multipath_mode": "single_best",
    }
    bench = {
        "seed": 7,
        "workloads": [
            {"workload_id": "w-scalar", "kernel_id": "scalar", "calls": 2, "payload_mb": 1000.0},
            {"workload_id": "w-dense", "kernel_id": "dense", "calls": 10, "payload_mb": 0.0},
        ],
        "pinned_result_sha256": None,
    }
    return {
        "atlas_capability": _doc("atlas_capability", atlas),
        "grid_envelope": _doc("grid_envelope", grid),
        "turing_kernels": _doc("turing_kernels", turing),
        "placement_profile": _doc("placement_profile", placement),
        "bench_plan": _doc("bench_plan", bench),
    }


def _bodies(docs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {family: read_contract(doc, family=family).body for family, doc in docs.items()}


def _reference_sha256(value: Any) -> str:
    """Canonical SHA-256 using only stdlib ``json``/``hashlib`` (whole floats print as ints)."""

    def normalize(item: Any) -> Any:
        if isinstance(item, float) and item.is_integer():
            return int(item)
        if isinstance(item, dict):
            return {key: normalize(sub) for key, sub in item.items()}
        if isinstance(item, list):
            return [normalize(sub) for sub in item]
        return item

    wire = json.dumps(normalize(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode("ascii")).hexdigest()


# ------------------------------------------------------------------------ standalone mode


def test_standalone_pipeline_runs_all_five_stages_on_builtin_reference() -> None:
    result = _run()
    manifest = result["manifest"]
    assert result["pipeline_status"] == manifest["pipeline_status"] == "PASS"
    assert (manifest["requested_mode"], manifest["mode"]) == ("auto", "standalone")
    assert [link["stage"] for link in manifest["stage_chain"]] == list(STAGE_ORDER)
    assert all(link["status"] == "OK" for link in manifest["stage_chain"])
    assert all(result["stages"][stage] is not None for stage in STAGE_ORDER)

    report = result["capability_report"]
    assert [stage["stage"] for stage in report["stages"]] == list(STAGE_ORDER)
    for stage in report["stages"]:
        assert stage["peer_status"] == "COULD_NOT_LOOK"
        assert stage["source"] == "builtin_reference"
        assert stage["reason"] == "peer_document_absent"
        assert stage["peers"] == list(FAMILY_PEERS[stage["family"]])
        assert (stage["document_version"], stage["compat"]) == (2, "exact")
    assert len(report["degradations"]) == 5
    assert all("built-in synthetic reference" in note for note in report["degradations"])
    assert report["peer_capabilities"]
    assert all(peer["status"] == "COULD_NOT_LOOK" for peer in report["peer_capabilities"])

    for pin in manifest["contract_pins"]:
        assert pin["source"] == "builtin_reference"
        assert pin["peer_status"] == "COULD_NOT_LOOK"
    assert manifest["result"]["placed_count"] == manifest["result"]["workload_count"] == 6
    assert manifest["result"]["sm75_regime_counts"] == {"SIMT": 2, "WMMA": 2, "HYBRID": 1}
    assert manifest["pin_status"] == "UNPINNED"


def test_standalone_degrades_gracefully_whatever_the_peer_lookup_does(tmp_path: Path) -> None:
    """Absent or unusable peer sources never crash; they are reported per stage."""

    def exploding_entry_points(_group: str) -> Iterable[Any]:
        raise RuntimeError("metadata backend unavailable")

    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    baseline = _run()["manifest"]["result_sha256"]

    cases: list[tuple[dict[str, Any], str]] = [
        ({"payload_dir": tmp_path / "missing"}, "payload_dir_not_a_directory"),
        ({"payload_dir": not_a_dir}, "payload_dir_not_a_directory"),
        ({"payload_dir": empty_dir}, "payload_file_absent"),
        ({"documents": {}}, "peer_document_absent"),
        ({"documents": dict.fromkeys(INTEGRATION_FAMILIES)}, "peer_document_absent"),
        (
            {"entry_points_fn": exploding_entry_points},
            "entry_point_enumeration_failed:RuntimeError",
        ),
    ]
    for kwargs, reason in cases:
        result = _run(**kwargs)
        assert result["pipeline_status"] == "PASS"
        assert result["manifest"]["mode"] == "standalone"
        assert result["manifest"]["result_sha256"] == baseline
        assert {s["reason"] for s in result["capability_report"]["stages"]} == {reason}
        assert {s["peer_status"] for s in result["capability_report"]["stages"]} == {
            "COULD_NOT_LOOK"
        }


def test_standalone_mode_ignores_peers_entirely() -> None:
    class _Tripwire:
        name = "atlas_capability"

        def load(self) -> Any:
            raise AssertionError("standalone mode must not load peers")

    hostile = {family: "not json" for family in INTEGRATION_FAMILIES}
    result = _run(mode="standalone", documents=hostile, entry_points_fn=lambda _g: [_Tripwire()])
    assert result["pipeline_status"] == "PASS"
    assert result["manifest"]["mode"] == "standalone"
    assert {s["reason"] for s in result["capability_report"]["stages"]} == {
        "standalone_mode_requested"
    }
    assert result["manifest"]["result_sha256"] == _run()["manifest"]["result_sha256"]


def test_pipeline_runs_in_a_fresh_interpreter_with_sibling_imports_blocked(tmp_path: Path) -> None:
    """No sibling project is importable, HOME is empty, and the CLI still passes standalone."""
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(SRC_DIR)!r})
        SIBLINGS = {{"atlas", "grid", "boylenet_bench", "fabric", "triad", "multipath", "turing",
                    "boylenet_multipath", "boylenet_turing", "boylenet_observatory_pub",
                    "bulk_downloader", "boylenet_atlas", "boylenet_grid"}}
        attempts = []

        class Blocker:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".", 1)[0] in SIBLINGS:
                    attempts.append(fullname)
                    raise ModuleNotFoundError(fullname, name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        from boylenet_ecosystem.cli import main
        code = main(["integration-bench", "--json", "--repeat", "2"])
        loaded = sorted(SIBLINGS & {{name.split(".", 1)[0] for name in sys.modules}})
        sys.stderr.write(f"exit={{code}} attempts={{attempts}} loaded={{loaded}}\\n")
        """
    )
    home = tmp_path / "home"
    home.mkdir()
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={"HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1", "PATH": ""},
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "exit=0 attempts=[] loaded=[]" in completed.stderr
    assert "deterministic=true" in completed.stderr
    manifest = strict_loads(completed.stdout)
    assert manifest["pipeline_status"] == "PASS"
    assert manifest["mode"] == "standalone"
    assert manifest["manifest_sha256"] == _run()["manifest"]["manifest_sha256"]


# ------------------------------------------------------------------- integrated pipeline


def test_integrated_pipeline_chains_five_peer_documents() -> None:
    result = _run(documents=_peer_docs(), mode="integrated")
    manifest = result["manifest"]
    assert manifest["pipeline_status"] == "PASS"
    assert (manifest["requested_mode"], manifest["mode"]) == ("integrated", "integrated")
    for pin in manifest["contract_pins"]:
        assert (pin["source"], pin["peer_status"], pin["compat"]) == (
            "explicit_document",
            "DISCOVERED",
            "exact",
        )
    assert result["capability_report"]["degradations"] == []
    # The peers carry the same bodies as the built-in reference, so the figures agree.
    standalone = _run()["manifest"]
    assert manifest["result"] == standalone["result"]
    assert manifest["result_sha256"] == standalone["result_sha256"]
    assert manifest["manifest_sha256"] != standalone["manifest_sha256"]


def test_stage_chain_links_every_stage_to_its_inputs() -> None:
    """Recompute the hash chain with stdlib only, following the documented construction."""
    manifest = _run(documents=_peer_docs(), mode="integrated")["manifest"]
    previous = _reference_sha256(
        {
            "chain": "boylenet.integration.bench_manifest.v1",
            "seed": manifest["seed"],
            "reader_version": manifest["reader_version"],
            "requested_mode": manifest["requested_mode"],
        }
    )
    body_digest = {pin["family"]: pin["body_sha256"] for pin in manifest["contract_pins"]}
    documents = {
        "atlas": ["atlas_capability"],
        "grid": ["grid_envelope", "atlas_capability"],
        "turing": ["turing_kernels", "atlas_capability"],
        "placement": ["placement_profile", "atlas_capability", "bench_plan"],
        "bench": ["bench_plan"],
    }
    upstream = {
        "atlas": [],
        "grid": ["atlas"],
        "turing": ["atlas"],
        "placement": ["atlas", "grid", "turing"],
        "bench": ["atlas", "grid", "turing", "placement"],
    }
    outputs: dict[str, str] = {}
    for link in manifest["stage_chain"]:
        stage = link["stage"]
        assert link["input_sha256"] == _reference_sha256(
            {
                "documents": {family: body_digest[family] for family in documents[stage]},
                "upstream": {up: outputs[up] for up in upstream[stage]},
            }
        )
        outputs[stage] = link["output_sha256"]
        previous = _reference_sha256(
            {
                "previous": previous,
                "stage": stage,
                "status": link["status"],
                "input_sha256": link["input_sha256"],
                "output_sha256": link["output_sha256"],
            }
        )
        assert link["chain_sha256"] == previous
    assert manifest["chain_head_sha256"] == previous
    assert manifest["result_sha256"] == _reference_sha256(
        {
            "result": manifest["result"],
            "stage_outputs": {stage: outputs[stage] for stage in STAGE_ORDER[:-1]},
        }
    )
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    assert manifest["manifest_sha256"] == _reference_sha256(body)


def test_stage_reports_hash_to_the_chain_outputs() -> None:
    result = _run()
    for link in result["manifest"]["stage_chain"]:
        assert link["output_sha256"] == _reference_sha256(result["stages"][link["stage"]])


def test_partial_mode_mixes_peer_and_builtin_documents() -> None:
    peers = _peer_docs()
    supplied = {family: peers[family] for family in ("atlas_capability", "grid_envelope")}
    result = _run(documents=supplied)
    assert result["pipeline_status"] == "PASS"
    assert result["manifest"]["mode"] == "partial"
    sources = {family: pin["source"] for family, pin in _pins(result).items()}
    assert sources == {
        "atlas_capability": "explicit_document",
        "grid_envelope": "explicit_document",
        "turing_kernels": "builtin_reference",
        "placement_profile": "builtin_reference",
        "bench_plan": "builtin_reference",
    }
    assert len(result["capability_report"]["degradations"]) == 3

    required = _run(documents=supplied, mode="integrated")
    assert required["pipeline_status"] == "FAIL_CLOSED"
    chain = _chain(required)
    assert chain["atlas"]["status"] == chain["grid"]["status"] == "OK"
    assert chain["turing"]["status"] == "FAIL_CLOSED"
    assert chain["turing"]["reason"] == (
        "integrated_mode_requires_peer_document:peer_document_absent"
    )
    assert _pins(required)["turing_kernels"]["source"] == "none"


class _FakeEntryPoint:
    def __init__(self, name: str, loader: Any) -> None:
        self.name = name
        self._loader = loader

    def load(self) -> Any:
        if isinstance(self._loader, Exception):
            raise self._loader
        return self._loader


def test_peer_documents_from_payload_dir_and_entry_points_with_precedence(tmp_path: Path) -> None:
    peers = _peer_docs()
    payload_dir = tmp_path / "peers"
    payload_dir.mkdir()
    for family in ("atlas_capability", "grid_envelope", "turing_kernels"):
        (payload_dir / f"{family}.json").write_text(strict_dumps(peers[family]), encoding="utf-8")
    seen_groups: list[str] = []

    def entry_points(group: str) -> Iterable[Any]:
        seen_groups.append(group)
        if group != INTEGRATION_ENTRY_POINT_GROUP:
            return ()
        return [
            _FakeEntryPoint("placement_profile", lambda: peers["placement_profile"]),
            _FakeEntryPoint("bench_plan", peers["bench_plan"]),
            # Lower precedence than the payload dir, so this must never be loaded.
            _FakeEntryPoint("turing_kernels", AssertionError("shadowed entry point was loaded")),
            _FakeEntryPoint("not_a_family", AssertionError("unknown entry point was loaded")),
        ]

    result = _run(
        documents={"atlas_capability": peers["atlas_capability"]},
        payload_dir=payload_dir,
        entry_points_fn=entry_points,
        mode="integrated",
    )
    assert result["pipeline_status"] == "PASS"
    assert INTEGRATION_ENTRY_POINT_GROUP in seen_groups
    sources = {family: pin["source"] for family, pin in _pins(result).items()}
    assert sources == {
        "atlas_capability": "explicit_document",
        "grid_envelope": "payload_dir",
        "turing_kernels": "payload_dir",
        "placement_profile": "entry_point",
        "bench_plan": "entry_point",
    }


def test_optional_entry_point_import_failure_degrades_but_other_failures_reject() -> None:
    peers = _peer_docs()

    def entry_points(group: str) -> Iterable[Any]:
        if group != INTEGRATION_ENTRY_POINT_GROUP:
            return ()
        return [
            _FakeEntryPoint("atlas_capability", ModuleNotFoundError("optional peer missing")),
            _FakeEntryPoint("turing_kernels", RuntimeError("peer adapter crashed")),
            _FakeEntryPoint("placement_profile", lambda: peers["placement_profile"]),
            _FakeEntryPoint("placement_profile", lambda: peers["placement_profile"]),
        ]

    result = _run(entry_points_fn=entry_points)
    pins = _pins(result)
    chain = _chain(result)
    # Missing optional import: absent, so the built-in reference stands in.
    assert pins["atlas_capability"]["source"] == "builtin_reference"
    assert pins["atlas_capability"]["peer_status"] == "COULD_NOT_LOOK"
    assert pins["atlas_capability"]["reason"] == "optional_import_unavailable:ModuleNotFoundError"
    assert chain["atlas"]["status"] == "OK"
    # A crashing or ambiguous provider is present-but-broken: rejected, never replaced.
    assert pins["turing_kernels"]["peer_status"] == "REJECTED"
    assert pins["turing_kernels"]["reason"] == "entry_point_load_failed:RuntimeError"
    assert chain["turing"]["status"] == "FAIL_CLOSED"
    assert pins["placement_profile"]["peer_status"] == "REJECTED"
    assert pins["placement_profile"]["reason"] == "duplicate_entry_point"
    assert result["pipeline_status"] == "FAIL_CLOSED"


# ------------------------------------------------------------------------ stage: atlas


def test_atlas_reports_15a_and_20a_continuous_limits() -> None:
    report = _run()["stages"]["atlas"]
    caps = {c["circuit_id"]: c["continuous_cap_w"] for c in report["circuits"]}
    assert caps == {"circuit-15a": 1440.0, "circuit-20a": 1920.0}  # 80 % of 15 A / 20 A at 120 V
    hosts = {node_id for circuit in report["circuits"] for node_id in circuit["node_ids"]}
    assert hosts == GENERIC_HOSTS
    by_id = {device["device_id"]: device for device in report["devices"]}
    assert by_id["sm75-turing-16g"]["kind"] == "gpu_sm75"
    assert by_id["sm75-turing-16g"]["tensor_core_precisions"] == ["fp16", "int8"]
    assert by_id["arrow-lake-hybrid-cpu"]["tensor_core_precisions"] == []
    assert report["model_ids"] == ["moe-30b-a3b-q4"]

    mini = evaluate_atlas(_bodies(_mini_docs())["atlas_capability"])
    assert [(c["circuit_id"], c["continuous_cap_w"], c["idle_w"]) for c in mini["circuits"]] == [
        ("c15", 1440.0, 11.0),
        ("c20", 1920.0, 70.0),
    ]


# ------------------------------------------------------------------------- stage: grid


def test_grid_envelope_matches_hand_computed_power_and_thermal_figures() -> None:
    bodies = _bodies(_mini_docs())
    report = evaluate_grid(bodies["atlas_capability"], bodies["grid_envelope"])
    assert report["simulation_only"] is True
    assert report["speculative_credit_w"] == 0.0
    assert report["circuits"] == [
        {
            "circuit_id": "c15",
            "baseline_w": 1000.0,
            "reserved_w": 20.0,
            "effective_cap_w": 1440.0,
            "headroom_w": 420.0,
        },
        {
            "circuit_id": "c20",
            "baseline_w": 1000.0,
            "reserved_w": 20.0,
            "effective_cap_w": 1920.0,
            "headroom_w": 900.0,
        },
    ]
    gpu, cpu = report["admissions"]
    assert (gpu["node_id"], gpu["device_id"], gpu["circuit_id"]) == ("hv-01", "gpu", "c20")
    assert (gpu["delta_w"], gpu["projected_w"], gpu["effective_cap_w"]) == (80.0, 1100.0, 1920.0)
    assert (gpu["projected_die_c"], gpu["thermal_ceiling_c"]) == (75.0, 80.0)
    assert (gpu["power_decision"], gpu["thermal_state"], gpu["admissible"]) == (
        "ADMIT_SIMULATED",
        "WITHIN_ENVELOPE",
        True,
    )
    assert (cpu["node_id"], cpu["device_id"], cpu["circuit_id"]) == ("node-01", "cpu", "c15")
    assert (cpu["delta_w"], cpu["projected_w"], cpu["projected_die_c"]) == (4.0, 1024.0, 30.0)
    assert report["admissible_count"] == 2
    assert all(len(entry["receipt_sha256"]) == 64 for entry in report["admissions"])


def test_grid_defers_on_capacity_and_thermal_limits() -> None:
    docs = _mini_docs()
    # Exactly at the cap is admitted; one watt over is deferred.
    docs["grid_envelope"]["body"]["circuit_baseline_w"] = {"c15": 1416.0, "c20": 1821.0}
    bodies = _bodies(docs)
    report = evaluate_grid(bodies["atlas_capability"], bodies["grid_envelope"])
    decisions = {
        a["device_id"]: (a["projected_w"], a["power_decision"]) for a in report["admissions"]
    }
    assert decisions == {"gpu": (1921.0, "DEFER_CAPACITY"), "cpu": (1440.0, "ADMIT_SIMULATED")}
    assert report["admissible_count"] == 1

    docs = _mini_docs()
    docs["grid_envelope"]["body"]["thermal"]["inlet_c"] = 30.5  # GPU die 80.5 C > 80 C ceiling
    bodies = _bodies(docs)
    report = evaluate_grid(bodies["atlas_capability"], bodies["grid_envelope"])
    states = {a["device_id"]: (a["thermal_state"], a["admissible"]) for a in report["admissions"]}
    assert states == {"gpu": ("EXCEEDS_ENVELOPE", False), "cpu": ("WITHIN_ENVELOPE", True)}
    assert all(a["power_decision"] == "ADMIT_SIMULATED" for a in report["admissions"])


def test_grid_tightening_extensions_shrink_the_envelope() -> None:
    docs = _mini_docs()
    docs["grid_envelope"]["body"].update(
        {"transient_margin_w": 400.0, "ambient_derate_factor": 0.75}
    )
    docs["grid_envelope"]["critical_extensions"] = ["ambient_derate_factor", "transient_margin_w"]
    docs["atlas_capability"]["body"]["circuits"][0]["continuous_load_factor"] = 0.7
    docs["atlas_capability"]["critical_extensions"] = ["continuous_load_factor"]
    bodies = _bodies(docs)
    report = evaluate_grid(bodies["atlas_capability"], bodies["grid_envelope"])
    circuits = {c["circuit_id"]: c for c in report["circuits"]}
    assert circuits["c15"]["effective_cap_w"] == pytest.approx(15 * 120 * 0.7 * 0.75)  # 945 W
    assert circuits["c20"]["effective_cap_w"] == pytest.approx(20 * 120 * 0.8 * 0.75)  # 1440 W
    assert circuits["c15"]["reserved_w"] == 420.0
    decisions = {a["device_id"]: a["power_decision"] for a in report["admissions"]}
    assert decisions == {"gpu": "DEFER_CAPACITY", "cpu": "DEFER_CAPACITY"}


def test_grid_stage_refuses_unsafe_or_inconsistent_inputs() -> None:
    bodies = _bodies(_mini_docs())
    for field, value in (("simulation_only", False), ("speculative_credit_w", 25.0)):
        unsafe = dict(bodies["grid_envelope"], **{field: value})
        with pytest.raises(SafetyViolationError):
            evaluate_grid(bodies["atlas_capability"], unsafe)

    for baseline in ({"c15": 1.0}, {"c15": 1.0, "c20": 1.0, "c99": 1.0}):
        mismatched = dict(bodies["grid_envelope"], circuit_baseline_w=baseline)
        with pytest.raises(ContractValidationError, match="circuit_baseline_w"):
            evaluate_grid(bodies["atlas_capability"], mismatched)

    thermal = dict(bodies["grid_envelope"]["thermal"], theta_c_per_w={"npu": 1.0})
    with pytest.raises(ContractValidationError, match="theta_c_per_w"):
        evaluate_grid(bodies["atlas_capability"], dict(bodies["grid_envelope"], thermal=thermal))


def test_reference_grid_admissions_agree_with_independent_arithmetic() -> None:
    docs = build_reference_documents()
    atlas, grid = docs["atlas_capability"]["body"], docs["grid_envelope"]["body"]
    devices = {d["device_id"]: d for d in atlas["devices"]}
    circuit_of = {n["node_id"]: n["circuit_id"] for n in atlas["nodes"]}
    amps = {c["circuit_id"]: c["rated_amps"] for c in atlas["circuits"]}
    report = _run()["stages"]["grid"]
    assert len(report["admissions"]) == 4 + 8 * 2
    for entry in report["admissions"]:
        device = devices[entry["device_id"]]
        circuit_id = circuit_of[entry["node_id"]]
        projected = (
            grid["circuit_baseline_w"][circuit_id]
            + grid["unmeasured_allowance_w"]
            + (device["active_power_w"] - device["idle_power_w"])
        )
        cap = amps[circuit_id] * 120.0 * 0.8
        assert entry["projected_w"] == pytest.approx(projected)
        assert entry["effective_cap_w"] == pytest.approx(cap)
        assert entry["power_decision"] == (
            "ADMIT_SIMULATED" if projected <= cap else "DEFER_CAPACITY"
        )
        assert entry["thermal_state"] == "WITHIN_ENVELOPE"
    deferred = {(a["node_id"], a["device_id"]) for a in report["admissions"] if not a["admissible"]}
    # The saturated 15 A branch can no longer take a CPU, only the low-power NPU.
    assert deferred == {(f"node-{i:02d}", "arrow-lake-hybrid-cpu") for i in range(1, 7)}


# ----------------------------------------------------------------------- stage: turing


def test_turing_roofline_and_regime_selection_match_hand_computed_values() -> None:
    bodies = _bodies(_mini_docs())
    report = evaluate_turing(bodies["atlas_capability"], bodies["turing_kernels"])
    rows = {(r["kernel_id"], r["device_id"]): r for r in report["rooflines"]}
    assert set(rows) == {
        ("dense", "gpu"),
        ("mixed", "gpu"),
        ("membound", "gpu"),
        ("scalar", "gpu"),
        ("scalar", "cpu"),
    }

    # GPU: SIMT peak 1e12 FLOP/s, tensor cores 8e12 FLOP/s, 1e11 B/s -> ridge 10 FLOP/byte.
    dense = rows[("dense", "gpu")]
    assert (dense["regime"], dense["reason"], dense["bound"]) == (
        "WMMA",
        "tensor_core_gain",
        "compute",
    )
    assert dense["seconds_per_call"] == 1.0  # 8e12 FLOP / 8e12 FLOP/s
    assert dense["attainable_gflops"] == 8000.0
    assert dense["speedup_vs_baseline"] == 8.0
    assert dense["arithmetic_intensity_flop_per_byte"] == 8000.0
    assert dense["ridge_intensity_flop_per_byte"] == 10.0

    mixed = rows[("mixed", "gpu")]
    assert (mixed["regime"], mixed["reason"]) == ("HYBRID", "tensor_core_gain")
    assert mixed["seconds_per_call"] == 4.5  # half on tensor cores (0.5 s) + half on SIMT (4 s)
    assert mixed["speedup_vs_baseline"] == pytest.approx(8.0 / 4.5)

    membound = rows[("membound", "gpu")]
    assert (membound["regime"], membound["reason"], membound["bound"]) == (
        "SIMT",
        "tensor_core_gain_below_threshold",
        "memory",
    )
    assert membound["seconds_per_call"] == 10.0  # 1e12 B / 1e11 B/s: tensor cores cannot help
    assert membound["attainable_gflops"] == 0.1
    assert membound["speedup_vs_baseline"] == 1.0

    scalar = rows[("scalar", "gpu")]
    assert (scalar["regime"], scalar["reason"]) == ("SIMT", "precision_not_tensor_core_capable")
    assert scalar["seconds_per_call"] == 1.0
    native = rows[("scalar", "cpu")]
    assert (native["regime"], native["reason"], native["seconds_per_call"]) == (
        "NATIVE",
        "native_roofline",
        10.0,
    )
    assert report["sm75_regime_counts"] == {"SIMT": 2, "WMMA": 1, "HYBRID": 1}


@pytest.mark.parametrize(
    ("fraction", "min_speedup", "regime", "reason"),
    [
        (0.0, 1.05, "SIMT", "kernel_not_tensor_core_eligible"),
        (0.01, 1.05, "SIMT", "tensor_core_gain_below_threshold"),
        (0.5, 1.05, "HYBRID", "tensor_core_gain"),
        (0.999, 1.05, "HYBRID", "tensor_core_gain"),
        (1.0, 1.05, "WMMA", "tensor_core_gain"),
        (1.0, 8.0, "WMMA", "tensor_core_gain"),
        (1.0, 8.01, "SIMT", "tensor_core_gain_below_threshold"),
        (0.5, 2.0, "SIMT", "tensor_core_gain_below_threshold"),
    ],
)
def test_turing_regime_boundaries(
    fraction: float, min_speedup: float, regime: str, reason: str
) -> None:
    docs = _mini_docs()
    docs["turing_kernels"]["body"]["kernels"][0]["tensor_core_fraction"] = fraction
    docs["turing_kernels"]["body"]["min_hybrid_speedup"] = min_speedup
    bodies = _bodies(docs)
    report = evaluate_turing(bodies["atlas_capability"], bodies["turing_kernels"])
    row = next(r for r in report["rooflines"] if r["kernel_id"] == "dense")
    assert (row["regime"], row["reason"]) == (regime, reason)
    # Whatever is selected, the time per call is the independently computed roofline bound.
    simt_s, memory_s = 8.0, 0.01
    mixed_s = max(fraction * 1.0 + (1.0 - fraction) * 8.0, memory_s)
    expected = simt_s if regime == "SIMT" else mixed_s
    assert row["seconds_per_call"] == pytest.approx(expected)
    assert row["seconds_per_call"] <= simt_s


def test_turing_reference_regimes_and_moe_memory_roofline() -> None:
    report = _run()["stages"]["turing"]
    sm75 = {r["kernel_id"]: r for r in report["rooflines"] if r["kind"] == "gpu_sm75"}
    assert {kernel: row["regime"] for kernel, row in sm75.items()} == {
        "gemm-fp16-dense": "WMMA",
        "embed-int8-quant": "WMMA",
        "attn-fp16-mixed": "HYBRID",
        "spmv-fp32-sparse": "SIMT",
        "stream-fp16-membound": "SIMT",
    }
    assert sm75["gemm-fp16-dense"]["speedup_vs_baseline"] == pytest.approx(65000 / 8100)
    assert sm75["gemm-fp16-dense"]["ridge_intensity_flop_per_byte"] == pytest.approx(8100 / 320)
    assert sm75["embed-int8-quant"]["bound"] == "memory"  # tensor cores outrun the memory bus
    assert sm75["spmv-fp32-sparse"]["reason"] == "precision_not_tensor_core_capable"
    assert sm75["stream-fp16-membound"]["reason"] == "tensor_core_gain_below_threshold"
    assert all(r["regime"] == "NATIVE" for r in report["rooflines"] if r["kind"] != "gpu_sm75")

    moe = {entry["device_id"]: entry for entry in report["moe"]}
    assert moe["sm75-turing-16g"]["weights_gb"] == 16.875  # 30e9 params * 4.5 bit / 8
    assert moe["sm75-turing-16g"]["fit"] == "DOES_NOT_FIT"  # 16.875 GB > 16 GB
    assert moe["arrow-lake-hybrid-cpu"]["fit"] == "FITS"
    assert moe["arrow-lake-hybrid-cpu"]["decode_tokens_per_s_upper_bound"] == pytest.approx(
        89.6 / (3.0 * 4.5 / 8.0)
    )

    mini = _bodies(_mini_docs())
    mini_moe = evaluate_turing(mini["atlas_capability"], mini["turing_kernels"])["moe"]
    assert [(m["device_id"], m["fit"], m["weights_gb"]) for m in mini_moe] == [
        ("cpu", "FITS", 15.0),
        ("gpu", "FITS", 15.0),
    ]
    assert mini_moe[1]["decode_tokens_per_s_upper_bound"] == pytest.approx(100.0 / 1.5)


# -------------------------------------------------------------------- stage: placement


def _place(docs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    bodies = _bodies(docs)
    atlas = bodies["atlas_capability"]
    return evaluate_placement(
        atlas,
        bodies["placement_profile"],
        bodies["bench_plan"],
        evaluate_grid(atlas, bodies["grid_envelope"]),
        evaluate_turing(atlas, bodies["turing_kernels"]),
    )


def test_placement_scores_match_hand_computed_latency_and_joules() -> None:
    report = _place(_mini_docs())
    scalar, dense = report["placements"]

    # w-scalar: 2 calls, 1000 MB. Best single path is p1: 1 ms + 8e9 bit / 8e9 bit/s = 1.001 s.
    selected = scalar["selected"]
    assert (selected["node_id"], selected["device_id"], selected["regime"]) == (
        "hv-01",
        "gpu",
        "SIMT",
    )
    assert selected["path_ids"] == ["p1"]
    assert selected["compute_s"] == 2.0
    assert selected["transport_s"] == pytest.approx(1.001)
    assert selected["latency_s"] == pytest.approx(3.001)
    assert selected["joules"] == pytest.approx(100.0 * 2.0 + 8.0)  # device energy + 8e9 bit * 1 nJ
    assert selected["score"] == pytest.approx((1.0 + 208.0 / 108.0) / 2.0)
    runner_up = scalar["runner_up"]
    assert (runner_up["node_id"], runner_up["device_id"], runner_up["regime"]) == (
        "node-01",
        "cpu",
        "NATIVE",
    )
    assert runner_up["latency_s"] == pytest.approx(21.001)
    assert runner_up["joules"] == pytest.approx(5.0 * 20.0 + 8.0)
    assert runner_up["score"] == pytest.approx((21.001 / 3.001 + 1.0) / 2.0)
    assert (scalar["candidates_scored"], scalar["candidates_excluded"]) == (2, {})

    # w-dense: fp16 runs only on the GPU; an empty payload still pays the path latency.
    assert dense["selected"]["regime"] == "WMMA"
    assert dense["selected"]["latency_s"] == pytest.approx(10.001)
    assert dense["selected"]["joules"] == pytest.approx(1000.0)
    assert dense["runner_up"] is None
    assert dense["candidates_excluded"] == {"precision_unsupported": 1}

    assert report["totals"] == {
        "placed": 2,
        "unplaced": 0,
        "latency_s": pytest.approx(13.002),
        "joules": pytest.approx(1208.0),
    }
    # Both workloads share one GPU, so its 80 W delta is counted once.
    aggregate = {a["circuit_id"]: a for a in report["aggregate_envelope"]}
    assert aggregate["c20"]["concurrent_delta_w"] == 80.0
    assert aggregate["c20"]["projected_w"] == 1100.0
    assert aggregate["c15"]["concurrent_delta_w"] == 0.0
    assert {a["decision"] for a in report["aggregate_envelope"]} == {"ADMIT_SIMULATED"}


@pytest.mark.parametrize(
    ("mode", "paths", "seconds", "joules"),
    [
        ("single_best", ["p1"], 0.001 + 1.0, 8.0),
        # Split 80/20 by bandwidth: both finish after 8e9 bit / 10e9 bit/s plus the slower latency.
        ("weighted_split", ["p1", "p2"], 0.003 + 0.8, 8.0 * (0.8 * 1.0 + 0.2 * 2.0)),
        # Full copy on each path: first arrival wins, both copies cost energy.
        ("redundant", ["p1", "p2"], 0.001 + 1.0, 8.0 + 16.0),
    ],
)
def test_multipath_transport_modes(
    mode: str, paths: list[str], seconds: float, joules: float
) -> None:
    docs = _mini_docs()
    docs["placement_profile"]["body"]["multipath_mode"] = mode
    selected = _place(docs)["placements"][0]["selected"]
    assert selected["path_ids"] == paths
    assert selected["transport_s"] == pytest.approx(seconds)
    assert selected["joules"] == pytest.approx(200.0 + joules)


def test_placement_weights_trade_latency_against_joules() -> None:
    fast = _mini_docs()
    fast["placement_profile"]["body"]["weights"] = {"latency": 1.0, "joule": 0.0}
    frugal = _mini_docs()
    frugal["placement_profile"]["body"]["weights"] = {"latency": 0.0, "joule": 1.0}
    assert _place(fast)["placements"][0]["selected"]["device_id"] == "gpu"
    selected = _place(frugal)["placements"][0]["selected"]
    assert (selected["device_id"], selected["score"]) == ("cpu", 1.0)  # 108 J beats 208 J


def test_placement_excludes_inadmissible_candidates_and_reports_why() -> None:
    docs = _mini_docs()
    docs["grid_envelope"]["body"]["circuit_baseline_w"]["c20"] = 1900.0  # GPU deferred on power
    docs["placement_profile"]["body"]["paths"][0]["node_ids"] = ["hv-01"]
    docs["placement_profile"]["body"]["paths"][1]["node_ids"] = ["hv-01"]  # no path to node-01
    report = _place(docs)
    scalar, dense = report["placements"]
    assert scalar["status"] == dense["status"] == "NO_ADMISSIBLE_PLACEMENT"
    assert scalar["selected"] is None
    assert scalar["candidates_excluded"] == {"no_transport_path": 1, "power_defer_capacity": 1}
    assert dense["candidates_excluded"] == {"power_defer_capacity": 1, "precision_unsupported": 1}
    assert report["totals"] == {"placed": 0, "unplaced": 2, "latency_s": 0.0, "joules": 0.0}

    docs = _mini_docs()
    docs["grid_envelope"]["body"]["thermal"]["inlet_c"] = 40.0  # GPU die 90 C > 80 C ceiling
    scalar, dense = _place(docs)["placements"]
    assert scalar["selected"]["device_id"] == "cpu"
    assert scalar["candidates_excluded"] == {"thermal_exceeds_envelope": 1}
    assert dense["status"] == "NO_ADMISSIBLE_PLACEMENT"


def test_placement_ties_break_deterministically_by_node_then_device() -> None:
    placements = _run()["stages"]["placement"]["placements"]
    for entry in placements:
        selected, runner_up = entry["selected"], entry["runner_up"]
        assert selected["node_id"] in GENERIC_HOSTS
        assert (selected["score"], selected["node_id"], selected["device_id"]) <= (
            runner_up["score"],
            runner_up["node_id"],
            runner_up["device_id"],
        )
    # Four identical hypervisors tie exactly; the lowest node id wins.
    gemm = next(entry for entry in placements if entry["kernel_id"] == "gemm-fp16-dense")
    assert (gemm["selected"]["node_id"], gemm["runner_up"]["node_id"]) == ("hv-01", "hv-02")
    assert gemm["selected"]["score"] == gemm["runner_up"]["score"]


def test_placement_rejects_dangling_cross_document_references() -> None:
    docs = _mini_docs()
    docs["bench_plan"]["body"]["workloads"][0]["kernel_id"] = "no-such-kernel"
    with pytest.raises(ContractValidationError, match="kernel_id"):
        _place(docs)
    docs = _mini_docs()
    docs["placement_profile"]["body"]["paths"][0]["node_ids"] = ["node-99"]
    with pytest.raises(ContractValidationError, match="node_id"):
        _place(docs)


# ------------------------------------------------------------- pipeline status outcomes


def test_pipeline_status_partial_and_no_admissible_placement() -> None:
    docs = _mini_docs()
    docs["grid_envelope"]["body"]["thermal"]["inlet_c"] = 40.0
    partial = _run(documents=docs)
    assert partial["pipeline_status"] == "PARTIAL"
    assert partial["manifest"]["result"]["placed_count"] == 1
    assert partial["manifest"]["result"]["unplaced_count"] == 1

    docs = _mini_docs()
    docs["grid_envelope"]["body"]["circuit_baseline_w"] = {"c15": 5000.0, "c20": 5000.0}
    blocked = _run(documents=docs)
    assert blocked["pipeline_status"] == "NO_ADMISSIBLE_PLACEMENT"
    assert blocked["manifest"]["result"]["admissible_candidates"] == 0
    assert all(link["status"] == "OK" for link in blocked["manifest"]["stage_chain"])


def test_aggregate_envelope_catches_placements_that_do_not_fit_together() -> None:
    """Two devices each fit alone on a 15 A branch but not concurrently."""
    docs = _mini_docs()
    atlas = docs["atlas_capability"]["body"]
    atlas["devices"] = [
        {
            "device_id": "npu-a",
            "kind": "npu",
            "peak_gflops": {"int8": 100.0},
            "mem_bandwidth_gbs": 50.0,
            "active_power_w": 12.0,
            "idle_power_w": 2.0,
            "tensor_core_gflops": {},
            "memory_gb": None,
        },
        {
            "device_id": "npu-b",
            "kind": "npu",
            "peak_gflops": {"fp16": 100.0},
            "mem_bandwidth_gbs": 50.0,
            "active_power_w": 12.0,
            "idle_power_w": 2.0,
            "tensor_core_gflops": {},
            "memory_gb": None,
        },
    ]
    atlas["nodes"] = [
        {
            "node_id": "node-01",
            "circuit_id": "c15",
            "device_ids": ["npu-a"],
            "platform_idle_w": 5.0,
        },
        {
            "node_id": "node-02",
            "circuit_id": "c15",
            "device_ids": ["npu-b"],
            "platform_idle_w": 5.0,
        },
    ]
    docs["grid_envelope"]["body"]["circuit_baseline_w"] = {"c15": 1405.0, "c20": 0.0}
    docs["turing_kernels"]["body"]["kernels"] = [
        {
            "kernel_id": "k-int8",
            "flops": 1e9,
            "bytes": 1e6,
            "precision": "int8",
            "tensor_core_fraction": 0.0,
        },
        {
            "kernel_id": "k-fp16",
            "flops": 1e9,
            "bytes": 1e6,
            "precision": "fp16",
            "tensor_core_fraction": 0.0,
        },
    ]
    for path in docs["placement_profile"]["body"]["paths"]:
        path["node_ids"] = ["node-01", "node-02"]
    docs["bench_plan"]["body"]["workloads"] = [
        {"workload_id": "w-a", "kernel_id": "k-int8", "calls": 1, "payload_mb": 1.0},
        {"workload_id": "w-b", "kernel_id": "k-fp16", "calls": 1, "payload_mb": 1.0},
    ]
    result = _run(documents=docs)
    grid = result["stages"]["grid"]
    assert [a["projected_w"] for a in grid["admissions"]] == [1435.0, 1435.0]  # each fits: <= 1440
    assert grid["admissible_count"] == 2
    aggregate = {a["circuit_id"]: a for a in result["stages"]["placement"]["aggregate_envelope"]}
    assert aggregate["c15"]["concurrent_delta_w"] == 20.0
    assert aggregate["c15"]["projected_w"] == 1445.0  # together: > 1440
    assert aggregate["c15"]["decision"] == "DEFER_CAPACITY"
    assert result["manifest"]["result"]["aggregate_envelope_ok"] is False
    assert result["manifest"]["result"]["placed_count"] == 2
    assert result["pipeline_status"] == "PARTIAL"
    moe = result["stages"]["turing"]["moe"]
    assert {entry["fit"] for entry in moe} == {"COULD_NOT_LOOK"}  # device memory not declared


# ----------------------------------------------------------- fail-closed peer documents


def _unsafe_grid_cases() -> list[tuple[str, Any, str]]:
    def body_set(key: str, value: Any) -> Any:
        def mutate(doc: dict[str, Any]) -> dict[str, Any]:
            doc["body"][key] = value
            return doc

        return mutate

    def body_del(key: str) -> Any:
        def mutate(doc: dict[str, Any]) -> dict[str, Any]:
            del doc["body"][key]
            return doc

        return mutate

    return [
        ("live-mode", body_set("simulation_only", False), "safety_violation:"),
        ("live-mode-truthy", body_set("simulation_only", 1), "safety_violation:"),
        ("mode-missing", body_del("simulation_only"), "safety_violation:"),
        ("credit-positive", body_set("speculative_credit_w", 150.0), "safety_violation:"),
        ("credit-negative", body_set("speculative_credit_w", -150.0), "safety_violation:"),
        ("credit-bool", body_set("speculative_credit_w", False), "safety_violation:"),
        ("credit-string", body_set("speculative_credit_w", "0.0"), "safety_violation:"),
        ("credit-missing", body_del("speculative_credit_w"), "safety_violation:"),
        (
            "extra-credit-field",
            body_set("load_shed_credit_w", 150.0),
            "contract_validation_failed:",
        ),
        ("corrupt-json", lambda _doc: '{"schema_version": ', "strict_json_rejected"),
        ("duplicate-keys", lambda _doc: '{"body": 1, "body": 2}', "strict_json_rejected"),
        ("not-utf8", lambda _doc: b"\xff\xfe\x00", "strict_json_rejected"),
        ("json-array", lambda _doc: "[]", "contract_validation_failed:"),
        ("wrong-type", lambda _doc: 12345, "contract_validation_failed:"),
        (
            "wrong-family",
            lambda _doc: _peer_docs()["atlas_capability"],
            "contract_validation_failed:",
        ),
        (
            "wrong-producer",
            lambda doc: dict(doc, producer="boylenet-atlas"),
            "contract_validation_failed:",
        ),
    ]


@pytest.mark.parametrize(
    ("label", "corrupt", "reason_prefix"),
    _unsafe_grid_cases(),
    ids=[label for label, _, _ in _unsafe_grid_cases()],
)
def test_unsafe_or_corrupt_grid_document_fails_closed_and_is_never_replaced(
    label: str, corrupt: Any, reason_prefix: str
) -> None:
    docs: dict[str, Any] = _peer_docs()
    docs["grid_envelope"] = corrupt(copy.deepcopy(docs["grid_envelope"]))
    result = _run(documents=docs)

    assert result["pipeline_status"] == "FAIL_CLOSED"
    chain = _chain(result)
    assert chain["grid"]["status"] == "FAIL_CLOSED"
    assert chain["grid"]["reason"].startswith(reason_prefix)
    assert (chain["grid"]["input_sha256"], chain["grid"]["output_sha256"]) == (None, None)
    # Independent stages still run; dependent stages are blocked rather than guessed.
    assert chain["atlas"]["status"] == chain["turing"]["status"] == "OK"
    assert chain["placement"]["status"] == chain["bench"]["status"] == "BLOCKED"
    assert chain["placement"]["reason"] == "blocked_by:grid"
    assert chain["bench"]["reason"] == "blocked_by:grid,placement"

    pin = _pins(result)["grid_envelope"]
    assert (pin["source"], pin["peer_status"]) == ("explicit_document", "REJECTED")
    assert (pin["compat"], pin["document_sha256"], pin["body_sha256"]) == (None, None, None)
    assert result["stages"]["grid"] is None
    assert result["stages"]["placement"] is None
    assert result["manifest"]["result"] is None
    assert result["manifest"]["pin_status"] == "NOT_EVALUATED"
    assert verify_bench_manifest(result["manifest"], reproduce=False).ok is True


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
def test_any_rejected_peer_document_blocks_its_dependents(family: str) -> None:
    docs: dict[str, Any] = _peer_docs()
    docs[family] = b"{ truncated"
    result = _run(documents=docs)
    assert result["pipeline_status"] == "FAIL_CLOSED"
    statuses = {link["stage"]: link["status"] for link in result["manifest"]["stage_chain"]}
    expected = {
        "atlas_capability": ("FAIL_CLOSED", "BLOCKED", "BLOCKED", "BLOCKED", "BLOCKED"),
        "grid_envelope": ("OK", "FAIL_CLOSED", "OK", "BLOCKED", "BLOCKED"),
        "turing_kernels": ("OK", "OK", "FAIL_CLOSED", "BLOCKED", "BLOCKED"),
        "placement_profile": ("OK", "OK", "OK", "FAIL_CLOSED", "BLOCKED"),
        "bench_plan": ("OK", "OK", "OK", "BLOCKED", "FAIL_CLOSED"),
    }[family]
    assert tuple(statuses[stage] for stage in STAGE_ORDER) == expected
    assert _pins(result)[family]["peer_status"] == "REJECTED"
    assert _pins(result)[family]["source"] == "explicit_document"


def test_payload_dir_rejects_unusable_files_without_falling_back(tmp_path: Path) -> None:
    peers = _peer_docs()
    for family in INTEGRATION_FAMILIES:
        (tmp_path / f"{family}.json").write_text(strict_dumps(peers[family]), encoding="utf-8")
    assert _run(payload_dir=tmp_path, mode="integrated")["pipeline_status"] == "PASS"

    (tmp_path / "turing_kernels.json").unlink()
    (tmp_path / "turing_kernels.json").mkdir()
    with (tmp_path / "placement_profile.json").open("wb") as handle:
        handle.truncate(10 * 1024 * 1024 + 1)
    (tmp_path / "bench_plan.json").unlink()
    (tmp_path / "bench_plan.json").symlink_to(tmp_path / "missing-target.json")
    result = _run(payload_dir=tmp_path)
    pins = _pins(result)
    assert pins["turing_kernels"]["reason"] == "payload_not_a_regular_file"
    assert pins["placement_profile"]["reason"] == "payload_too_large"
    assert pins["bench_plan"]["reason"] == "payload_not_a_regular_file"
    for family in ("turing_kernels", "placement_profile", "bench_plan"):
        assert (pins[family]["source"], pins[family]["peer_status"]) == ("payload_dir", "REJECTED")
    assert pins["atlas_capability"]["peer_status"] == "DISCOVERED"
    assert result["pipeline_status"] == "FAIL_CLOSED"


def test_cross_document_inconsistency_fails_the_consuming_stage() -> None:
    docs = _peer_docs()
    docs["grid_envelope"]["body"]["circuit_baseline_w"] = {"circuit-99": 10.0}
    chain = _chain(_run(documents=docs))
    assert chain["grid"]["status"] == "FAIL_CLOSED"
    assert chain["grid"]["reason"].startswith("stage_evaluation_failed:contract_validation_failed:")
    assert chain["turing"]["status"] == "OK"
    assert chain["placement"]["status"] == "BLOCKED"

    docs = _peer_docs()
    docs["bench_plan"]["body"]["workloads"][0]["kernel_id"] = "kernel-from-nowhere"
    chain = _chain(_run(documents=docs))
    assert chain["grid"]["status"] == chain["turing"]["status"] == "OK"
    assert chain["placement"]["status"] == "FAIL_CLOSED"
    assert chain["bench"]["status"] == "BLOCKED"


def test_seed_must_agree_with_a_peer_bench_plan() -> None:
    docs = _peer_docs(seed=11)
    adopted = _run(documents=docs)
    assert adopted["pipeline_status"] == "PASS"
    assert adopted["manifest"]["seed"] == 11
    assert (
        _run(documents=docs, seed=11)["manifest"]["manifest_sha256"]
        == (adopted["manifest"]["manifest_sha256"])
    )

    conflicting = _run(documents=docs, seed=12)
    assert conflicting["pipeline_status"] == "FAIL_CLOSED"
    pin = _pins(conflicting)["bench_plan"]
    assert pin["peer_status"] == "REJECTED"
    assert pin["reason"].startswith("seed_mismatch:")
    chain = _chain(conflicting)
    assert chain["bench"]["status"] == "FAIL_CLOSED"
    assert chain["placement"]["status"] == "BLOCKED"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "live"},
        {"mode": None},
        {"reader_version": 3},
        {"reader_version": True},
        {"seed": -1},
        {"seed": 2**63},
        {"seed": 1.0},
        {"seed": "7"},
        {"documents": {"observatory": {}}},
        {"documents": ["atlas_capability"]},
    ],
)
def test_invalid_arguments_are_rejected_up_front(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ContractValidationError):
        _run(**kwargs)


# ------------------------------------------------------------- determinism and the seed


def test_same_seed_reproduces_byte_identical_output() -> None:
    first, second = _run(seed=4242), _run(seed=4242)
    assert strict_dumps(first) == strict_dumps(second)
    assert strict_dumps(build_reference_documents(4242)) == strict_dumps(
        build_reference_documents(4242)
    )
    other = _run(seed=4243)
    assert other["manifest"]["manifest_sha256"] != first["manifest"]["manifest_sha256"]
    assert other["manifest"]["result_sha256"] != first["manifest"]["result_sha256"]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7, 99, 1234567, 2**31, 2**63 - 1])
def test_reference_pipeline_passes_for_every_seed(seed: int) -> None:
    result = _run(seed=seed)
    assert result["pipeline_status"] == "PASS"
    assert result["manifest"]["seed"] == seed
    assert result["manifest"]["result"]["placed_count"] == 6
    assert result["manifest"]["result"]["sm75_regime_counts"] == {"SIMT": 2, "WMMA": 2, "HYBRID": 1}
    assert verify_bench_manifest(result["manifest"], entry_points_fn=_no_entry_points).ok is True


def test_result_does_not_depend_on_document_list_order() -> None:
    docs = _peer_docs()
    shuffled = copy.deepcopy(docs)
    for key in ("devices", "nodes", "circuits"):
        shuffled["atlas_capability"]["body"][key].reverse()
    shuffled["turing_kernels"]["body"]["kernels"].reverse()
    shuffled["placement_profile"]["body"]["paths"].reverse()
    left, right = _run(documents=docs), _run(documents=shuffled)
    assert left["stages"] == right["stages"]
    assert left["manifest"]["result_sha256"] == right["manifest"]["result_sha256"]
    assert left["manifest"]["manifest_sha256"] != right["manifest"]["manifest_sha256"]


def test_deterministic_stream_matches_an_independent_sha256_construction() -> None:
    def expected(seed: int, label: str, counter: int) -> int:
        text = f"boylenet.integration.reference:{seed}:{label}:{counter}"
        return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "big")

    stream = DeterministicStream(5, "unit")
    assert [stream.below(2**64) for _ in range(4)] == [expected(5, "unit", i) for i in range(4)]
    assert DeterministicStream(5, "unit").below(1000) == expected(5, "unit", 0) % 1000

    values = [DeterministicStream(9, "range").between(3, 5) for _ in range(1)]
    stream = DeterministicStream(9, "range")
    values = [stream.between(3, 5) for _ in range(200)]
    assert set(values) == {3, 4, 5}
    stream = DeterministicStream(9, "grid")
    assert all(0.8 <= stream.milli(800, 1200) <= 1.2 for _ in range(200))
    assert DeterministicStream(1, "a").below(10**6) != DeterministicStream(1, "b").below(10**6)
    for bad_seed in (-1, 2**63, 1.5, True, "1", None):
        with pytest.raises(ContractValidationError):
            DeterministicStream(bad_seed, "x")  # type: ignore[arg-type]
    for bad_bound in (0, -1, 2**64 + 1, 1.5):
        with pytest.raises(ContractValidationError):
            DeterministicStream(1, "x").below(bad_bound)  # type: ignore[arg-type]


def test_default_seed_manifest_matches_golden_figures() -> None:
    """Pins the seeded reference run so any drift in arithmetic or fixtures is visible."""
    manifest = _run()["manifest"]
    assert manifest["seed"] == 20261225
    assert manifest["result"] == {
        "workload_count": 6,
        "placed_count": 6,
        "unplaced_count": 0,
        "admissible_candidates": 14,
        "sm75_regime_counts": {"SIMT": 2, "WMMA": 2, "HYBRID": 1},
        "selected_regime_counts": {"SIMT": 1, "WMMA": 3, "HYBRID": 1, "NATIVE": 1},
        "total_latency_s": 47.0343587218,
        "total_joules": 700.079298835,
        "aggregate_envelope_ok": True,
    }
    assert manifest["result_sha256"] == GOLDEN_RESULT_SHA256


GOLDEN_RESULT_SHA256 = "53d18a0190af87793754a9c73178d8084a032580f83a020da6bc7fa2b95e8cf1"


# ---------------------------------------------------------------- bench plan result pin


def test_bench_plan_pin_matches_or_fails_the_run() -> None:
    docs = _peer_docs()
    unpinned = _run(documents=docs)
    assert unpinned["manifest"]["pin_status"] == "UNPINNED"
    digest = unpinned["manifest"]["result_sha256"]

    docs["bench_plan"]["body"]["pinned_result_sha256"] = digest
    docs["bench_plan"]["critical_extensions"] = ["pinned_result_sha256"]
    pinned = _run(documents=docs)
    assert pinned["pipeline_status"] == "PASS"
    assert pinned["manifest"]["pin_status"] == "MATCH"
    assert pinned["manifest"]["result_sha256"] == digest
    assert verify_bench_manifest(
        pinned["manifest"], documents=docs, entry_points_fn=_no_entry_points
    ).ok

    # Any change to an upstream document changes the pinned digest.
    docs["grid_envelope"]["body"]["unmeasured_allowance_w"] = 26.0
    drifted = _run(documents=docs)
    assert drifted["pipeline_status"] == "PIN_MISMATCH"
    assert drifted["manifest"]["pin_status"] == "MISMATCH"
    assert drifted["manifest"]["result_sha256"] != digest
    assert all(link["status"] == "OK" for link in drifted["manifest"]["stage_chain"])


# --------------------------------------------------------------------------------- CLI


def test_cli_standalone_bench_text_json_and_out_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["integration-bench", "--mode", "standalone", "--repeat", "3"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("pipeline_status=PASS mode=standalone requested=standalone ")
    assert "sm75_regimes=SIMT:2,WMMA:2,HYBRID:1" in captured.out
    assert captured.out.count("peer=COULD_NOT_LOOK source=builtin_reference") == 5
    assert "runs=3 deterministic=true" in captured.err

    out_file = tmp_path / "manifest.json"
    args = ["integration-bench", "--mode", "standalone", "--seed", "5", "--out", str(out_file)]
    assert cli_main([*args, "--json"]) == 0
    manifest = strict_loads(capsys.readouterr().out)
    assert manifest["seed"] == 5
    assert strict_loads(out_file.read_bytes()) == manifest

    assert cli_main([*args, "--json", "--full"]) == 0
    full = strict_loads(capsys.readouterr().out)
    assert set(full) == {"pipeline_status", "manifest", "capability_report", "stages"}
    assert full["manifest"] == manifest

    assert cli_main(["integration-verify", str(out_file)]) == 0
    assert capsys.readouterr().out.startswith(
        "verification=OK integrity=VERIFIED reproduction=REPRODUCED"
    )


def test_cli_integrated_flow_fixtures_bench_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    peers = tmp_path / "peers"
    assert (
        cli_main(["integration-fixtures", "--out-dir", str(peers), "--contract-version", "1"]) == 0
    )
    written = capsys.readouterr().out
    for family in INTEGRATION_FAMILIES:
        assert f"wrote {family}.json (boylenet.integration.{family}.v1)" in written
        doc = strict_loads((peers / f"{family}.json").read_bytes())
        assert doc["producer"] == FAMILY_PEERS[family][0]

    manifest_file = tmp_path / "manifest.json"
    bench = ["integration-bench", "--payload-dir", str(peers), "--mode", "integrated"]
    assert cli_main([*bench, "--out", str(manifest_file)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("pipeline_status=PASS mode=integrated requested=integrated ")
    assert text.count("peer=DISCOVERED source=payload_dir compat=upgraded") == 5

    verify = ["integration-verify", str(manifest_file)]
    assert cli_main([*verify, "--payload-dir", str(peers), "--json"]) == 0
    assert strict_loads(capsys.readouterr().out) == {
        "ok": True,
        "integrity": "VERIFIED",
        "reproduction": "REPRODUCED",
        "reason": "verified",
        "manifest_sha256": strict_loads(manifest_file.read_bytes())["manifest_sha256"],
    }
    # Without the peer documents the figures cannot be reproduced: not a pass.
    assert cli_main(verify) == 1
    assert (
        "reproduction=COULD_NOT_LOOK reason=peer_documents_not_supplied" in capsys.readouterr().out
    )
    assert cli_main([*verify, "--no-reproduce"]) == 0
    assert "reproduction=SKIPPED" in capsys.readouterr().out

    # A v1 reader reads the same v1 payloads natively.
    assert cli_main([*bench, "--reader-version", "1"]) == 0
    assert capsys.readouterr().out.count("compat=exact") == 5


def test_cli_exit_codes_for_fail_closed_and_bad_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        cli_main(["integration-bench", "--mode", "integrated", "--payload-dir", str(tmp_path)]) == 1
    )
    out = capsys.readouterr().out
    assert out.startswith("pipeline_status=FAIL_CLOSED mode=standalone requested=integrated ")
    assert "placed=n/a" in out
    assert out.count("integrated_mode_requires_peer_document:payload_file_absent") == 5

    peers = tmp_path / "peers"
    assert cli_main(["integration-fixtures", "--out-dir", str(peers)]) == 0
    grid = strict_loads((peers / "grid_envelope.json").read_bytes())
    grid["body"]["speculative_credit_w"] = 300.0
    (peers / "grid_envelope.json").write_text(strict_dumps(grid), encoding="utf-8")
    capsys.readouterr()
    assert cli_main(["integration-bench", "--payload-dir", str(peers)]) == 1
    out = capsys.readouterr().out
    assert "grid: FAIL_CLOSED peer=REJECTED source=payload_dir" in out
    assert "safety_violation:" in out

    assert cli_main(["integration-bench", "--repeat", "0"]) == 2
    assert capsys.readouterr().err.startswith("error:")
    assert cli_main(["integration-bench", "--seed", "-4"]) == 2
    assert capsys.readouterr().err.startswith("error:")
    assert cli_main(["integration-verify", str(tmp_path / "absent.json")]) == 2
    assert capsys.readouterr().err.startswith("error:")
    garbage = tmp_path / "garbage.json"
    garbage.write_bytes(b"\xff not json")
    assert cli_main(["integration-verify", str(garbage)]) == 1
    assert "verification=FAILED integrity=REJECTED" in capsys.readouterr().out


# ---------------------------------------------- adversarial integrity-only verification


def _reseal_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = _reference_sha256(body)
    return manifest


def _rechain_and_seal(manifest: dict[str, Any]) -> dict[str, Any]:
    """Recompute stage_chain links, chain_head_sha256, and manifest_sha256."""
    previous = _reference_sha256(
        {
            "chain": "boylenet.integration.bench_manifest.v1",
            "seed": manifest["seed"],
            "reader_version": manifest["reader_version"],
            "requested_mode": manifest["requested_mode"],
        }
    )
    for link in manifest["stage_chain"]:
        previous = _reference_sha256(
            {
                "previous": previous,
                "stage": link["stage"],
                "status": link["status"],
                "input_sha256": link["input_sha256"],
                "output_sha256": link["output_sha256"],
            }
        )
        link["chain_sha256"] = previous
    manifest["chain_head_sha256"] = previous
    return _reseal_manifest(manifest)


def _reforge_result_and_seal(manifest: dict[str, Any]) -> dict[str, Any]:
    """Recompute result_sha256, bench output_sha256, stage_chain, head, and outer seal."""
    outputs = {link["stage"]: link["output_sha256"] for link in manifest["stage_chain"]}
    manifest["result_sha256"] = _reference_sha256(
        {
            "result": manifest["result"],
            "stage_outputs": {stage: outputs[stage] for stage in STAGE_ORDER[:-1]},
        }
    )
    manifest["stage_chain"][-1]["output_sha256"] = _reference_sha256(
        {
            "stage": "bench",
            "plan_seed": manifest["seed"],
            "result": manifest["result"],
            "result_sha256": manifest["result_sha256"],
            "pin_status": manifest["pin_status"],
        }
    )
    return _rechain_and_seal(manifest)


def _zero_of_six_placement_docs() -> dict[str, dict[str, Any]]:
    docs = _peer_docs()
    docs["grid_envelope"]["body"]["circuit_baseline_w"] = {
        "circuit-15a": 5000.0,
        "circuit-20a": 5000.0,
    }
    return docs


def test_integrity_only_rejects_forged_pass_on_zero_of_six_placements(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A 0/6-placement manifest forged to PASS with a recomputed seal must be rejected."""
    docs = _zero_of_six_placement_docs()
    genuine = _run(documents=docs, mode="integrated")["manifest"]
    assert genuine["pipeline_status"] == "NO_ADMISSIBLE_PLACEMENT"
    assert genuine["result"]["placed_count"] == 0
    assert genuine["result"]["workload_count"] == 6
    assert genuine["result"]["unplaced_count"] == 6
    assert verify_bench_manifest(genuine, reproduce=False).ok is True
    assert (
        verify_bench_manifest(
            genuine, reproduce=True, documents=docs, entry_points_fn=_no_entry_points
        ).ok
        is True
    )

    for forged_status in ("PASS", "PARTIAL", "PIN_MISMATCH", "FAIL_CLOSED"):
        forged = copy.deepcopy(genuine)
        forged["pipeline_status"] = forged_status
        _reseal_manifest(forged)

        integrity = verify_bench_manifest(forged, reproduce=False)
        assert integrity.ok is False, forged_status
        assert integrity.integrity == "REJECTED", forged_status
        assert integrity.reproduction == "NOT_ATTEMPTED", forged_status
        assert integrity.manifest_sha256 is None, forged_status

        full = verify_bench_manifest(
            forged, reproduce=True, documents=docs, entry_points_fn=_no_entry_points
        )
        assert full.ok is False, forged_status
        assert full.integrity == "REJECTED", forged_status
        assert full.reproduction == "NOT_ATTEMPTED", forged_status

    forged_pass = copy.deepcopy(genuine)
    forged_pass["pipeline_status"] = "PASS"
    _reseal_manifest(forged_pass)
    manifest_file = tmp_path / "forged_pass.json"
    manifest_file.write_text(strict_dumps(forged_pass), encoding="utf-8")
    assert cli_main(["integration-verify", str(manifest_file), "--no-reproduce"]) == 1
    out = capsys.readouterr().out
    assert "verification=FAILED integrity=REJECTED" in out

    # Confirm optimized mode (-O, assertions stripped) enforces the exact same rejection.
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(SRC_DIR)!r})
        from pathlib import Path
        from boylenet_ecosystem.integration_pipeline import verify_bench_manifest
        assert not __debug__, "expected python -O"
        outcome = verify_bench_manifest(Path({str(manifest_file)!r}).read_bytes(), reproduce=False)
        print(outcome.ok, outcome.integrity, outcome.reproduction, outcome.reason)
        if outcome.ok or outcome.integrity != "REJECTED":
            raise SystemExit(1)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-O", "-B", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert "False REJECTED NOT_ATTEMPTED pipeline_status_inconsistent" in completed.stdout


def test_integrity_only_enforces_exact_pipeline_status_across_every_run_outcome() -> None:
    """Every legitimate pipeline_status rejects any resealed mutation to another status."""
    all_statuses = ("PASS", "PARTIAL", "NO_ADMISSIBLE_PLACEMENT", "PIN_MISMATCH", "FAIL_CLOSED")

    partial_unplaced_docs = _mini_docs()
    partial_unplaced_docs["grid_envelope"]["body"]["thermal"]["inlet_c"] = 40.0

    partial_aggregate_docs = _mini_docs()
    partial_aggregate_docs["atlas_capability"]["body"]["devices"] = [
        {
            "device_id": "npu-a",
            "kind": "npu",
            "peak_gflops": {"int8": 100.0},
            "mem_bandwidth_gbs": 50.0,
            "active_power_w": 12.0,
            "idle_power_w": 2.0,
            "tensor_core_gflops": {},
            "memory_gb": None,
        },
        {
            "device_id": "npu-b",
            "kind": "npu",
            "peak_gflops": {"fp16": 100.0},
            "mem_bandwidth_gbs": 50.0,
            "active_power_w": 12.0,
            "idle_power_w": 2.0,
            "tensor_core_gflops": {},
            "memory_gb": None,
        },
    ]
    partial_aggregate_docs["atlas_capability"]["body"]["nodes"] = [
        {
            "node_id": "node-01",
            "circuit_id": "c15",
            "device_ids": ["npu-a"],
            "platform_idle_w": 5.0,
        },
        {
            "node_id": "node-02",
            "circuit_id": "c15",
            "device_ids": ["npu-b"],
            "platform_idle_w": 5.0,
        },
    ]
    partial_aggregate_docs["grid_envelope"]["body"]["circuit_baseline_w"] = {
        "c15": 1405.0,
        "c20": 0.0,
    }
    partial_aggregate_docs["turing_kernels"]["body"]["kernels"] = [
        {
            "kernel_id": "k-int8",
            "flops": 1e9,
            "bytes": 1e6,
            "precision": "int8",
            "tensor_core_fraction": 0.0,
        },
        {
            "kernel_id": "k-fp16",
            "flops": 1e9,
            "bytes": 1e6,
            "precision": "fp16",
            "tensor_core_fraction": 0.0,
        },
    ]
    for path in partial_aggregate_docs["placement_profile"]["body"]["paths"]:
        path["node_ids"] = ["node-01", "node-02"]
    partial_aggregate_docs["bench_plan"]["body"]["workloads"] = [
        {"workload_id": "w-a", "kernel_id": "k-int8", "calls": 1, "payload_mb": 1.0},
        {"workload_id": "w-b", "kernel_id": "k-fp16", "calls": 1, "payload_mb": 1.0},
    ]

    pin_mismatch_docs = _peer_docs()
    pin_mismatch_docs["bench_plan"]["body"]["pinned_result_sha256"] = "0" * 64
    pin_mismatch_docs["bench_plan"]["critical_extensions"] = ["pinned_result_sha256"]

    fail_closed_docs = _peer_docs()
    fail_closed_docs["grid_envelope"]["body"]["simulation_only"] = False

    baselines = {
        "pass": (_run()["manifest"], "PASS"),
        "partial_unplaced": (_run(documents=partial_unplaced_docs)["manifest"], "PARTIAL"),
        "partial_aggregate": (_run(documents=partial_aggregate_docs)["manifest"], "PARTIAL"),
        "no_admissible": (
            _run(documents=_zero_of_six_placement_docs())["manifest"],
            "NO_ADMISSIBLE_PLACEMENT",
        ),
        "pin_mismatch": (_run(documents=pin_mismatch_docs)["manifest"], "PIN_MISMATCH"),
        "fail_closed": (_run(documents=fail_closed_docs)["manifest"], "FAIL_CLOSED"),
    }

    for label, (manifest, expected_status) in baselines.items():
        assert manifest["pipeline_status"] == expected_status, label
        assert verify_bench_manifest(manifest, reproduce=False).ok is True, label
        for wrong_status in all_statuses:
            if wrong_status == expected_status:
                continue
            forged = copy.deepcopy(manifest)
            forged["pipeline_status"] = wrong_status
            _reseal_manifest(forged)
            outcome = verify_bench_manifest(forged, reproduce=False)
            assert outcome.ok is False, (label, wrong_status)
            assert outcome.integrity == "REJECTED", (label, wrong_status)
            assert outcome.reproduction == "NOT_ATTEMPTED", (label, wrong_status)


def test_integrity_only_rejects_inconsistent_counts_stage_chain_and_safety_forgeries() -> None:
    """Deep consistency checks reject forged manifests even when every digest is recomputed."""
    base = _run()["manifest"]

    # 1. placed_count + unplaced_count != workload_count
    m1 = copy.deepcopy(base)
    m1["result"]["placed_count"] = 5
    m1["result"]["unplaced_count"] = 0
    m1["result"]["selected_regime_counts"]["WMMA"] -= 1
    assert verify_bench_manifest(_reforge_result_and_seal(m1), reproduce=False).reason == (
        "result_counts_inconsistent"
    )

    # 2. sum(selected_regime_counts) != placed_count
    m2 = copy.deepcopy(base)
    m2["result"]["selected_regime_counts"]["SIMT"] += 1
    assert verify_bench_manifest(_reforge_result_and_seal(m2), reproduce=False).reason == (
        "result_counts_inconsistent"
    )

    # 3. admissible_candidates == 0 while placed_count > 0
    m3 = copy.deepcopy(base)
    m3["result"]["admissible_candidates"] = 0
    assert verify_bench_manifest(_reforge_result_and_seal(m3), reproduce=False).reason == (
        "result_counts_inconsistent"
    )

    # 4. placed_count == 0 with nonzero latency or joules
    m4 = copy.deepcopy(_run(documents=_zero_of_six_placement_docs())["manifest"])
    m4["result"]["total_joules"] = 1.0
    assert verify_bench_manifest(_reforge_result_and_seal(m4), reproduce=False).reason == (
        "result_totals_inconsistent"
    )

    # 5. placed_count > 0 with zero latency
    m5 = copy.deepcopy(base)
    m5["result"]["total_latency_s"] = 0.0
    assert verify_bench_manifest(_reforge_result_and_seal(m5), reproduce=False).reason == (
        "result_totals_inconsistent"
    )

    # 6. selected SM75 regime present while sm75_regime_counts reports 0 for that regime
    m6 = copy.deepcopy(base)
    m6["result"]["sm75_regime_counts"]["WMMA"] = 0
    assert verify_bench_manifest(_reforge_result_and_seal(m6), reproduce=False).reason == (
        "result_regime_counts_inconsistent"
    )

    # 7. v1 reader manifest claiming WMMA or MATCH pin status
    v1_base = _run(reader_version=1)["manifest"]
    assert verify_bench_manifest(v1_base, reproduce=False).ok is True
    m7 = copy.deepcopy(v1_base)
    m7["result"]["sm75_regime_counts"]["WMMA"] = 1
    assert verify_bench_manifest(_reforge_result_and_seal(m7), reproduce=False).reason == (
        "result_regime_counts_inconsistent"
    )
    m7_pin = copy.deepcopy(v1_base)
    m7_pin["pin_status"] = "MATCH"
    assert verify_bench_manifest(_reforge_result_and_seal(m7_pin), reproduce=False).reason == (
        "pin_status_inconsistent"
    )

    # 8. pin_status == NOT_EVALUATED while all stages succeeded and result is present
    m8 = copy.deepcopy(base)
    m8["pin_status"] = "NOT_EVALUATED"
    assert verify_bench_manifest(_reforge_result_and_seal(m8), reproduce=False).reason == (
        "pin_status_inconsistent"
    )

    # 9. Stage input_sha256 forged with recomputed chain and outer seal
    m9 = copy.deepcopy(base)
    m9["stage_chain"][0]["input_sha256"] = "0" * 64
    assert verify_bench_manifest(_rechain_and_seal(m9), reproduce=False).reason == (
        "stage_input_digest_mismatch"
    )

    # 10. Upstream grid FAIL_CLOSED yet dependent placement forged OK with recomputed chain
    fail_docs = _peer_docs()
    fail_docs["grid_envelope"]["body"]["simulation_only"] = False
    m10 = copy.deepcopy(_run(documents=fail_docs)["manifest"])
    m10["stage_chain"][3]["status"] = "OK"
    m10["stage_chain"][3]["reason"] = "ok"
    m10["stage_chain"][3]["output_sha256"] = "1" * 64
    assert verify_bench_manifest(_rechain_and_seal(m10), reproduce=False).reason == (
        "stage_chain_status_inconsistent"
    )

    # 11. requested_mode contradicts contract_pins sources (integrated with builtin_reference)
    m11 = copy.deepcopy(base)
    m11["requested_mode"] = "integrated"
    assert verify_bench_manifest(_rechain_and_seal(m11), reproduce=False).reason == (
        "mode_inconsistent"
    )

    # 12. pipeline_revision mismatch
    m12 = copy.deepcopy(base)
    m12["pipeline_revision"] = 2
    assert verify_bench_manifest(_reseal_manifest(m12), reproduce=False).reason == (
        "pipeline_revision_mismatch"
    )

    # 13. safety block violations (including negative zero credit) with recomputed outer seal
    for key, bad_value in (
        ("simulation_only", False),
        ("speculative_credit_w", 1.0),
        ("speculative_credit_w", -0.0),
        ("live_side_effects", True),
    ):
        m_safe = copy.deepcopy(base)
        m_safe["safety"][key] = bad_value
        outcome = verify_bench_manifest(_reseal_manifest(m_safe), reproduce=False)
        assert outcome.ok is False, (key, bad_value)
        assert outcome.integrity == "REJECTED", (key, bad_value)


def test_integrity_only_enforces_workload_cap_and_candidate_regime_exclusivity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Integrity checks reject impossible workload caps and SM75/NATIVE candidate sharing."""
    base = _run()["manifest"]

    # Boundary: 1024 workloads is valid; 1025 is rejected everywhere.
    at_cap = copy.deepcopy(base)
    at_cap["result"]["workload_count"] = at_cap["result"]["placed_count"] = MAX_WORKLOADS
    at_cap["result"]["unplaced_count"] = 0
    at_cap["result"]["selected_regime_counts"]["NATIVE"] += MAX_WORKLOADS - 6
    assert verify_bench_manifest(_reforge_result_and_seal(at_cap), reproduce=False).ok is True

    over_cap = copy.deepcopy(base)
    over_cap["result"]["workload_count"] = over_cap["result"]["placed_count"] = MAX_WORKLOADS + 1
    over_cap["result"]["unplaced_count"] = 0
    over_cap["result"]["selected_regime_counts"]["NATIVE"] += MAX_WORKLOADS + 1 - 6
    _reforge_result_and_seal(over_cap)

    for reproduce in (False, True):
        outcome = verify_bench_manifest(
            over_cap, reproduce=reproduce, entry_points_fn=_no_entry_points
        )
        assert outcome.ok is False, reproduce
        assert outcome.integrity == "REJECTED", reproduce
        assert outcome.reproduction == "NOT_ATTEMPTED", reproduce
        assert outcome.reason == "result_counts_inconsistent", reproduce
        assert outcome.manifest_sha256 is None, reproduce

    over_cap_file = tmp_path / "over_cap.json"
    over_cap_file.write_text(strict_dumps(over_cap), encoding="utf-8")
    assert cli_main(["integration-verify", str(over_cap_file), "--no-reproduce"]) == 1
    assert "verification=FAILED integrity=REJECTED" in capsys.readouterr().out

    # Over-cap unplaced count is also rejected.
    over_unplaced = copy.deepcopy(_run(documents=_zero_of_six_placement_docs())["manifest"])
    over_unplaced["result"]["workload_count"] = MAX_WORKLOADS + 1
    over_unplaced["result"]["unplaced_count"] = MAX_WORKLOADS + 1
    assert (
        verify_bench_manifest(_reforge_result_and_seal(over_unplaced), reproduce=False).reason
        == "result_counts_inconsistent"
    )

    # Candidate/roofline pair caps (MAX_LIST_ITEMS**2) are enforced.
    over_pairs = MAX_LIST_ITEMS * MAX_LIST_ITEMS + 1
    bad_candidates = copy.deepcopy(base)
    bad_candidates["result"]["admissible_candidates"] = over_pairs
    assert (
        verify_bench_manifest(_reforge_result_and_seal(bad_candidates), reproduce=False).reason
        == "result_counts_inconsistent"
    )
    bad_sm75 = copy.deepcopy(base)
    bad_sm75["result"]["sm75_regime_counts"]["SIMT"] = over_pairs
    assert (
        verify_bench_manifest(_reforge_result_and_seal(bad_sm75), reproduce=False).reason
        == "result_counts_inconsistent"
    )

    # One admissible candidate cannot simultaneously supply both NATIVE and any SM75 regime.
    shared_candidates: list[dict[str, Any]] = []
    for sm75_regime in ("SIMT", "WMMA", "HYBRID"):
        forged = copy.deepcopy(base)
        forged["result"]["admissible_candidates"] = 1
        forged["result"]["workload_count"] = forged["result"]["placed_count"] = 2
        forged["result"]["unplaced_count"] = 0
        forged["result"]["selected_regime_counts"] = {
            "SIMT": 0,
            "WMMA": 0,
            "HYBRID": 0,
            "NATIVE": 1,
        }
        forged["result"]["selected_regime_counts"][sm75_regime] = 1
        _reforge_result_and_seal(forged)
        shared_candidates.append(forged)

        for reproduce in (False, True):
            outcome = verify_bench_manifest(
                forged, reproduce=reproduce, entry_points_fn=_no_entry_points
            )
            assert outcome.ok is False, (sm75_regime, reproduce)
            assert outcome.integrity == "REJECTED", (sm75_regime, reproduce)
            assert outcome.reproduction == "NOT_ATTEMPTED", (sm75_regime, reproduce)
            assert outcome.reason == "result_regime_counts_inconsistent", (sm75_regime, reproduce)
            assert outcome.manifest_sha256 is None, (sm75_regime, reproduce)

    shared_file = tmp_path / "shared_candidate.json"
    shared_file.write_text(strict_dumps(shared_candidates[0]), encoding="utf-8")

    # Confirm optimized mode (-O, assertions stripped) rejects both forgeries identically.
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(SRC_DIR)!r})
        from pathlib import Path
        from boylenet_ecosystem.integration_pipeline import verify_bench_manifest
        assert not __debug__, "expected python -O"
        r1 = verify_bench_manifest(Path({str(over_cap_file)!r}).read_bytes(), reproduce=False)
        r2 = verify_bench_manifest(Path({str(shared_file)!r}).read_bytes(), reproduce=False)
        print("over_cap:", r1.ok, r1.integrity, r1.reproduction, r1.reason)
        print("shared:", r2.ok, r2.integrity, r2.reproduction, r2.reason)
        if r1.ok or r1.reason != "result_counts_inconsistent":
            raise SystemExit(1)
        if r2.ok or r2.reason != "result_regime_counts_inconsistent":
            raise SystemExit(2)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-O", "-B", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout

    # Genuine run: a single gpu_sm75 candidate can serve SIMT, WMMA, and HYBRID together
    # (and sum(sm75_regime_counts) can exceed admissible_candidates).
    single_gpu_docs = _mini_docs()
    single_gpu_docs["atlas_capability"]["body"]["devices"] = [
        d for d in single_gpu_docs["atlas_capability"]["body"]["devices"] if d["kind"] == "gpu_sm75"
    ]
    single_gpu_docs["atlas_capability"]["body"]["nodes"] = [
        n for n in single_gpu_docs["atlas_capability"]["body"]["nodes"] if n["node_id"] == "hv-01"
    ]
    single_gpu_docs["atlas_capability"]["body"]["circuits"] = [
        c
        for c in single_gpu_docs["atlas_capability"]["body"]["circuits"]
        if c["circuit_id"] == "c20"
    ]
    single_gpu_docs["grid_envelope"]["body"]["circuit_baseline_w"] = {"c20": 1000.0}
    for path in single_gpu_docs["placement_profile"]["body"]["paths"]:
        path["node_ids"] = ["hv-01"]
    single_gpu_docs["bench_plan"]["body"]["workloads"] = [
        {"workload_id": "w-simt", "kernel_id": "scalar", "calls": 1, "payload_mb": 0.0},
        {"workload_id": "w-wmma", "kernel_id": "dense", "calls": 1, "payload_mb": 0.0},
        {"workload_id": "w-hybrid", "kernel_id": "mixed", "calls": 1, "payload_mb": 0.0},
    ]
    single_gpu = _run(documents=single_gpu_docs, mode="integrated")["manifest"]
    assert single_gpu["result"]["admissible_candidates"] == 1
    assert sum(single_gpu["result"]["sm75_regime_counts"].values()) == 4
    assert single_gpu["result"]["selected_regime_counts"] == {
        "SIMT": 1,
        "WMMA": 1,
        "HYBRID": 1,
        "NATIVE": 0,
    }
    assert verify_bench_manifest(single_gpu, reproduce=False).ok is True
    assert (
        verify_bench_manifest(
            single_gpu, reproduce=True, documents=single_gpu_docs, entry_points_fn=_no_entry_points
        ).ok
        is True
    )
