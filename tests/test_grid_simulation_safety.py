"""AST import audit of this package + simulation_only policy enforcement tests."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

import pytest

from boylenet_ecosystem.adapters import (
    GRID_CAPABILITY,
    adapt_grid_policy,
    grid_synthetic_fixtures,
    simulate_dry_run_admission,
)
from boylenet_ecosystem.contracts import (
    CapabilityManifest,
    ContractValidationError,
    SafetyViolationError,
    SideEffectFlags,
    validate_capability,
)

PACKAGE_SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "boylenet_ecosystem"
FORBIDDEN_IMPORTS = frozenset(
    {
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "os",
        "ctypes",
        "signal",
        "shutil",
        "paramiko",
    }
)


def _forbidden_import_violations(py_files: list[Path]) -> list[str]:
    """Return every forbidden static import or dynamic import call found in ``py_files``."""
    violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in FORBIDDEN_IMPORTS:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                if root in FORBIDDEN_IMPORTS:
                    violations.append(f"{py_file.name}: from {node.module} import ...")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in ("__import__", "import_module"):
                    violations.append(f"{py_file.name}: dynamic {fn.id}()")
                elif isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                    violations.append(f"{py_file.name}: dynamic import_module()")
    return violations


def test_shipped_package_ast_zero_forbidden_imports() -> None:
    """AST audit of every module shipped in this package, including the Grid adapter.

    Covers ``src/boylenet_ecosystem`` only; it makes no claim about any other repository.
    """
    py_files = sorted(PACKAGE_SRC_DIR.rglob("*.py"))
    assert PACKAGE_SRC_DIR / "adapters" / "grid_adapter.py" in py_files

    violations = _forbidden_import_violations(py_files)
    assert violations == [], f"forbidden imports detected in shipped package: {violations}"


@pytest.mark.parametrize(
    ("source", "finding"),
    [
        ("import subprocess", "import subprocess"),
        ("import socket", "import socket"),
        ("import http", "import http"),
        ("import urllib", "import urllib"),
        ("import requests", "import requests"),
        ("import os", "import os"),
        ("import ctypes", "import ctypes"),
        ("import signal", "import signal"),
        ("import shutil", "import shutil"),
        ("import paramiko", "import paramiko"),
        ("import os.path", "import os.path"),
        ("from urllib.request import urlopen", "from urllib.request import ..."),
        ("def late():\n    import socket", "import socket"),
        ("__import__('math')", "dynamic __import__()"),
        ("import importlib\nimportlib.import_module('math')", "dynamic import_module()"),
        ("from importlib import import_module\nimport_module('math')", "dynamic import_module()"),
    ],
)
def test_ast_audit_flags_planted_import_in_synthetic_grid_package(
    tmp_path: Path, source: str, finding: str
) -> None:
    """Positive control: the audit passes a clean synthetic package and flags a planted import."""
    package = tmp_path / "grid"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "admission.py").write_text(
        "import math\nfrom fractions import Fraction\n", encoding="utf-8"
    )
    assert _forbidden_import_violations(sorted(package.glob("*.py"))) == []

    (package / "planted.py").write_text(source + "\n", encoding="utf-8")
    assert _forbidden_import_violations(sorted(package.glob("*.py"))) == [f"planted.py: {finding}"]


@pytest.mark.parametrize(
    "flags",
    [
        SideEffectFlags(network_egress=True),
        SideEffectFlags(live_hardware_mutation=True),
        SideEffectFlags(subprocess_execution=True),
        SideEffectFlags(
            network_egress=True, live_hardware_mutation=True, subprocess_execution=True
        ),
    ],
)
def test_simulation_only_rejects_any_side_effect_flag(flags: SideEffectFlags) -> None:
    bad_cap = CapabilityManifest(
        project_id="boylenet-grid",
        version="0.1.0",
        role="power_admission",
        execution_mode="simulation_only",
        side_effects=flags,
    )
    with pytest.raises(SafetyViolationError):
        validate_capability(bad_cap)

    generic_sim = CapabilityManifest(
        project_id="sim-helper",
        version="0.1.0",
        role="adapter",
        execution_mode="simulation_only",
        side_effects=flags,
    )
    with pytest.raises(SafetyViolationError):
        validate_capability(generic_sim)


def test_boylenet_grid_forbids_non_simulation_execution_mode() -> None:
    for mode in ("offline_analysis", "live_optional"):
        bad = CapabilityManifest(
            project_id="boylenet-grid",
            version="0.1.0",
            role="power_admission",
            execution_mode=mode,
            side_effects=SideEffectFlags(),
        )
        with pytest.raises(SafetyViolationError):
            validate_capability(bad)
    assert validate_capability(GRID_CAPABILITY).execution_mode == "simulation_only"


@pytest.mark.parametrize("version", ["1.0.0", "0.9.0"])
def test_grid_adapter_rejects_live_systemd_broker_and_enforced_relay_hook(version: str) -> None:
    policy, job, telem = grid_synthetic_fixtures()
    policy["schema_version"] = version

    # 1. systemd_broker enabled -> FAIL CLOSED
    bad_broker = dict(policy)
    bad_broker["integrations"] = {
        "systemd_broker": {"enabled": True, "control_socket": "/run/boylenet-grid.sock"},
        "relay_hook": {"enabled": False, "mode": "disabled"},
    }
    with pytest.raises(SafetyViolationError):
        adapt_grid_policy(bad_broker)
    with pytest.raises(SafetyViolationError):
        simulate_dry_run_admission(bad_broker, job, telem)

    # 2. relay_hook.mode == "enforced" -> FAIL CLOSED
    bad_relay = dict(policy)
    bad_relay["integrations"] = {
        "systemd_broker": {"enabled": False, "control_socket": "/run/boylenet-grid.sock"},
        "relay_hook": {"enabled": True, "mode": "enforced"},
    }
    with pytest.raises(SafetyViolationError):
        adapt_grid_policy(bad_relay)
    with pytest.raises(SafetyViolationError):
        simulate_dry_run_admission(bad_relay, job, telem)

    # 3. shadow_mode == False -> FAIL CLOSED
    bad_shadow = dict(policy)
    bad_shadow["defaults"] = {"shadow_mode": False}
    with pytest.raises(SafetyViolationError):
        adapt_grid_policy(bad_shadow)

    # 4. chaos_profile.shadow_mode_only == False -> FAIL CLOSED
    bad_chaos = dict(policy)
    bad_chaos["chaos_profile"] = {
        "allow_fault_injection": True,
        "shadow_mode_only": False,
        "max_sim_duration_s": 60,
    }
    with pytest.raises(SafetyViolationError):
        adapt_grid_policy(bad_chaos)

    # 5. execution_mode != simulation_only -> FAIL CLOSED
    bad_exec = dict(policy)
    bad_exec["execution_mode"] = "live_optional"
    with pytest.raises(SafetyViolationError):
        adapt_grid_policy(bad_exec)


def test_grid_dry_run_admission_decisions() -> None:
    policy, job, telem = grid_synthetic_fixtures()

    admitted = simulate_dry_run_admission(policy, job, telem)
    assert admitted.decision == "ADMIT_SIMULATED"
    assert admitted.receipt.execution_mode == "simulation_only"
    assert admitted.receipt.power_provenance[0].meter_source == "wall_ups"
    assert admitted.receipt.power_provenance[0].includes_wall_overhead is True

    deferred_no_telem = simulate_dry_run_admission(policy, job, None)
    assert deferred_no_telem.decision == "DEFER_FAIL_CLOSED"

    huge_job = dict(job, count=20)
    deferred_cap = simulate_dry_run_admission(policy, huge_job, telem)
    assert deferred_cap.decision == "DEFER_CAPACITY"

    unknown_node_job = dict(job, node_id="node_ghost")
    rejected = simulate_dry_run_admission(policy, unknown_node_job, telem)
    assert rejected.decision == "REJECT_UNKNOWN_MEMBER"


@pytest.mark.parametrize("version", ["1.0.0", "0.9.0"])
@pytest.mark.parametrize(
    "shadow_val",
    ["__OMIT__", None, False, 0, "false", 1, "true"],
)
def test_defaults_shadow_mode_strict_true_required(version: str, shadow_val: Any) -> None:
    policy, job, telem = grid_synthetic_fixtures()
    policy["schema_version"] = version
    if shadow_val == "__OMIT__":
        del policy["defaults"]["shadow_mode"]
    else:
        policy["defaults"]["shadow_mode"] = shadow_val
    with pytest.raises(SafetyViolationError):
        adapt_grid_policy(policy)
    with pytest.raises(SafetyViolationError):
        simulate_dry_run_admission(policy, job, telem)


@pytest.mark.parametrize("version", ["1.0.0", "0.9.0"])
def test_non_mapping_defaults_and_derived_shadow_metric(version: str) -> None:
    policy, _, _ = grid_synthetic_fixtures()
    policy["schema_version"] = version
    ok = adapt_grid_policy(policy)
    assert ok.metrics["shadow_mode"] is policy["defaults"]["shadow_mode"]

    bad_defaults_cases: tuple[Any, ...] = ([], None, "true")
    for bad_defaults in bad_defaults_cases:
        bad = copy.deepcopy(policy)
        bad["defaults"] = bad_defaults
        with pytest.raises(SafetyViolationError):
            adapt_grid_policy(bad)


def test_grid_adapter_does_not_hardcode_shadow_mode_metric() -> None:
    adapter_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "boylenet_ecosystem"
        / "adapters"
        / "grid_adapter.py"
    )
    tree = ast.parse(adapter_path.read_text(encoding="utf-8"), filename=str(adapter_path))
    adapt_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "adapt_grid_policy"
    )
    for node in ast.walk(adapt_fn):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "shadow_mode"
                    and isinstance(v, ast.Constant)
                    and isinstance(v.value, bool)
                ):
                    raise AssertionError(
                        "adapt_grid_policy must derive shadow_mode, not hardcode it"
                    )


@pytest.mark.parametrize("version", ["1.0.0", "0.9.0"])
def test_integrations_allowlist_strict_false_and_mode_guards(version: str) -> None:
    policy, job, telem = grid_synthetic_fixtures()
    policy["schema_version"] = version

    unsafe_mutations: list[dict[str, Any]] = []

    def _with_integrations(val: Any) -> dict[str, Any]:
        p = copy.deepcopy(policy)
        p["integrations"] = val
        return p

    # Non-dict integrations
    for bad_int in ([{"systemd_broker": {"enabled": True}}], None, "disabled"):
        unsafe_mutations.append(_with_integrations(bad_int))

    # Unknown integration key (even with enabled=False)
    unsafe_mutations.append(_with_integrations({"unknown_actuator": {"enabled": False}}))

    # Non-dict integration config
    unsafe_mutations.append(_with_integrations({"systemd_broker": True}))

    # Enabled not strictly False across kubernetes_webhook, systemd_broker, relay_hook, prometheus
    for name in ("kubernetes_webhook", "systemd_broker", "relay_hook", "prometheus"):
        for bad_enabled in (True, 1, "true", None, "__OMIT__"):
            cfg: dict[str, Any] = {}
            if name == "kubernetes_webhook":
                cfg = {"failure_policy_non_critical": "Fail", "failure_policy_p0": "Fail"}
            elif name == "relay_hook":
                cfg = {"mode": "advisory"}
            if bad_enabled != "__OMIT__":
                cfg["enabled"] = bad_enabled
            unsafe_mutations.append(_with_integrations({name: cfg}))

    # relay_hook mode case variants & non-strings
    for bad_mode in ("enforced", "ENFORCED", "Enforced", None, 1, "live"):
        unsafe_mutations.append(
            _with_integrations({"relay_hook": {"enabled": False, "mode": bad_mode}})
        )

    # execution_mode explicit None, live_optional, case variant
    for bad_exec in (None, "live_optional", "SIMULATION_ONLY"):
        p = copy.deepcopy(policy)
        p["execution_mode"] = bad_exec
        unsafe_mutations.append(p)

    # chaos_profile non-dict or missing shadow_mode_only
    bad_chaos_cases: tuple[Any, ...] = ([], {"allow_fault_injection": True})
    for bad_chaos in bad_chaos_cases:
        p = copy.deepcopy(policy)
        p["chaos_profile"] = bad_chaos
        unsafe_mutations.append(p)

    for bad_policy in unsafe_mutations:
        with pytest.raises(SafetyViolationError):
            adapt_grid_policy(bad_policy)
        with pytest.raises(SafetyViolationError):
            simulate_dry_run_admission(bad_policy, job, telem)

    # Safe explicit allowlisted integrations with enabled=False pass
    safe = _with_integrations(
        {
            "kubernetes_webhook": {
                "enabled": False,
                "failure_policy_non_critical": "Fail",
                "failure_policy_p0": "Fail",
            },
            "systemd_broker": {"enabled": False, "control_socket": "/run/boylenet-grid.sock"},
            "relay_hook": {"enabled": False, "mode": "advisory"},
        }
    )
    assert adapt_grid_policy(safe).execution_mode == "simulation_only"


@pytest.mark.parametrize("version", ["1.0.0", "0.9.0"])
@pytest.mark.parametrize(
    "bad_telem",
    [
        {"ups": {"ups_primary_1500va": {"realpower_w": 185.0}}},  # node UPS missing, other present
        {"ups": {"ups_secondary_1500va": None}},  # node UPS reading None
        {"ups": {"ups_secondary_1500va": {"status": "DATASTALE"}}},  # lacks realpower_w
        {"ups": {"ups_secondary_1500va": {"realpower_w": None}}},  # realpower_w None
        {"ups": {"ups_secondary_1500va": {"realpower_w": "120.0"}}},  # non-numeric
        {"ups": {"ups_secondary_1500va": {"realpower_w": True}}},  # bool
        {"ups": {"ups_secondary_1500va": {"realpower_w": float("nan")}}},  # non-finite
        {"ups": {"ups_secondary_1500va": {"realpower_w": float("inf")}}},  # non-finite
    ],
)
def test_missing_or_invalid_target_ups_defers_fail_closed(
    version: str, bad_telem: dict[str, Any]
) -> None:
    policy, job, _ = grid_synthetic_fixtures()
    policy["schema_version"] = version
    res = simulate_dry_run_admission(policy, job, bad_telem)
    assert res.decision == "DEFER_FAIL_CLOSED"
    assert res.receipt.power_provenance == ()


def test_negative_realpower_and_null_node_ups_id() -> None:
    policy, job, telem = grid_synthetic_fixtures()
    with pytest.raises(ContractValidationError):
        simulate_dry_run_admission(
            policy,
            job,
            {"ups": {"ups_secondary_1500va": {"realpower_w": -5.0}}},
        )

    no_ups_policy = copy.deepcopy(policy)
    no_ups_policy["nodes"][0]["ups_id"] = None
    res = simulate_dry_run_admission(no_ups_policy, job, telem)
    assert res.decision == "DEFER_FAIL_CLOSED"
    assert res.receipt.power_provenance == ()


def test_circuit_feeds_format_supported_and_fail_closed() -> None:
    policy, job, telem = grid_synthetic_fixtures()
    cf_policy = copy.deepcopy(policy)
    cf_policy["nodes"] = [
        {
            "id": "node_build_1",
            "circuit_feeds": [
                {
                    "circuit_id": "circuit_b_20a",
                    "ups_id": "ups_secondary_1500va",
                    "feed_share": 1.0,
                }
            ],
        }
    ]
    admitted = simulate_dry_run_admission(cf_policy, job, telem)
    assert admitted.decision == "ADMIT_SIMULATED"
    assert admitted.circuit_id == "circuit_b_20a"
    assert admitted.receipt.power_provenance[0].power_w == 230.0

    # Other UPS only -> DEFER_FAIL_CLOSED
    other_only = {"ups": {"ups_primary_1500va": {"realpower_w": 185.0}}}
    assert simulate_dry_run_admission(cf_policy, job, other_only).decision == "DEFER_FAIL_CLOSED"

    # Unknown circuit inside circuit_feeds -> REJECT_UNKNOWN_MEMBER
    bad_cf = copy.deepcopy(cf_policy)
    bad_cf["nodes"][0]["circuit_feeds"][0]["circuit_id"] = "circuit_ghost"
    assert simulate_dry_run_admission(bad_cf, job, telem).decision == "REJECT_UNKNOWN_MEMBER"

    # Empty circuit_feeds -> REJECT_UNKNOWN_MEMBER
    empty_cf = copy.deepcopy(cf_policy)
    empty_cf["nodes"][0]["circuit_feeds"] = []
    assert simulate_dry_run_admission(empty_cf, job, telem).decision == "REJECT_UNKNOWN_MEMBER"

    # Dual feed with second UPS missing -> DEFER_FAIL_CLOSED
    dual_cf = copy.deepcopy(cf_policy)
    dual_cf["nodes"][0]["circuit_feeds"].append(
        {"circuit_id": "circuit_a_15a", "ups_id": "ups_primary_1500va", "feed_share": 0.5}
    )
    assert simulate_dry_run_admission(dual_cf, job, telem).decision == "ADMIT_SIMULATED"
    missing_second = {"ups": {"ups_secondary_1500va": {"realpower_w": 230.0}}}
    assert (
        simulate_dry_run_admission(dual_cf, job, missing_second).decision == "DEFER_FAIL_CLOSED"
    )


def test_simulate_dry_run_reuses_strict_circuit_validation_no_keyerror() -> None:
    """Missing/invalid circuit fields raise ContractValidationError (never uncaught KeyError)."""
    policy, job, telem = grid_synthetic_fixtures()

    bad_circuits: list[dict[str, Any]] = [
        {"id": "circuit_b_20a"},  # missing rated_amps -> must not raise KeyError
        {"id": "circuit_b_20a", "rated_amps": 0.0},
        {"id": "circuit_b_20a", "rated_amps": -20.0},
        {"id": "circuit_b_20a", "rated_amps": float("nan")},
        {"id": "circuit_b_20a", "rated_amps": float("inf")},
        {"id": "circuit_b_20a", "rated_amps": True},
        {"id": "circuit_b_20a", "rated_amps": "20"},
        {"id": "circuit_b_20a", "rated_amps": 20.0, "nominal_voltage_v": 0.0},
        {"id": "circuit_b_20a", "rated_amps": 20.0, "power_factor": 1.2},
        {"id": "circuit_b_20a", "rated_amps": 20.0, "continuous_load_factor": 1.5},
        {"id": "circuit_b_20a", "rated_amps": 20.0, "ambient_derate_factor": -0.5},
        {"rated_amps": 20.0},  # missing circuit id
    ]
    for bad_circ in bad_circuits:
        bad_pol = copy.deepcopy(policy)
        bad_pol["circuits"] = [bad_circ]
        with pytest.raises(ContractValidationError):
            adapt_grid_policy(bad_pol)
        with pytest.raises(ContractValidationError):
            simulate_dry_run_admission(bad_pol, job, telem)


@pytest.mark.parametrize(
    "bad_val", [-1.0, float("nan"), float("inf"), float("-inf"), True, "40", None]
)
def test_unmeasured_allowance_and_estimated_delta_require_non_neg_finite(bad_val: Any) -> None:
    policy, job, telem = grid_synthetic_fixtures()

    bad_unmeasured = copy.deepcopy(policy)
    bad_unmeasured["circuits"][1]["unmeasured_allowance_w"] = bad_val
    with pytest.raises(ContractValidationError):
        adapt_grid_policy(bad_unmeasured)
    with pytest.raises(ContractValidationError):
        simulate_dry_run_admission(bad_unmeasured, job, telem)

    bad_delta = copy.deepcopy(policy)
    bad_delta["workload_classes"]["rust_compile_heavy"]["estimated_delta_w"] = bad_val
    with pytest.raises(ContractValidationError):
        simulate_dry_run_admission(bad_delta, job, telem)


def test_zero_unmeasured_and_zero_delta_allowed() -> None:
    policy, job, telem = grid_synthetic_fixtures()
    policy["circuits"][1]["unmeasured_allowance_w"] = 0.0
    policy["workload_classes"]["rust_compile_heavy"]["estimated_delta_w"] = 0.0
    res = simulate_dry_run_admission(policy, job, telem)
    assert res.decision == "ADMIT_SIMULATED"
    assert res.projected_w == 230.0


def test_unknown_workload_class_rejected_fail_closed_no_default_150w() -> None:
    """Unknown workload_class never silently defaults to 150.0 W ADMIT_SIMULATED."""
    policy, job, telem = grid_synthetic_fixtures()

    unknown_wc_job = dict(job, workload_class="unregistered_heavy_gpu")
    res = simulate_dry_run_admission(policy, unknown_wc_job, telem)
    assert res.decision == "REJECT_UNKNOWN_MEMBER"
    assert res.projected_w == 0.0
    assert res.effective_cap_w == 0.0
    assert res.receipt.power_provenance == ()

    # Policy omitting workload_classes altogether also rejects fail-closed
    no_classes_policy = copy.deepcopy(policy)
    del no_classes_policy["workload_classes"]
    res2 = simulate_dry_run_admission(no_classes_policy, job, telem)
    assert res2.decision == "REJECT_UNKNOWN_MEMBER"

    # Malformed workload_classes or missing estimated_delta_w raises ContractValidationError
    bad_wc_type = copy.deepcopy(policy)
    bad_wc_type["workload_classes"] = ["rust_compile_heavy"]
    with pytest.raises(ContractValidationError):
        simulate_dry_run_admission(bad_wc_type, job, telem)

    missing_delta = copy.deepcopy(policy)
    missing_delta["workload_classes"]["rust_compile_heavy"] = {}
    with pytest.raises(ContractValidationError):
        simulate_dry_run_admission(missing_delta, job, telem)


def test_duplicate_circuit_and_node_ids_rejected() -> None:
    policy, job, telem = grid_synthetic_fixtures()

    dup_circuits = copy.deepcopy(policy)
    dup_circuits["circuits"].append(dict(dup_circuits["circuits"][0], rated_amps=30.0))
    with pytest.raises(ContractValidationError, match="duplicate circuit id"):
        adapt_grid_policy(dup_circuits)
    with pytest.raises(ContractValidationError, match="duplicate circuit id"):
        simulate_dry_run_admission(dup_circuits, job, telem)

    dup_nodes = copy.deepcopy(policy)
    dup_nodes["nodes"].append(dict(dup_nodes["nodes"][0]))
    with pytest.raises(ContractValidationError, match="duplicate node id"):
        simulate_dry_run_admission(dup_nodes, job, telem)

    dup_feeds = copy.deepcopy(policy)
    dup_feeds["nodes"] = [
        {
            "id": "node_build_1",
            "circuit_feeds": [
                {
                    "circuit_id": "circuit_b_20a",
                    "ups_id": "ups_secondary_1500va",
                    "feed_share": 0.5,
                },
                {
                    "circuit_id": "circuit_b_20a",
                    "ups_id": "ups_primary_1500va",
                    "feed_share": 0.5,
                },
            ],
        }
    ]
    with pytest.raises(ContractValidationError, match="duplicate circuit_id"):
        simulate_dry_run_admission(dup_feeds, job, telem)


def test_multi_circuit_evaluates_each_feed_cap_with_feed_share() -> None:
    """Evaluate every feed against its own circuit cap using feed_share."""
    policy, job, _ = grid_synthetic_fixtures()
    dual_policy = copy.deepcopy(policy)
    dual_policy["nodes"] = [
        {
            "id": "node_build_1",
            "circuit_feeds": [
                {
                    "circuit_id": "circuit_b_20a",  # cap = 1920 W, unmeasured = 40 W
                    "ups_id": "ups_secondary_1500va",
                    "feed_share": 0.5,
                },
                {
                    "circuit_id": "circuit_a_15a",  # cap = 1440 W, unmeasured = 40 W
                    "ups_id": "ups_primary_1500va",
                    "feed_share": 0.5,
                },
            ],
        }
    ]

    # Case 1: Secondary feed (15A = 1440W cap) exceeds its cap (40 + 1350 + 90 = 1480W > 1440W)
    # even though primary feed (20A = 1920W cap) has huge headroom (40 + 200 + 90 = 330W) and
    # even though combined sum (1770W) < 1920W! Must DEFER_CAPACITY on circuit_a_15a.
    telem_secondary_over = {
        "ups": {
            "ups_secondary_1500va": {"realpower_w": 200.0},
            "ups_primary_1500va": {"realpower_w": 1350.0},
        }
    }
    res_over = simulate_dry_run_admission(dual_policy, job, telem_secondary_over)
    assert res_over.decision == "DEFER_CAPACITY"
    assert res_over.circuit_id == "circuit_a_15a"
    assert res_over.projected_w == 1480.0
    assert res_over.effective_cap_w == 1440.0
    assert res_over.receipt.metrics["headroom_w"] == -40.0
    assert res_over.receipt.metrics["evaluated_circuits"] == 2

    # Case 2: Both independent circuits are safely within their own caps even though summing
    # both UPSes together (1100 + 1100 + 180 + 40 = 2420W) would exceed circuit_b_20a (1920W).
    # circuit_b_20a: 40 + 1100 + 90 = 1230 <= 1920 (headroom 690)
    # circuit_a_15a: 40 + 1100 + 90 = 1230 <= 1440 (headroom 210, limiting)
    telem_both_ok = {
        "ups": {
            "ups_secondary_1500va": {"realpower_w": 1100.0},
            "ups_primary_1500va": {"realpower_w": 1100.0},
        }
    }
    res_ok = simulate_dry_run_admission(dual_policy, job, telem_both_ok)
    assert res_ok.decision == "ADMIT_SIMULATED"
    assert res_ok.circuit_id == "circuit_a_15a"
    assert res_ok.projected_w == 1230.0
    assert res_ok.effective_cap_w == 1440.0
    assert res_ok.receipt.metrics["headroom_w"] == 210.0
    assert len(res_ok.receipt.power_provenance) == 2

    # Case 3: Invalid feed_share values and under-counted total feed_share < 1.0 fail closed
    for bad_share in (0.0, -0.5, 1.5, float("nan"), True, "0.5", None):
        bad_pol = copy.deepcopy(dual_policy)
        bad_pol["nodes"][0]["circuit_feeds"][0]["feed_share"] = bad_share
        with pytest.raises(ContractValidationError):
            simulate_dry_run_admission(bad_pol, job, telem_both_ok)

    undercounted = copy.deepcopy(dual_policy)
    undercounted["nodes"][0]["circuit_feeds"][0]["feed_share"] = 0.25
    undercounted["nodes"][0]["circuit_feeds"][1]["feed_share"] = 0.25
    with pytest.raises(ContractValidationError, match="total feed_share"):
        simulate_dry_run_admission(undercounted, job, telem_both_ok)


def test_shared_circuit_third_ups_and_root_dedup() -> None:
    """Include all root UPSes on touched circuits from ups_units and peer nodes."""
    from boylenet_ecosystem.opsec import OpsecViolationError

    policy, job, telem = grid_synthetic_fixtures()
    # Baseline: circuit_b_20a cap=1920, unmeasured=40, ups_secondary=230, delta=180 -> 450 W.
    base_res = simulate_dry_run_admission(policy, job, telem)
    assert base_res.decision == "ADMIT_SIMULATED"
    assert base_res.projected_w == 450.0
    assert base_res.receipt.timestamp_utc is None

    # 1. Third root UPS declared in ups_units only at 1700 W -> 40+230+1700+180=2150 > 1920.
    with_third_ups = copy.deepcopy(policy)
    with_third_ups["ups_units"] = [
        {"id": "ups_primary_1500va", "circuit_id": "circuit_a_15a", "parent_ups_id": None},
        {"id": "ups_secondary_1500va", "circuit_id": "circuit_b_20a", "parent_ups_id": None},
        {"id": "ups_third_1500va", "circuit_id": "circuit_b_20a", "parent_ups_id": None},
    ]
    telem_third_high = copy.deepcopy(telem)
    telem_third_high["ups"]["ups_third_1500va"] = {"realpower_w": 1700.0}
    res_cap = simulate_dry_run_admission(with_third_ups, job, telem_third_high)
    assert res_cap.decision == "DEFER_CAPACITY"
    assert res_cap.circuit_id == "circuit_b_20a"
    assert res_cap.projected_w == 2150.0
    assert res_cap.effective_cap_w == 1920.0
    assert len(res_cap.receipt.power_provenance) == 2

    # 2. Third root UPS missing telemetry -> DEFER_FAIL_CLOSED.
    res_missing = simulate_dry_run_admission(with_third_ups, job, telem)
    assert res_missing.decision == "DEFER_FAIL_CLOSED"
    assert res_missing.receipt.power_provenance == ()

    # 3. Third root UPS declared only via peer node feed (no ups_units).
    with_peer_node = copy.deepcopy(policy)
    with_peer_node["nodes"].append(
        {
            "id": "node_peer_2",
            "circuit_feeds": [
                {"circuit_id": "circuit_b_20a", "ups_id": "ups_peer_b", "feed_share": 1.0}
            ],
        }
    )
    telem_peer_high = copy.deepcopy(telem)
    telem_peer_high["ups"]["ups_peer_b"] = {"realpower_w": 1700.0}
    assert simulate_dry_run_admission(with_peer_node, job, telem_peer_high).decision == (
        "DEFER_CAPACITY"
    )
    assert simulate_dry_run_admission(with_peer_node, job, telem).decision == "DEFER_FAIL_CLOSED"

    # 4. Child UPS under ups_secondary_1500va must NOT be double-counted.
    with_child_ups = copy.deepcopy(policy)
    with_child_ups["ups_units"] = [
        {"id": "ups_secondary_1500va", "circuit_id": "circuit_b_20a", "parent_ups_id": None},
        {
            "id": "ups_child_desk",
            "circuit_id": "circuit_b_20a",
            "parent_ups_id": "ups_secondary_1500va",
        },
    ]
    with_child_ups["nodes"].append(
        {"id": "node_child", "circuit_id": "circuit_b_20a", "ups_id": "ups_child_desk"}
    )
    telem_with_child = copy.deepcopy(telem)
    telem_with_child["ups"]["ups_child_desk"] = {"realpower_w": 200.0}
    res_child = simulate_dry_run_admission(with_child_ups, job, telem_with_child)
    assert res_child.decision == "ADMIT_SIMULATED"
    assert res_child.projected_w == 450.0  # NOT 650.0
    assert len(res_child.receipt.power_provenance) == 1
    # Root present, child omitted -> still admits using root total.
    assert simulate_dry_run_admission(with_child_ups, job, telem).decision == "ADMIT_SIMULATED"
    # Root missing -> DEFER_FAIL_CLOSED.
    only_child_telem = {"ups": {"ups_child_desk": {"realpower_w": 200.0}}}
    assert simulate_dry_run_admission(with_child_ups, job, only_child_telem).decision == (
        "DEFER_FAIL_CLOSED"
    )

    # 5. Invalid ups_units structures fail closed.
    bad_ups_cases: list[Any] = [
        "not-a-list",
        [{"id": "u1", "circuit_id": "circuit_b_20a"}, {"id": "u1", "circuit_id": "circuit_b_20a"}],
        [{"id": "u1", "circuit_id": "ghost_circuit"}],
        [{"id": "u1", "circuit_id": "circuit_b_20a", "parent_ups_id": "missing_parent"}],
        [
            {"id": "u1", "circuit_id": "circuit_b_20a", "parent_ups_id": "u2"},
            {"id": "u2", "circuit_id": "circuit_b_20a", "parent_ups_id": "u1"},
        ],
    ]
    for bad_units in bad_ups_cases:
        bad_pol = copy.deepcopy(policy)
        bad_pol["ups_units"] = bad_units
        with pytest.raises(ContractValidationError):
            adapt_grid_policy(bad_pol)
        with pytest.raises(ContractValidationError):
            simulate_dry_run_admission(bad_pol, job, telem)

    # 6. Null ups_id still decodes and OPSEC-checks telemetry_raw.
    no_ups_pol = copy.deepcopy(policy)
    no_ups_pol["nodes"][0]["ups_id"] = None
    leaked_ip = "192." + "168.42.9"
    with pytest.raises(OpsecViolationError):
        simulate_dry_run_admission(no_ups_pol, job, {"note": leaked_ip})


def test_feed_permutation_invariance_and_tie_breaking() -> None:
    """Results and payload_sha256 are invariant under feed permutations."""
    import itertools

    policy, job, _ = grid_synthetic_fixtures()
    feeds = [
        {"circuit_id": "circuit_b_20a", "ups_id": "ups_secondary_1500va", "feed_share": 0.5},
        {"circuit_id": "circuit_a_15a", "ups_id": "ups_primary_1500va", "feed_share": 0.5},
    ]

    # Distinct UPS readings (200 W vs 900 W)
    telem_distinct = {
        "ups": {
            "ups_secondary_1500va": {"realpower_w": 200.0},
            "ups_primary_1500va": {"realpower_w": 900.0},
        }
    }
    p_fwd = copy.deepcopy(policy)
    p_fwd["nodes"] = [{"id": "node_build_1", "circuit_feeds": feeds}]
    p_rev = copy.deepcopy(policy)
    p_rev["nodes"] = [{"id": "node_build_1", "circuit_feeds": list(reversed(feeds))}]
    r1 = simulate_dry_run_admission(p_fwd, job, telem_distinct)
    r2 = simulate_dry_run_admission(p_rev, job, telem_distinct)
    assert r1.decision == r2.decision
    assert r1.circuit_id == r2.circuit_id
    assert r1.projected_w == r2.projected_w
    assert r1.effective_cap_w == r2.effective_cap_w
    assert r1.receipt.power_provenance == r2.receipt.power_provenance
    assert r1.receipt.payload_sha256 == r2.receipt.payload_sha256

    # Equal headroom tie (both 310.0 W): always selects lexicographically first circuit_id.
    telem_tie = {
        "ups": {
            "ups_secondary_1500va": {"realpower_w": 1480.0},  # 1920 - 40 - 1480 - 90 = 310
            "ups_primary_1500va": {"realpower_w": 1000.0},  # 1440 - 40 - 1000 - 90 = 310
        }
    }
    t1 = simulate_dry_run_admission(p_fwd, job, telem_tie)
    t2 = simulate_dry_run_admission(p_rev, job, telem_tie)
    assert t1.circuit_id == "circuit_a_15a"
    assert t2.circuit_id == "circuit_a_15a"
    assert t1.projected_w == t2.projected_w == 1130.0
    assert t1.effective_cap_w == t2.effective_cap_w == 1440.0
    assert t1.receipt.power_provenance == t2.receipt.power_provenance
    assert t1.receipt.payload_sha256 == t2.receipt.payload_sha256

    # All 6 permutations of a 3-feed node produce identical outputs & SHA-256.
    pol3 = copy.deepcopy(policy)
    pol3["circuits"].append(
        {
            "id": "circuit_c_20a",
            "rated_amps": 20.0,
            "nominal_voltage_v": 120.0,
            "power_factor": 1.0,
            "continuous_load_factor": 0.80,
            "ambient_derate_factor": 1.0,
            "unmeasured_allowance_w": 40.0,
        }
    )
    feeds3 = [
        {"circuit_id": "circuit_c_20a", "ups_id": "ups_c", "feed_share": 0.4},
        {"circuit_id": "circuit_b_20a", "ups_id": "ups_b", "feed_share": 0.3},
        {"circuit_id": "circuit_a_15a", "ups_id": "ups_a", "feed_share": 0.3},
    ]
    telem3 = {
        "ups": {
            "ups_a": {"realpower_w": 110.0},
            "ups_b": {"realpower_w": 320.0},
            "ups_c": {"realpower_w": 550.0},
        }
    }
    sigs = set()
    for perm in itertools.permutations(feeds3):
        p = copy.deepcopy(pol3)
        p["nodes"] = [{"id": "node_build_1", "circuit_feeds": list(perm)}]
        res = simulate_dry_run_admission(p, job, telem3)
        sigs.add(
            (
                res.decision,
                res.circuit_id,
                res.projected_w,
                res.effective_cap_w,
                res.receipt.power_provenance,
                res.receipt.payload_sha256,
            )
        )
    assert len(sigs) == 1


def test_upstream_list_workload_classes_timestamp_and_overflow_guards() -> None:
    """List-form workload_classes, caller/None timestamp, overflow rejection."""
    policy, job, telem = grid_synthetic_fixtures()
    list_pol = copy.deepcopy(policy)
    list_pol["workload_classes"] = [
        {"id": "rust_compile_heavy", "base_delta_w": 260.0},
        {"id": "gpu_inference_batch", "base_delta_w": 220.0},
    ]
    res = simulate_dry_run_admission(list_pol, job, telem)
    assert res.decision == "ADMIT_SIMULATED"
    assert res.projected_w == 530.0  # 40 + 230 + 260
    assert res.receipt.timestamp_utc is None

    stamped = simulate_dry_run_admission(
        list_pol, job, telem, timestamp_utc="2026-12-26T01:02:03Z"
    )
    assert stamped.receipt.timestamp_utc == "2026-12-26T01:02:03Z"

    # Duplicate / missing / conflicting workload_classes rejected in both entry points.
    dup_wc = copy.deepcopy(list_pol)
    dup_wc["workload_classes"].append({"id": "rust_compile_heavy", "base_delta_w": 100.0})
    with pytest.raises(ContractValidationError, match="duplicate workload_class"):
        adapt_grid_policy(dup_wc)
    with pytest.raises(ContractValidationError, match="duplicate workload_class"):
        simulate_dry_run_admission(dup_wc, job, telem)

    conflict_wc = copy.deepcopy(list_pol)
    conflict_wc["workload_classes"][0]["estimated_delta_w"] = 180.0
    with pytest.raises(ContractValidationError, match="conflicting"):
        simulate_dry_run_admission(conflict_wc, job, telem)

    # adapt_grid_policy validates nodes & workload_classes.
    bad_nodes = copy.deepcopy(policy)
    bad_nodes["nodes"] = "x"
    with pytest.raises(ContractValidationError):
        adapt_grid_policy(bad_nodes)

    neg_delta = copy.deepcopy(policy)
    neg_delta["workload_classes"]["rust_compile_heavy"]["estimated_delta_w"] = -10.0
    with pytest.raises(ContractValidationError):
        adapt_grid_policy(neg_delta)

    # Huge integer rated_amps or count raises ContractValidationError (not OverflowError).
    huge_amps = copy.deepcopy(policy)
    huge_amps["circuits"][0]["rated_amps"] = 10**400
    with pytest.raises(ContractValidationError):
        adapt_grid_policy(huge_amps)
    with pytest.raises(ContractValidationError):
        simulate_dry_run_admission(huge_amps, job, telem)

    huge_count = dict(job, count=10**400)
    with pytest.raises(ContractValidationError):
        simulate_dry_run_admission(policy, huge_count, telem)


def test_peer_malformed_feed_fails_closed_never_drops_reading() -> None:
    """Malformed peer node feeds must never silently drop a valid 1700W UPS."""
    policy, job, telem = grid_synthetic_fixtures()
    telem_high = copy.deepcopy(telem)
    telem_high["ups"]["ups_peer_b"] = {"realpower_w": 1700.0}

    # Blank, whitespace, and non-string ups_id on another peer feed -> ContractValidationError.
    for bad_uid in ("", "   ", 123):
        p_bad = copy.deepcopy(policy)
        p_bad["nodes"].append(
            {
                "id": "node_peer_bad",
                "circuit_feeds": [
                    {"circuit_id": "circuit_b_20a", "ups_id": "ups_peer_b", "feed_share": 0.5},
                    {"circuit_id": "circuit_a_15a", "ups_id": bad_uid, "feed_share": 0.5},
                ],
            }
        )
        with pytest.raises(ContractValidationError, match="ups_id"):
            simulate_dry_run_admission(p_bad, job, telem_high)

    # Single-circuit blank ups_id on peer node -> ContractValidationError.
    p_single_blank = copy.deepcopy(policy)
    p_single_blank["nodes"].append(
        {"id": "node_peer_blank", "circuit_id": "circuit_b_20a", "ups_id": ""}
    )
    with pytest.raises(ContractValidationError, match="ups_id"):
        simulate_dry_run_admission(p_single_blank, job, telem_high)

    # Unparseable peer feeds (empty list, non-dict entry, blank circuit_id) -> DEFER_FAIL_CLOSED.
    malformed_peer_feeds: list[Any] = [
        [],
        ["not-a-mapping"],
        [
            {"circuit_id": "circuit_b_20a", "ups_id": "ups_peer_b", "feed_share": 0.5},
            {"circuit_id": "", "ups_id": "ups_other", "feed_share": 0.5},
        ],
    ]
    for bad_feeds in malformed_peer_feeds:
        p_mal = copy.deepcopy(policy)
        p_mal["nodes"].append({"id": "node_peer_malformed", "circuit_feeds": bad_feeds})
        res = simulate_dry_run_admission(p_mal, job, telem_high)
        assert res.decision == "DEFER_FAIL_CLOSED"
        assert res.receipt.power_provenance == ()

    # Valid peer feed with null ups_id on another circuit still accounts for the 1700W UPS.
    p_null_other = copy.deepcopy(policy)
    p_null_other["nodes"].append(
        {
            "id": "node_peer_null_other",
            "circuit_feeds": [
                {"circuit_id": "circuit_b_20a", "ups_id": "ups_peer_b", "feed_share": 0.5},
                {"circuit_id": "circuit_a_15a", "ups_id": None, "feed_share": 0.5},
            ],
        }
    )
    res_cap = simulate_dry_run_admission(p_null_other, job, telem_high)
    assert res_cap.decision == "DEFER_CAPACITY"
    assert res_cap.projected_w == 2150.0


def test_feed_share_exact_rational_sum_all_permutations() -> None:
    """All 6 permutations of [0.1, 0.2, 0.699999999] agree identically."""
    import itertools

    policy, job, _ = grid_synthetic_fixtures()
    pol3 = copy.deepcopy(policy)
    pol3["circuits"].append(
        {
            "id": "circuit_c_20a",
            "rated_amps": 20.0,
            "nominal_voltage_v": 120.0,
            "power_factor": 1.0,
            "continuous_load_factor": 0.80,
            "ambient_derate_factor": 1.0,
            "unmeasured_allowance_w": 40.0,
        }
    )
    telem3 = {
        "ups": {
            "ups_a": {"realpower_w": 100.0},
            "ups_b": {"realpower_w": 100.0},
            "ups_c": {"realpower_w": 100.0},
        }
    }

    # All 6 permutations of share order for fixed feeds produce identical output & SHA-256.
    fixed_feeds = [
        {"circuit_id": "circuit_a_15a", "ups_id": "ups_a", "feed_share": 0.1},
        {"circuit_id": "circuit_b_20a", "ups_id": "ups_b", "feed_share": 0.2},
        {"circuit_id": "circuit_c_20a", "ups_id": "ups_c", "feed_share": 0.699999999},
    ]
    sigs = set()
    for perm in itertools.permutations(fixed_feeds):
        p = copy.deepcopy(pol3)
        p["nodes"] = [{"id": "node_build_1", "circuit_feeds": list(perm)}]
        res = simulate_dry_run_admission(p, job, telem3)
        assert res.decision == "ADMIT_SIMULATED"
        sigs.add(
            (
                res.decision,
                res.circuit_id,
                res.projected_w,
                res.effective_cap_w,
                res.receipt.power_provenance,
                res.receipt.payload_sha256,
            )
        )
    assert len(sigs) == 1

    # Assigning all 6 share permutations across fixed circuits yields 6/6 ADMIT_SIMULATED.
    outcomes = []
    for shares in itertools.permutations([0.1, 0.2, 0.699999999]):
        p = copy.deepcopy(pol3)
        p["nodes"] = [
            {
                "id": "node_build_1",
                "circuit_feeds": [
                    {"circuit_id": "circuit_a_15a", "ups_id": "ups_a", "feed_share": shares[0]},
                    {"circuit_id": "circuit_b_20a", "ups_id": "ups_b", "feed_share": shares[1]},
                    {"circuit_id": "circuit_c_20a", "ups_id": "ups_c", "feed_share": shares[2]},
                ],
            }
        ]
        outcomes.append(simulate_dry_run_admission(p, job, telem3).decision)
    assert outcomes == ["ADMIT_SIMULATED"] * 6

    # Slightly below tolerance (sum == 0.999999998) rejects in all 6 permutations.
    for shares in itertools.permutations([0.1, 0.2, 0.699999998]):
        p = copy.deepcopy(pol3)
        p["nodes"] = [
            {
                "id": "node_build_1",
                "circuit_feeds": [
                    {"circuit_id": "circuit_a_15a", "ups_id": "ups_a", "feed_share": shares[0]},
                    {"circuit_id": "circuit_b_20a", "ups_id": "ups_b", "feed_share": shares[1]},
                    {"circuit_id": "circuit_c_20a", "ups_id": "ups_c", "feed_share": shares[2]},
                ],
            }
        ]
        with pytest.raises(ContractValidationError, match="total feed_share"):
            simulate_dry_run_admission(p, job, telem3)
