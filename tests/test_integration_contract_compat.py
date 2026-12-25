"""Backward/forward compatibility of the versioned (v1/v2) integration contracts.

Covers a v1 payload read by a v2 reader, a v2 (and future v3) payload read by a
v1 reader, critical extensions, exact-version strictness, fail-closed rejection
of malformed documents, and Grid's simulation-only safety fields.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from typing import Any

import pytest

from boylenet_ecosystem.contracts import ContractValidationError, SafetyViolationError
from boylenet_ecosystem.integration_contracts import (
    FAMILY_PEERS,
    FAMILY_SPECS,
    INTEGRATION_FAMILIES,
    ContractRead,
    ForwardCompatibilityError,
    critical_capable_fields,
    downgrade_document,
    extension_fields,
    read_contract,
    schema_version_for,
    upgrade_document,
)
from boylenet_ecosystem.integration_fixtures import build_reference_documents
from boylenet_ecosystem.integration_pipeline import run_integration_pipeline
from boylenet_ecosystem.opsec import OpsecViolationError
from boylenet_ecosystem.strict_json import canonical_dumps, strict_dumps

Mutator = Callable[[dict[str, Any]], None]


def _no_entry_points(_group: str) -> Iterable[Any]:
    return ()


def _docs(version: int = 2) -> dict[str, dict[str, Any]]:
    return build_reference_documents(version=version, as_peers=True)


def _doc(family: str, version: int = 2) -> dict[str, Any]:
    return copy.deepcopy(_docs(version)[family])


def _leaf(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _strip_extensions(value: Any, names: set[str]) -> Any:
    """Independent v2 -> v1 projection: drop every extension field at any depth."""
    if isinstance(value, dict):
        return {k: _strip_extensions(v, names) for k, v in value.items() if k not in names}
    if isinstance(value, list):
        return [_strip_extensions(item, names) for item in value]
    return value


def _run(**kwargs: Any) -> dict[str, Any]:
    return run_integration_pipeline(entry_points_fn=_no_entry_points, **kwargs)


# ------------------------------------------------------------------ v1 payload -> v2 reader


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
def test_v1_payload_read_by_v2_reader_is_upgraded_with_neutral_defaults(family: str) -> None:
    v1 = _doc(family, 1)
    assert v1["schema_version"] == f"boylenet.integration.{family}.v1"

    read = read_contract(v1, family=family, reader_version=2)
    assert isinstance(read, ContractRead)
    assert (read.document_version, read.reader_version, read.compat) == (1, 2, "upgraded")
    assert read.ignored_fields == ()
    assert read.critical_extensions == ()
    # Every field added in v2 was defaulted, and nothing else was.
    assert {_leaf(path) for path in read.defaulted_fields} == set(extension_fields(family))

    # A v1 document means the same thing to every reader.
    as_v1 = read_contract(v1, family=family, reader_version=1)
    assert as_v1.compat == "exact"
    assert as_v1.defaulted_fields == ()
    assert as_v1.body == read.body
    assert as_v1.body_sha256() == read.body_sha256()

    # Writing the defaults out explicitly does not change the meaning either.
    explicit = upgrade_document(v1, family=family)
    assert explicit["schema_version"] == f"boylenet.integration.{family}.v2"
    assert explicit["critical_extensions"] == []
    reread = read_contract(explicit, family=family, reader_version=2)
    assert reread.compat == "exact"
    assert reread.defaulted_fields == ()
    assert reread.body == read.body
    assert reread.document_sha256 != read.document_sha256


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
def test_upgrade_then_downgrade_round_trips_a_v1_document(family: str) -> None:
    v1 = _doc(family, 1)
    assert downgrade_document(upgrade_document(v1, family=family), family=family) == v1
    assert read_contract(v1, family=family, reader_version=1).to_document() == v1


# ------------------------------------------------------- v2 / v3 payload -> v1 graceful reader


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
def test_v2_payload_read_by_v1_reader_degrades_gracefully(family: str) -> None:
    v2 = _doc(family, 2)
    extensions = set(extension_fields(family))
    assert extensions, "every family gained at least one field in v2"

    read = read_contract(v2, family=family, reader_version=1)
    assert (read.document_version, read.reader_version, read.compat) == (2, 1, "downgraded")
    assert read.defaulted_fields == ()
    assert {_leaf(path) for path in read.ignored_fields} == extensions

    expected_v1 = _strip_extensions(v2, extensions)
    expected_v1["schema_version"] = f"boylenet.integration.{family}.v1"
    assert downgrade_document(v2, family=family) == expected_v1
    assert read.body == read_contract(expected_v1, family=family, reader_version=1).body


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
@pytest.mark.parametrize("reader_version", [1, 2])
def test_future_v3_payload_is_ignored_gracefully_unless_declared_critical(
    family: str, reader_version: int
) -> None:
    v3 = _doc(family, 2)
    v3["schema_version"] = schema_version_for(family, 3)
    v3["body"]["future_annotation"] = {"anything": [1, 2, 3]}
    v3["future_header"] = "opaque"

    read = read_contract(v3, family=family, reader_version=reader_version)
    assert (read.document_version, read.compat) == (3, "downgraded")
    assert "body.future_annotation" in read.ignored_fields
    assert "$.future_header" in read.ignored_fields
    baseline = read_contract(_doc(family, 2), family=family, reader_version=reader_version)
    assert read.body == baseline.body

    v3["critical_extensions"] = ["future_annotation"]
    with pytest.raises(ForwardCompatibilityError, match="future_annotation"):
        read_contract(v3, family=family, reader_version=reader_version)


def _set_circuit_load_factor(body: dict[str, Any]) -> None:
    body["circuits"][0]["continuous_load_factor"] = 0.7


def _set_transient_margin(body: dict[str, Any]) -> None:
    body["transient_margin_w"] = 30.0


def _set_ambient_derate(body: dict[str, Any]) -> None:
    body["ambient_derate_factor"] = 0.9


def _set_result_pin(body: dict[str, Any]) -> None:
    body["pinned_result_sha256"] = "ab" * 32


TIGHTENING_CASES: list[tuple[str, str, Mutator]] = [
    ("atlas_capability", "continuous_load_factor", _set_circuit_load_factor),
    ("grid_envelope", "transient_margin_w", _set_transient_margin),
    ("grid_envelope", "ambient_derate_factor", _set_ambient_derate),
    ("bench_plan", "pinned_result_sha256", _set_result_pin),
]


def test_tightening_matrix_covers_every_critical_capable_field() -> None:
    declared = {
        (family, name)
        for family in INTEGRATION_FAMILIES
        for name in critical_capable_fields(family)
    }
    assert declared == {(family, name) for family, name, _ in TIGHTENING_CASES}


@pytest.mark.parametrize(("family", "name", "mutate"), TIGHTENING_CASES)
def test_tightening_extension_must_be_critical_and_stops_v1_readers(
    family: str, name: str, mutate: Mutator
) -> None:
    doc = _doc(family, 2)
    mutate(doc["body"])

    # Not declared critical: a malformed v2 document, refused by every reader.
    for reader_version in (1, 2):
        with pytest.raises(ContractValidationError, match="critical_extensions"):
            read_contract(doc, family=family, reader_version=reader_version)

    doc["critical_extensions"] = [name]
    read = read_contract(doc, family=family, reader_version=2)
    assert read.compat == "exact"
    assert read.critical_extensions == (name,)
    assert read.to_document() == doc

    # A v1 reader cannot honour the tighter limit, so it must not silently drop it.
    with pytest.raises(ForwardCompatibilityError, match=name):
        read_contract(doc, family=family, reader_version=1)
    with pytest.raises(ForwardCompatibilityError, match=name):
        downgrade_document(doc, family=family)


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
def test_non_tightening_extension_may_also_be_marked_critical(family: str) -> None:
    name = sorted(extension_fields(family))[0]
    doc = _doc(family, 2)
    doc["critical_extensions"] = [name]
    assert name in read_contract(doc, family=family, reader_version=2).critical_extensions
    with pytest.raises(ForwardCompatibilityError):
        read_contract(doc, family=family, reader_version=1)


def _loosen_load_factor(body: dict[str, Any]) -> None:
    body["circuits"][0]["continuous_load_factor"] = 0.9


def _loosen_derate(body: dict[str, Any]) -> None:
    body["ambient_derate_factor"] = 1.1


def _negative_margin(body: dict[str, Any]) -> None:
    body["transient_margin_w"] = -5.0


@pytest.mark.parametrize(
    ("family", "mutate"),
    [
        ("atlas_capability", _loosen_load_factor),
        ("grid_envelope", _loosen_derate),
        ("grid_envelope", _negative_margin),
    ],
)
def test_safety_extensions_can_only_tighten(family: str, mutate: Mutator) -> None:
    doc = _doc(family, 2)
    mutate(doc["body"])
    doc["critical_extensions"] = sorted(critical_capable_fields(family))
    with pytest.raises(ContractValidationError):
        read_contract(doc, family=family, reader_version=2)


# ---------------------------------------------------------------- exact-version strictness


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
@pytest.mark.parametrize("reader_version", [1, 2])
def test_v1_document_may_not_carry_v2_fields(family: str, reader_version: int) -> None:
    smuggled = _doc(family, 2)
    smuggled["schema_version"] = schema_version_for(family, 1)
    with pytest.raises(ContractValidationError):
        read_contract(smuggled, family=family, reader_version=reader_version)


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
@pytest.mark.parametrize("version", [1, 2])
def test_same_version_documents_reject_unknown_fields(family: str, version: int) -> None:
    for target in ("body", "header"):
        doc = _doc(family, version)
        if target == "body":
            doc["body"]["surprise"] = 1
        else:
            doc["surprise"] = 1
        with pytest.raises(ContractValidationError, match="surprise"):
            read_contract(doc, family=family, reader_version=version)

    doc = _doc(family, version)
    doc["critical_extensions"] = ["surprise"]
    with pytest.raises(ContractValidationError):
        read_contract(doc, family=family, reader_version=version)


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
def test_v1_document_cannot_declare_a_v2_critical_extension(family: str) -> None:
    doc = _doc(family, 1)
    doc["critical_extensions"] = [sorted(extension_fields(family))[0]]
    with pytest.raises(ContractValidationError):
        read_contract(doc, family=family, reader_version=2)


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
def test_cross_family_schema_tags_are_rejected(family: str) -> None:
    for other in INTEGRATION_FAMILIES:
        if other == family:
            continue
        with pytest.raises(ContractValidationError):
            read_contract(_doc(family), family=other)
        relabelled = _doc(family)
        relabelled["schema_version"] = schema_version_for(other, 2)
        with pytest.raises(ContractValidationError):
            read_contract(relabelled, family=other)


def test_unknown_family_and_reader_version_are_rejected() -> None:
    with pytest.raises(ContractValidationError):
        read_contract(_doc("bench_plan"), family="not_a_family")
    for bad_version in (0, 3, True, 2.0, "2", None):
        with pytest.raises(ContractValidationError):
            read_contract(_doc("bench_plan"), family="bench_plan", reader_version=bad_version)  # type: ignore[arg-type]


# ----------------------------------------------------------------- fail-closed: malformed


def _header_mutations() -> list[tuple[str, Mutator]]:
    def setter(key: str, value: Any) -> Mutator:
        return lambda doc: doc.__setitem__(key, value)

    def dropper(key: str) -> Mutator:
        return lambda doc: doc.__delitem__(key)

    cases: list[tuple[str, Mutator]] = [
        (f"drop:{key}", dropper(key))
        for key in ("schema_version", "producer", "synthetic", "critical_extensions", "body")
    ]
    for label, value in (
        ("none", None),
        ("int", 2),
        ("bool", True),
        ("v0", "boylenet.integration.bench_plan.v0"),
        ("v1000", "boylenet.integration.bench_plan.v1000"),
        ("leading-zero", "boylenet.integration.bench_plan.v02"),
        ("uppercase", "BOYLENET.INTEGRATION.BENCH_PLAN.V2"),
        ("padded", " boylenet.integration.bench_plan.v2"),
        ("newline", "boylenet.integration.bench_plan.v2\n"),
        ("foreign", "boylenet.ecosystem.receipt.v1"),
    ):
        cases.append((f"schema_version:{label}", setter("schema_version", value)))
    for label, prod_value in (
        ("other-project", "boylenet-grid"),
        ("unknown", "somebody-else"),
        ("none", None),
        ("list", ["boylenet-bench"]),
    ):
        cases.append((f"producer:{label}", setter("producer", prod_value)))
    for label, synth_value in (("string", "true"), ("int", 1), ("none", None)):
        cases.append((f"synthetic:{label}", setter("synthetic", synth_value)))
    for label, crit_value in (
        ("none", None),
        ("string", "pinned_result_sha256"),
        ("duplicate", ["pinned_result_sha256", "pinned_result_sha256"]),
        ("non-string", [1]),
        ("empty-string", [""]),
    ):
        cases.append((f"critical:{label}", setter("critical_extensions", crit_value)))
    for label, body_value in (("none", None), ("list", []), ("string", "{}"), ("int", 0)):
        cases.append((f"body:{label}", setter("body", body_value)))
    return cases


@pytest.mark.parametrize(
    ("label", "mutate"), _header_mutations(), ids=[label for label, _ in _header_mutations()]
)
def test_malformed_headers_fail_closed(label: str, mutate: Mutator) -> None:
    doc = _doc("bench_plan")
    mutate(doc)
    for reader_version in (1, 2):
        with pytest.raises(ContractValidationError):
            read_contract(doc, family="bench_plan", reader_version=reader_version)


def _body_mutations() -> list[tuple[str, str, Mutator]]:
    def at(path: tuple[Any, ...], value: Any) -> Mutator:
        def mutate(body: dict[str, Any]) -> None:
            target: Any = body
            for step in path[:-1]:
                target = target[step]
            target[path[-1]] = value

        return mutate

    def drop(path: tuple[Any, ...]) -> Mutator:
        def mutate(body: dict[str, Any]) -> None:
            target: Any = body
            for step in path[:-1]:
                target = target[step]
            del target[path[-1]]

        return mutate

    def duplicate_first(key: str) -> Mutator:
        return lambda body: body[key].append(copy.deepcopy(body[key][0]))

    atlas, grid, turing = "atlas_capability", "grid_envelope", "turing_kernels"
    place, bench = "placement_profile", "bench_plan"
    return [
        (atlas, "device-id-uppercase", at(("devices", 0, "device_id"), "GPU-01")),
        (atlas, "device-id-dotted", at(("devices", 0, "device_id"), "gpu.example")),
        (atlas, "device-id-empty", at(("devices", 0, "device_id"), "")),
        (atlas, "device-id-too-long", at(("devices", 0, "device_id"), "a" * 65)),
        (atlas, "device-kind-unknown", at(("devices", 0, "kind"), "gpu_sm86")),
        (atlas, "peak-empty", at(("devices", 0, "peak_gflops"), {})),
        (atlas, "peak-unknown-precision", at(("devices", 0, "peak_gflops"), {"fp64": 1.0})),
        (atlas, "peak-zero", at(("devices", 0, "peak_gflops"), {"fp32": 0.0})),
        (atlas, "peak-bool", at(("devices", 0, "peak_gflops"), {"fp32": True})),
        (atlas, "bandwidth-string", at(("devices", 0, "mem_bandwidth_gbs"), "320")),
        (atlas, "bandwidth-nan", at(("devices", 0, "mem_bandwidth_gbs"), float("nan"))),
        (atlas, "bandwidth-inf", at(("devices", 0, "mem_bandwidth_gbs"), float("inf"))),
        (atlas, "bandwidth-huge", at(("devices", 0, "mem_bandwidth_gbs"), 10**400)),
        (atlas, "power-negative", at(("devices", 0, "idle_power_w"), -1.0)),
        (atlas, "active-below-idle", at(("devices", 0, "active_power_w"), 1.0)),
        (atlas, "tensor-cores-on-cpu", at(("devices", 1, "tensor_core_gflops"), {"int8": 5.0})),
        (
            atlas,
            "tensor-core-precision-unrunnable",
            at(("devices", 0, "peak_gflops"), {"fp32": 1.0}),
        ),
        (atlas, "memory-zero", at(("devices", 0, "memory_gb"), 0)),
        (atlas, "devices-empty", at(("devices",), [])),
        (atlas, "devices-not-list", at(("devices",), {"a": 1})),
        (atlas, "devices-duplicate", duplicate_first("devices")),
        (atlas, "nodes-duplicate", duplicate_first("nodes")),
        (atlas, "circuits-duplicate", duplicate_first("circuits")),
        (atlas, "node-unknown-circuit", at(("nodes", 0, "circuit_id"), "circuit-99")),
        (atlas, "node-unknown-device", at(("nodes", 0, "device_ids"), ["missing-device"])),
        (atlas, "node-no-devices", at(("nodes", 0, "device_ids"), [])),
        (atlas, "node-duplicate-device", at(("nodes", 0, "device_ids"), ["a", "a"])),
        (atlas, "node-missing-field", drop(("nodes", 0, "platform_idle_w"))),
        (atlas, "circuit-amps-zero", at(("circuits", 0, "rated_amps"), 0)),
        (atlas, "circuit-volts-negative", at(("circuits", 0, "nominal_voltage_v"), -120)),
        (atlas, "model-active-above-total", at(("model_profiles", 0, "active_params_b"), 99.0)),
        (atlas, "model-bits-zero", at(("model_profiles", 0, "bits_per_weight"), 0.5)),
        (grid, "baseline-empty", at(("circuit_baseline_w",), {})),
        (grid, "baseline-negative", at(("circuit_baseline_w", "circuit-15a"), -1.0)),
        (grid, "baseline-bad-key", at(("circuit_baseline_w",), {"Circuit 15A": 1.0})),
        (grid, "allowance-missing", drop(("unmeasured_allowance_w",))),
        (grid, "thermal-missing", drop(("thermal",))),
        (grid, "thermal-not-object", at(("thermal",), [])),
        (grid, "thermal-extra-field", at(("thermal", "fan_curve"), "auto")),
        (grid, "thermal-theta-zero", at(("thermal", "theta_c_per_w"), {"npu": 0.0})),
        (grid, "thermal-theta-unknown-kind", at(("thermal", "theta_c_per_w"), {"fpga": 1.0})),
        (grid, "thermal-guard-negative", at(("thermal", "guard_band_c"), -1.0)),
        (grid, "thermal-limit-string", at(("thermal", "limit_c"), "85")),
        (turing, "kernels-empty", at(("kernels",), [])),
        (turing, "kernel-flops-zero", at(("kernels", 0, "flops"), 0)),
        (turing, "kernel-bytes-negative", at(("kernels", 0, "bytes"), -1)),
        (turing, "kernel-precision-unknown", at(("kernels", 0, "precision"), "fp64")),
        (turing, "kernel-fraction-above-one", at(("kernels", 0, "tensor_core_fraction"), 1.01)),
        (turing, "kernel-fraction-negative", at(("kernels", 0, "tensor_core_fraction"), -0.1)),
        (turing, "kernels-duplicate", duplicate_first("kernels")),
        (turing, "speedup-below-one", at(("min_hybrid_speedup",), 0.5)),
        (place, "paths-empty", at(("paths",), [])),
        (place, "path-bandwidth-zero", at(("paths", 0, "bandwidth_gbps"), 0.0)),
        (place, "path-latency-negative", at(("paths", 0, "latency_ms"), -0.1)),
        (place, "path-no-nodes", at(("paths", 0, "node_ids"), [])),
        (place, "path-energy-negative", at(("paths", 0, "nj_per_bit"), -1.0)),
        (place, "paths-duplicate", duplicate_first("paths")),
        (place, "weights-both-zero", at(("weights",), {"latency": 0.0, "joule": 0.0})),
        (place, "weights-negative", at(("weights", "latency"), -1.0)),
        (place, "weights-missing-key", drop(("weights", "joule"))),
        (place, "mode-unknown", at(("multipath_mode",), "round_robin")),
        (bench, "seed-negative", at(("seed",), -1)),
        (bench, "seed-float", at(("seed",), 1.5)),
        (bench, "seed-bool", at(("seed",), True)),
        (bench, "seed-too-large", at(("seed",), 2**63)),
        (bench, "workloads-empty", at(("workloads",), [])),
        (bench, "workloads-duplicate", duplicate_first("workloads")),
        (bench, "calls-zero", at(("workloads", 0, "calls"), 0)),
        (bench, "calls-float", at(("workloads", 0, "calls"), 2.5)),
        (bench, "payload-negative", at(("workloads", 0, "payload_mb"), -1.0)),
        (bench, "pin-not-hex", at(("pinned_result_sha256",), "z" * 64)),
        (bench, "pin-uppercase", at(("pinned_result_sha256",), "AB" * 32)),
        (bench, "pin-short", at(("pinned_result_sha256",), "ab" * 31)),
    ]


@pytest.mark.parametrize(
    ("family", "label", "mutate"),
    _body_mutations(),
    ids=[f"{family}:{label}" for family, label, _ in _body_mutations()],
)
def test_malformed_bodies_fail_closed(family: str, label: str, mutate: Mutator) -> None:
    doc = _doc(family)
    mutate(doc["body"])
    with pytest.raises(ContractValidationError):
        read_contract(doc, family=family, reader_version=2)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{",
        b"[]",
        b"null",
        b'"text"',
        b"\xff\xfe",
        b'{"schema_version": 1, "schema_version": 2}',
        b'{"body": NaN}',
        '{"body": "\\ud800"}',
        '{"n":' + "9" * 5000 + "}",
        42,
        None,
        ["not", "a", "mapping"],
    ],
)
def test_non_documents_fail_closed(raw: Any) -> None:
    with pytest.raises(ContractValidationError):
        read_contract(raw, family="bench_plan")


def test_non_json_values_inside_a_mapping_fail_closed() -> None:
    for bad in ({"a", "b"}, b"bytes", object(), (1, 2)):
        doc = _doc("bench_plan")
        doc["body"]["workloads"] = bad
        with pytest.raises(ContractValidationError):
            read_contract(doc, family="bench_plan")
    deep: Any = "leaf"
    for _ in range(80):
        deep = [deep]
    doc = _doc("bench_plan")
    doc["body"]["workloads"] = deep
    with pytest.raises((ContractValidationError, OpsecViolationError)):
        read_contract(doc, family="bench_plan")


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
@pytest.mark.parametrize("version", [1, 2])
def test_json_text_bytes_and_mapping_inputs_agree(family: str, version: int) -> None:
    doc = _doc(family, version)
    from_mapping = read_contract(doc, family=family)
    for raw in (strict_dumps(doc), canonical_dumps(doc), strict_dumps(doc).encode("utf-8")):
        read = read_contract(raw, family=family)
        assert read.body == from_mapping.body
        assert read.document_sha256 == from_mapping.document_sha256


# ------------------------------------------------------------- Grid simulation-only safety


def _grid_doc(document_version: int) -> dict[str, Any]:
    doc = _doc("grid_envelope", min(document_version, 2))
    doc["schema_version"] = schema_version_for("grid_envelope", document_version)
    return doc


_MISSING = object()


@pytest.mark.parametrize("document_version", [1, 2, 3])
@pytest.mark.parametrize("reader_version", [1, 2])
@pytest.mark.parametrize("bad", [False, None, 1, 0, "true", "simulation_only", [], _MISSING])
def test_grid_envelope_requires_simulation_only_true(
    document_version: int, reader_version: int, bad: Any
) -> None:
    doc = _grid_doc(document_version)
    if bad is _MISSING:
        del doc["body"]["simulation_only"]
    else:
        doc["body"]["simulation_only"] = bad
    with pytest.raises(SafetyViolationError, match="simulation_only"):
        read_contract(doc, family="grid_envelope", reader_version=reader_version)


@pytest.mark.parametrize("document_version", [1, 2, 3])
@pytest.mark.parametrize("reader_version", [1, 2])
@pytest.mark.parametrize(
    "bad",
    [0.001, 1e-300, -1.0, 250, True, False, "0", "0.0", None, [0.0], _MISSING],
)
def test_grid_envelope_requires_zero_speculative_credit(
    document_version: int, reader_version: int, bad: Any
) -> None:
    doc = _grid_doc(document_version)
    if bad is _MISSING:
        del doc["body"]["speculative_credit_w"]
    else:
        doc["body"]["speculative_credit_w"] = bad
    with pytest.raises(SafetyViolationError, match="speculative_credit_w"):
        read_contract(doc, family="grid_envelope", reader_version=reader_version)


@pytest.mark.parametrize("reader_version", [1, 2])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 10**400])
def test_grid_envelope_rejects_non_finite_credit(reader_version: int, bad: Any) -> None:
    """Non-finite values are not JSON; the document is refused before any field is read."""
    doc = _grid_doc(2)
    doc["body"]["speculative_credit_w"] = bad
    with pytest.raises(ContractValidationError):
        read_contract(doc, family="grid_envelope", reader_version=reader_version)


@pytest.mark.parametrize("zero", [0, 0.0, -0.0])
@pytest.mark.parametrize("reader_version", [1, 2])
def test_grid_envelope_accepts_only_an_exact_zero_credit(zero: Any, reader_version: int) -> None:
    doc = _grid_doc(2)
    doc["body"]["speculative_credit_w"] = zero
    body = read_contract(doc, family="grid_envelope", reader_version=reader_version).body
    assert body["simulation_only"] is True
    assert body["speculative_credit_w"] == 0.0
    assert isinstance(body["speculative_credit_w"], float)


@pytest.mark.parametrize("reader_version", [1, 2])
def test_future_grid_document_cannot_smuggle_credit_through_an_unknown_field(
    reader_version: int,
) -> None:
    """Unknown fields are ignored, never honoured, so they cannot add headroom."""
    doc = _grid_doc(3)
    doc["body"]["forecast_headroom_credit_w"] = 500.0
    read = read_contract(doc, family="grid_envelope", reader_version=reader_version)
    assert "body.forecast_headroom_credit_w" in read.ignored_fields
    assert read.body["speculative_credit_w"] == 0.0
    assert "forecast_headroom_credit_w" not in read.body
    baseline = read_contract(_grid_doc(2), family="grid_envelope", reader_version=reader_version)
    assert read.body == baseline.body


# ----------------------------------------------------------------- spec / fixture coverage


def _field_names(spec: Any, *, since: int = 1) -> list[str]:
    """Every field name at any depth introduced at or after ``since``, duplicates kept."""
    names: list[str] = []
    for name, spec_field in spec.items():
        if spec_field.since >= since:
            names.append(name)
        if spec_field.children is not None:
            names.extend(_field_names(spec_field.children, since=since))
    return names


def _keys_at_any_depth(value: Any) -> set[str]:
    if isinstance(value, dict):
        found = set(value)
        for item in value.values():
            found |= _keys_at_any_depth(item)
        return found
    if isinstance(value, list):
        found = set()
        for item in value:
            found |= _keys_at_any_depth(item)
        return found
    return set()


@pytest.mark.parametrize("family", INTEGRATION_FAMILIES)
def test_field_names_are_unique_and_exercised_by_the_reference_documents(family: str) -> None:
    extension_names = _field_names(FAMILY_SPECS[family], since=2)
    assert len(extension_names) == len(set(extension_names)), (
        "critical_extensions names extension fields, so those names must be unique"
    )
    assert set(extension_names) == set(extension_fields(family))
    assert set(_field_names(FAMILY_SPECS[family])) <= _keys_at_any_depth(_doc(family, 2)["body"])
    assert all(since == 2 for since in extension_fields(family).values())
    assert _doc(family, 2)["producer"] == FAMILY_PEERS[family][0]


# ------------------------------------------------------- pipeline-level compatibility proofs


def test_pipeline_gives_v1_documents_the_same_meaning_under_both_readers() -> None:
    v1 = _docs(1)
    as_v1 = _run(documents=v1, reader_version=1)
    as_v2 = _run(documents=v1, reader_version=2)
    assert as_v1["pipeline_status"] == as_v2["pipeline_status"] == "PASS"
    assert as_v1["stages"] == as_v2["stages"]
    assert as_v1["manifest"]["result_sha256"] == as_v2["manifest"]["result_sha256"]
    assert {pin["compat"] for pin in as_v1["manifest"]["contract_pins"]} == {"exact"}
    assert {pin["compat"] for pin in as_v2["manifest"]["contract_pins"]} == {"upgraded"}
    assert as_v1["manifest"]["manifest_sha256"] != as_v2["manifest"]["manifest_sha256"]

    explicit = {family: upgrade_document(doc, family=family) for family, doc in v1.items()}
    upgraded = _run(documents=explicit, reader_version=2)
    assert upgraded["manifest"]["result_sha256"] == as_v2["manifest"]["result_sha256"]
    assert {pin["compat"] for pin in upgraded["manifest"]["contract_pins"]} == {"exact"}


def test_pipeline_v1_reader_treats_v2_documents_as_their_v1_projection() -> None:
    downgraded = _run(documents=_docs(2), reader_version=1)
    native = _run(documents=_docs(1), reader_version=1)
    assert downgraded["pipeline_status"] == native["pipeline_status"] == "PASS"
    assert downgraded["stages"] == native["stages"]
    assert downgraded["manifest"]["result_sha256"] == native["manifest"]["result_sha256"]
    assert {pin["compat"] for pin in downgraded["manifest"]["contract_pins"]} == {"downgraded"}
    for stage in downgraded["capability_report"]["stages"]:
        assert stage["ignored_field_count"] > 0
        assert stage["ignored_fields"]

    # The v2 reader does use the v2 fields, so the two readers legitimately differ.
    full = _run(documents=_docs(2), reader_version=2)
    assert full["manifest"]["result_sha256"] != downgraded["manifest"]["result_sha256"]
    assert full["manifest"]["result"]["sm75_regime_counts"]["WMMA"] > 0
    assert downgraded["manifest"]["result"]["sm75_regime_counts"] == {
        "SIMT": 5,
        "WMMA": 0,
        "HYBRID": 0,
    }


def test_pipeline_chains_mixed_contract_versions() -> None:
    mixed = _docs(2)
    mixed["atlas_capability"] = _docs(1)["atlas_capability"]
    mixed["placement_profile"] = _docs(1)["placement_profile"]
    result = _run(documents=mixed, reader_version=2)
    assert result["pipeline_status"] == "PASS"
    compat = {pin["family"]: pin["compat"] for pin in result["manifest"]["contract_pins"]}
    assert compat == {
        "atlas_capability": "upgraded",
        "grid_envelope": "exact",
        "turing_kernels": "exact",
        "placement_profile": "upgraded",
        "bench_plan": "exact",
    }
    # A v1 Atlas descriptor declares no tensor cores, so every SM75 kernel stays on SIMT.
    assert result["manifest"]["result"]["sm75_regime_counts"] == {"SIMT": 5, "WMMA": 0, "HYBRID": 0}
    assert result["stages"]["placement"]["multipath_mode"] == "single_best"
    assert result["stages"]["turing"]["moe"] == []


def test_pipeline_fails_closed_when_a_v1_reader_meets_a_critical_extension() -> None:
    docs = _docs(2)
    docs["grid_envelope"]["body"]["ambient_derate_factor"] = 0.9
    docs["grid_envelope"]["critical_extensions"] = ["ambient_derate_factor"]

    honoured = _run(documents=docs, reader_version=2)
    assert honoured["manifest"]["stage_chain"][1]["status"] == "OK"
    caps = {c["circuit_id"]: c["effective_cap_w"] for c in honoured["stages"]["grid"]["circuits"]}
    assert caps == {"circuit-15a": pytest.approx(1296.0), "circuit-20a": pytest.approx(1728.0)}

    refused = _run(documents=docs, reader_version=1)
    assert refused["pipeline_status"] == "FAIL_CLOSED"
    chain = {link["stage"]: link for link in refused["manifest"]["stage_chain"]}
    assert chain["grid"]["status"] == "FAIL_CLOSED"
    assert chain["grid"]["reason"].startswith("critical_extension_not_understood:")
    assert chain["placement"]["status"] == chain["bench"]["status"] == "BLOCKED"
    assert chain["atlas"]["status"] == chain["turing"]["status"] == "OK"
    assert refused["stages"]["grid"] is None
