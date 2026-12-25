"""Versioned (v1/v2) cross-project integration contracts with fail-closed readers.

Five independent projects each own one input document of the integration pipeline:

==================  ==============================  =====================================
family              owning project(s)               content
==================  ==============================  =====================================
atlas_capability    boylenet-atlas                  devices, nodes, branch circuits
grid_envelope       boylenet-grid                   simulation-only power/thermal envelope
turing_kernels      boylenet-turing                 kernel profiles for the SM75 roofline
placement_profile   triad, fabric, multipath        transport paths and scoring weights
bench_plan          boylenet-bench                  seed, workloads, optional result pin
==================  ==============================  =====================================

Compatibility rules, enforced by ``read_contract``:

* Evolution is additive. Every field defined by version N is required by, and
  means the same thing in, every later version.
* A v1 document keeps exactly its v1 meaning under every reader: fields added
  in v2 take neutral defaults that reproduce v1 behaviour.
* A newer document read by an older reader is accepted gracefully. Fields the
  reader does not know are ignored and reported, unless the document names one
  of them in ``critical_extensions``; then the reader fails closed.
* A v2 field that tightens a safety limit must be listed in
  ``critical_extensions`` whenever its value is not neutral, so an older reader
  can never silently drop a tighter limit. Tightening fields cannot loosen.
* Grid's ``simulation_only`` and ``speculative_credit_w`` fields exist in every
  version and are enforced by every reader.

No sibling project is imported; documents are plain JSON-compatible data.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final

from boylenet_ecosystem.contracts import ContractValidationError, SafetyViolationError
from boylenet_ecosystem.opsec import (
    OpsecViolationError,
    assert_opsec_clean,
    scan_text_for_opsec,
)
from boylenet_ecosystem.strict_json import (
    StrictJSONError,
    canonical_sha256,
    is_exact_int,
    is_finite_number,
    strict_loads,
)

INTEGRATION_SCHEMA_PREFIX: Final[str] = "boylenet.integration"
LATEST_CONTRACT_VERSION: Final[int] = 2
SUPPORTED_READER_VERSIONS: Final[tuple[int, ...]] = (1, 2)
REFERENCE_PRODUCER: Final[str] = "boylenet-ecosystem"

INTEGRATION_FAMILIES: Final[tuple[str, ...]] = (
    "atlas_capability",
    "grid_envelope",
    "turing_kernels",
    "placement_profile",
    "bench_plan",
)
FAMILY_PEERS: Final[dict[str, tuple[str, ...]]] = {
    "atlas_capability": ("boylenet-atlas",),
    "grid_envelope": ("boylenet-grid",),
    "turing_kernels": ("boylenet-turing",),
    "placement_profile": ("triad", "fabric", "boylenet-multipath"),
    "bench_plan": ("boylenet-bench",),
}

PRECISIONS: Final[frozenset[str]] = frozenset({"fp32", "fp16", "int8"})
DEVICE_KINDS: Final[frozenset[str]] = frozenset({"gpu_sm75", "cpu_hybrid", "npu"})
MULTIPATH_MODES: Final[frozenset[str]] = frozenset({"single_best", "weighted_split", "redundant"})
NEUTRAL_CONTINUOUS_LOAD_FACTOR: Final[float] = 0.80
MAX_SEED: Final[int] = 2**63 - 1

MAX_LIST_ITEMS: Final[int] = 1024
MAX_WORKLOADS: Final[int] = MAX_LIST_ITEMS
_MAX_NUMBER: Final[float] = 1e18
_MIN_POSITIVE: Final[float] = 1e-9
_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_SCHEMA_VERSION_RE: Final[re.Pattern[str]] = re.compile(
    r"^boylenet\.integration\.([a-z][a-z_]{0,40})\.v([1-9][0-9]{0,2})$"
)
_HEADER_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_version", "producer", "synthetic", "critical_extensions", "body"}
)


# Integration documents carry identifiers and numbers, never addresses or contact
# details, so this path also refuses what the package-wide scanner tolerates: any
# dotted-quad IPv4 address (public ones included), any email address, and chat tokens.
_STRICT_OPSEC_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "ipv4_address",
        re.compile(r"(?<![0-9])(?<![0-9]\.)(?:[0-9]{1,3}[.]){3}[0-9]{1,3}(?![0-9]|\.[0-9])"),
    ),
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:[.][A-Za-z0-9-]+)+")),
    ("token_prefix_chat", re.compile(r"(?<![A-Za-z0-9])xox[abeprs]-[A-Za-z0-9-]{10,}")),
)
_MAX_OPSEC_DEPTH: Final[int] = 64


class ForwardCompatibilityError(ContractValidationError):
    """A newer document requires an extension that this reader does not understand."""


def integration_opsec_findings(text: str) -> list[str]:
    """Finding codes for ``text``: the package scanner plus the integration-only patterns."""
    findings = scan_text_for_opsec(text, allow_non_finite_token=True)
    findings.extend(code for code, pattern in _STRICT_OPSEC_PATTERNS if pattern.search(text))
    return findings


def _strict_findings(value: Any, depth: int = 0) -> list[str]:
    if depth > _MAX_OPSEC_DEPTH:
        return ["max_depth_exceeded"]
    if isinstance(value, str):
        return [code for code, pattern in _STRICT_OPSEC_PATTERNS if pattern.search(value)]
    if isinstance(value, bytes):
        return _strict_findings(value.decode("utf-8", errors="replace"), depth)
    findings: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            findings.extend(_strict_findings(str(key), depth + 1))
            findings.extend(_strict_findings(item, depth + 1))
    elif isinstance(value, (list, tuple)):
        for item in value:
            findings.extend(_strict_findings(item, depth + 1))
    return findings


def assert_integration_opsec_clean(payload: Any, *, label: str) -> None:
    """Raise ``OpsecViolationError`` unless ``payload`` passes both OPSEC gates.

    Keys are scanned as well as values. The error names finding codes only, never
    the offending text.
    """
    assert_opsec_clean(payload, label=label)
    findings = sorted(set(_strict_findings(payload)))
    if findings:
        raise OpsecViolationError(f"{label}: integration OPSEC gate: {', '.join(findings)}")


def _show(name: Any) -> str:
    """Render a document-supplied name for an error message without echoing free text.

    Error messages end up in reports and manifests, so only schema-style
    identifiers are repeated verbatim.
    """
    if isinstance(name, str) and _NAME_RE.fullmatch(name) is not None:
        return name
    return "<non-identifier>"


@dataclass(slots=True)
class _ReadContext:
    family: str
    document_version: int
    reader_version: int
    defaulted: list[str]
    ignored: list[str]
    needs_critical: set[str]


_Check = Callable[[Any, _ReadContext, str], Any]


@dataclass(frozen=True, slots=True)
class _Field:
    """One contract field: validator, introducing version, and compatibility behaviour."""

    check: _Check
    since: int = 1
    default: Callable[[], Any] | None = None
    tightens: Callable[[Any], bool] | None = None
    safety: bool = False
    children: Mapping[str, _Field] | None = None
    many: bool = False


_Spec = Mapping[str, _Field]


def _read_object(spec: _Spec, raw: Any, ctx: _ReadContext, path: str) -> dict[str, Any]:
    """Validate one object against ``spec`` and return it in the latest normalized shape."""
    if not isinstance(raw, Mapping):
        raise ContractValidationError(f"{path} must be an object")
    shared_version = min(ctx.reader_version, ctx.document_version)
    for key in raw:
        if not isinstance(key, str):
            raise ContractValidationError(f"{path} keys must be strings")
        known = spec.get(key)
        if known is not None and known.since <= shared_version:
            continue
        if known is not None and known.since <= ctx.reader_version:
            raise ContractValidationError(
                f"{path}.{key} is not defined by v{ctx.document_version} of {ctx.family}"
            )
        if ctx.document_version > ctx.reader_version:
            ctx.ignored.append(f"{path}.{_show(key)}")
        else:
            raise ContractValidationError(
                f"{path}.{_show(key)} is not a v{ctx.document_version} {ctx.family} field"
            )

    out: dict[str, Any] = {}
    for name, spec_field in spec.items():
        if spec_field.since > ctx.reader_version:
            # An older reader cannot honour this field. It still refuses a newer
            # document that tightens a limit here without declaring it critical.
            if (
                name in raw
                and spec_field.tightens is not None
                and spec_field.since <= ctx.document_version
                and spec_field.tightens(spec_field.check(raw[name], ctx, f"{path}.{name}"))
            ):
                ctx.needs_critical.add(name)
            out[name] = _default_of(spec_field, name)
        elif name in raw:
            value = spec_field.check(raw[name], ctx, f"{path}.{name}")
            if spec_field.tightens is not None and spec_field.tightens(value):
                ctx.needs_critical.add(name)
            out[name] = value
        elif spec_field.since > ctx.document_version:
            out[name] = _default_of(spec_field, name)
            ctx.defaulted.append(f"{path}.{name}")
        elif spec_field.safety:
            raise SafetyViolationError(f"{path}.{name} is a mandatory safety field")
        else:
            raise ContractValidationError(f"{path}.{name} is required")
    return out


def _default_of(spec_field: _Field, name: str) -> Any:
    if spec_field.default is None:
        raise ContractValidationError(f"extension field {name!r} has no neutral default")
    return spec_field.default()


def _number(
    *,
    minimum: float = 0.0,
    maximum: float = _MAX_NUMBER,
) -> _Check:
    def check(value: Any, _ctx: _ReadContext, path: str) -> float:
        if not is_finite_number(value):
            raise ContractValidationError(f"{path} must be a finite number")
        number = float(value)
        if number < minimum or number > maximum:
            raise ContractValidationError(f"{path} must be within [{minimum:g}, {maximum:g}]")
        return number

    return check


_positive: Final[_Check] = _number(minimum=_MIN_POSITIVE)
_non_negative: Final[_Check] = _number(minimum=0.0)


def _integer(*, minimum: int, maximum: int) -> _Check:
    def check(value: Any, _ctx: _ReadContext, path: str) -> int:
        if not is_exact_int(value) or value < minimum or value > maximum:
            raise ContractValidationError(f"{path} must be an integer in [{minimum}, {maximum}]")
        return int(value)

    return check


def _ident(value: Any, _ctx: _ReadContext, path: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise ContractValidationError(f"{path} must be a lowercase identifier (a-z, 0-9, _, -)")
    return value


def _enum(allowed: frozenset[str]) -> _Check:
    def check(value: Any, _ctx: _ReadContext, path: str) -> str:
        if not isinstance(value, str) or value not in allowed:
            raise ContractValidationError(f"{path} must be one of {sorted(allowed)}")
        return value

    return check


def _ident_list(value: Any, ctx: _ReadContext, path: str) -> list[str]:
    if not isinstance(value, list) or not value or len(value) > MAX_LIST_ITEMS:
        raise ContractValidationError(f"{path} must be a non-empty array of identifiers")
    items = [_ident(item, ctx, f"{path}[{index}]") for index, item in enumerate(value)]
    if len(set(items)) != len(items):
        raise ContractValidationError(f"{path} contains a duplicate identifier")
    return items


def _number_map(
    value_check: _Check,
    *,
    keys: frozenset[str] | None = None,
    allow_empty: bool = False,
) -> _Check:
    """Object mapping identifiers (or a fixed key set) to numbers."""

    def check(value: Any, ctx: _ReadContext, path: str) -> dict[str, float]:
        if not isinstance(value, Mapping) or len(value) > MAX_LIST_ITEMS:
            raise ContractValidationError(f"{path} must be an object of numbers")
        if not value and not allow_empty:
            raise ContractValidationError(f"{path} must not be empty")
        out: dict[str, float] = {}
        for key in sorted(value, key=str):
            if keys is None:
                _ident(key, ctx, f"{path} key")
            elif key not in keys:
                raise ContractValidationError(f"{path} keys must be among {sorted(keys)}")
            out[key] = value_check(value[key], ctx, f"{path}.{key}")
        return out

    return check


def _nullable(inner: _Check) -> _Check:
    def check(value: Any, ctx: _ReadContext, path: str) -> Any:
        return None if value is None else inner(value, ctx, path)

    return check


def _sha256(value: Any, _ctx: _ReadContext, path: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ContractValidationError(f"{path} must be a lowercase 64-char SHA-256 hex digest")
    return value


def _simulation_only(value: Any, _ctx: _ReadContext, path: str) -> bool:
    if value is not True:
        raise SafetyViolationError(f"{path} must be exactly true: Grid is simulation-only")
    return True


def _zero_speculative_credit(value: Any, _ctx: _ReadContext, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != 0:
        raise SafetyViolationError(
            f"{path} must be exactly 0.0: unrealized headroom is never credited"
        )
    return 0.0


def _objects(spec: _Spec, *, key: str, since: int = 1, min_items: int = 1) -> _Field:
    """Field holding an array of objects that are unique by ``key``."""

    def check(value: Any, ctx: _ReadContext, path: str) -> list[dict[str, Any]]:
        if not isinstance(value, list) or not (min_items <= len(value) <= MAX_LIST_ITEMS):
            raise ContractValidationError(
                f"{path} must be an array of {min_items}..{MAX_LIST_ITEMS} objects"
            )
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, item in enumerate(value):
            obj = _read_object(spec, item, ctx, f"{path}[{index}]")
            if obj[key] in seen:
                raise ContractValidationError(f"{path} contains a duplicate {key}")
            seen.add(obj[key])
            out.append(obj)
        return out

    return _Field(
        check=check,
        since=since,
        default=list if since > 1 else None,
        children=spec,
        many=True,
    )


def _object(spec: _Spec) -> _Field:
    def check(value: Any, ctx: _ReadContext, path: str) -> dict[str, Any]:
        return _read_object(spec, value, ctx, path)

    return _Field(check=check, children=spec)


def _none() -> None:
    return None


_DEVICE_SPEC: Final[_Spec] = {
    "device_id": _Field(_ident),
    "kind": _Field(_enum(DEVICE_KINDS)),
    "peak_gflops": _Field(_number_map(_positive, keys=PRECISIONS)),
    "mem_bandwidth_gbs": _Field(_positive),
    "active_power_w": _Field(_positive),
    "idle_power_w": _Field(_non_negative),
    "tensor_core_gflops": _Field(
        _number_map(_positive, keys=PRECISIONS, allow_empty=True), since=2, default=dict
    ),
    "memory_gb": _Field(_nullable(_positive), since=2, default=_none),
}
_NODE_SPEC: Final[_Spec] = {
    "node_id": _Field(_ident),
    "circuit_id": _Field(_ident),
    "device_ids": _Field(_ident_list),
    "platform_idle_w": _Field(_non_negative),
}
_CIRCUIT_SPEC: Final[_Spec] = {
    "circuit_id": _Field(_ident),
    "rated_amps": _Field(_positive),
    "nominal_voltage_v": _Field(_positive),
    "continuous_load_factor": _Field(
        _number(minimum=_MIN_POSITIVE, maximum=NEUTRAL_CONTINUOUS_LOAD_FACTOR),
        since=2,
        default=lambda: NEUTRAL_CONTINUOUS_LOAD_FACTOR,
        tightens=lambda value: value < NEUTRAL_CONTINUOUS_LOAD_FACTOR,
    ),
}
_MODEL_SPEC: Final[_Spec] = {
    "model_id": _Field(_ident),
    "total_params_b": _Field(_positive),
    "active_params_b": _Field(_positive),
    "bits_per_weight": _Field(_number(minimum=1.0, maximum=64.0)),
}
_THERMAL_SPEC: Final[_Spec] = {
    "inlet_c": _Field(_number(minimum=-40.0, maximum=120.0)),
    "limit_c": _Field(_number(minimum=-40.0, maximum=150.0)),
    "guard_band_c": _Field(_number(minimum=0.0, maximum=100.0)),
    "theta_c_per_w": _Field(_number_map(_positive, keys=DEVICE_KINDS)),
}
_KERNEL_SPEC: Final[_Spec] = {
    "kernel_id": _Field(_ident),
    "flops": _Field(_positive),
    "bytes": _Field(_positive),
    "precision": _Field(_enum(PRECISIONS)),
    "tensor_core_fraction": _Field(_number(minimum=0.0, maximum=1.0), since=2, default=lambda: 0.0),
}
_PATH_SPEC: Final[_Spec] = {
    "path_id": _Field(_ident),
    "bandwidth_gbps": _Field(_positive),
    "latency_ms": _Field(_non_negative),
    "node_ids": _Field(_ident_list),
    "nj_per_bit": _Field(_non_negative, since=2, default=lambda: 0.0),
}
_WEIGHTS_SPEC: Final[_Spec] = {
    "latency": _Field(_number(minimum=0.0, maximum=1e6)),
    "joule": _Field(_number(minimum=0.0, maximum=1e6)),
}
_WORKLOAD_SPEC: Final[_Spec] = {
    "workload_id": _Field(_ident),
    "kernel_id": _Field(_ident),
    "calls": _Field(_integer(minimum=1, maximum=10**9)),
    "payload_mb": _Field(_non_negative),
}

FAMILY_SPECS: Final[dict[str, _Spec]] = {
    "atlas_capability": {
        "cluster_id": _Field(_ident),
        "devices": _objects(_DEVICE_SPEC, key="device_id"),
        "nodes": _objects(_NODE_SPEC, key="node_id"),
        "circuits": _objects(_CIRCUIT_SPEC, key="circuit_id"),
        "model_profiles": _objects(_MODEL_SPEC, key="model_id", since=2, min_items=0),
    },
    "grid_envelope": {
        "simulation_only": _Field(_simulation_only, safety=True),
        "speculative_credit_w": _Field(_zero_speculative_credit, safety=True),
        "circuit_baseline_w": _Field(_number_map(_non_negative)),
        "unmeasured_allowance_w": _Field(_non_negative),
        "thermal": _object(_THERMAL_SPEC),
        "transient_margin_w": _Field(
            _non_negative,
            since=2,
            default=lambda: 0.0,
            tightens=lambda value: value > 0.0,
        ),
        "ambient_derate_factor": _Field(
            _number(minimum=_MIN_POSITIVE, maximum=1.0),
            since=2,
            default=lambda: 1.0,
            tightens=lambda value: value < 1.0,
        ),
    },
    "turing_kernels": {
        "kernels": _objects(_KERNEL_SPEC, key="kernel_id"),
        "min_hybrid_speedup": _Field(
            _number(minimum=1.0, maximum=1e6), since=2, default=lambda: 1.05
        ),
    },
    "placement_profile": {
        "paths": _objects(_PATH_SPEC, key="path_id"),
        "weights": _object(_WEIGHTS_SPEC),
        "multipath_mode": _Field(_enum(MULTIPATH_MODES), since=2, default=lambda: "single_best"),
    },
    "bench_plan": {
        "seed": _Field(_integer(minimum=0, maximum=MAX_SEED)),
        "workloads": _objects(_WORKLOAD_SPEC, key="workload_id"),
        "pinned_result_sha256": _Field(
            _nullable(_sha256),
            since=2,
            default=_none,
            tightens=lambda value: value is not None,
        ),
    },
}


def _walk_fields(spec: _Spec) -> Iterator[tuple[str, _Field]]:
    for name, spec_field in spec.items():
        yield name, spec_field
        if spec_field.children is not None:
            yield from _walk_fields(spec_field.children)


def extension_fields(family: str) -> dict[str, int]:
    """Return ``{field name: introducing version}`` for every post-v1 field of ``family``."""
    spec = _family_spec(family)
    return {name: f.since for name, f in _walk_fields(spec) if f.since > 1}


def critical_capable_fields(family: str) -> frozenset[str]:
    """Return the names of the extension fields of ``family`` that can tighten a safety limit."""
    spec = _family_spec(family)
    return frozenset(name for name, f in _walk_fields(spec) if f.tightens is not None)


def _family_spec(family: str) -> _Spec:
    if not isinstance(family, str) or family not in FAMILY_SPECS:
        raise ContractValidationError(f"unknown integration contract family: {family!r}")
    return FAMILY_SPECS[family]


def _post_atlas(body: Mapping[str, Any]) -> None:
    device_ids = set()
    for device in body["devices"]:
        device_ids.add(device["device_id"])
        if device["active_power_w"] < device["idle_power_w"]:
            raise ContractValidationError("device active_power_w must be >= idle_power_w")
        if not set(device["tensor_core_gflops"]) <= set(device["peak_gflops"]):
            raise ContractValidationError(
                "tensor_core_gflops precisions must also appear in peak_gflops"
            )
        if device["tensor_core_gflops"] and device["kind"] != "gpu_sm75":
            raise ContractValidationError("tensor_core_gflops is only valid for kind gpu_sm75")
    circuit_ids = {circuit["circuit_id"] for circuit in body["circuits"]}
    for node in body["nodes"]:
        if node["circuit_id"] not in circuit_ids:
            raise ContractValidationError("node references an unknown circuit_id")
        if not set(node["device_ids"]) <= device_ids:
            raise ContractValidationError("node references an unknown device_id")
    for model in body["model_profiles"]:
        if model["active_params_b"] > model["total_params_b"]:
            raise ContractValidationError("model active_params_b must be <= total_params_b")


def _post_placement(body: Mapping[str, Any]) -> None:
    if body["weights"]["latency"] + body["weights"]["joule"] <= 0.0:
        raise ContractValidationError("placement weights must not both be zero")


_POST_VALIDATORS: Final[dict[str, Callable[[Mapping[str, Any]], None]]] = {
    "atlas_capability": _post_atlas,
    "placement_profile": _post_placement,
}


def _project(spec: _Spec, body: Mapping[str, Any], version: int) -> dict[str, Any]:
    """Drop every field introduced after ``version`` from a normalized body."""
    out: dict[str, Any] = {}
    for name, spec_field in spec.items():
        if spec_field.since > version:
            continue
        value = body[name]
        if spec_field.children is None:
            out[name] = (
                dict(value)
                if isinstance(value, Mapping)
                else list(value)
                if isinstance(value, list)
                else value
            )
        elif spec_field.many:
            out[name] = [_project(spec_field.children, item, version) for item in value]
        else:
            out[name] = _project(spec_field.children, value, version)
    return out


def schema_version_for(family: str, version: int) -> str:
    """Return the ``schema_version`` tag of ``family`` at ``version``."""
    _family_spec(family)
    if not is_exact_int(version) or not 1 <= version <= 999:
        raise ContractValidationError(f"unsupported contract version: {version!r}")
    return f"{INTEGRATION_SCHEMA_PREFIX}.{family}.v{version}"


@dataclass(frozen=True, slots=True)
class ContractRead:
    """A validated integration document, normalized to the latest body shape."""

    family: str
    schema_version: str
    document_version: int
    reader_version: int
    compat: str
    producer: str
    synthetic: bool
    body: dict[str, Any]
    critical_extensions: tuple[str, ...]
    defaulted_fields: tuple[str, ...]
    ignored_fields: tuple[str, ...]
    document_sha256: str

    def body_sha256(self) -> str:
        """SHA-256 of the normalized body: equal for documents that mean the same thing."""
        return canonical_sha256(self.body)

    def to_document(self) -> dict[str, Any]:
        """Re-emit the document as an exact ``reader_version`` document."""
        spec = FAMILY_SPECS[self.family]
        return {
            "schema_version": schema_version_for(self.family, self.reader_version),
            "producer": self.producer,
            "synthetic": self.synthetic,
            "critical_extensions": list(self.critical_extensions),
            "body": _project(spec, self.body, self.reader_version),
        }


def _decode(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, (str, bytes)):
        try:
            decoded = strict_loads(raw)
        except StrictJSONError as exc:
            raise ContractValidationError(str(exc)) from exc
        if not isinstance(decoded, Mapping):
            raise ContractValidationError("integration document root must be a JSON object")
        return decoded
    if isinstance(raw, Mapping):
        return raw
    raise ContractValidationError("integration document must be a mapping or strict JSON")


def read_contract(
    raw: Any,
    *,
    family: str,
    reader_version: int = LATEST_CONTRACT_VERSION,
) -> ContractRead:
    """Validate an integration document of ``family`` as a ``reader_version`` reader.

    Raises ``OpsecViolationError`` for payloads carrying private identifiers,
    ``SafetyViolationError`` when Grid's simulation-only invariants are violated,
    ``ForwardCompatibilityError`` when a newer document needs an extension this
    reader does not understand, and ``ContractValidationError`` otherwise.
    """
    spec = _family_spec(family)
    if not is_exact_int(reader_version) or reader_version not in SUPPORTED_READER_VERSIONS:
        raise ContractValidationError(f"unsupported reader_version: {reader_version!r}")

    doc = _decode(raw)
    assert_integration_opsec_clean(doc, label=f"integration.{family}")
    try:
        document_sha256 = canonical_sha256(doc)
    except StrictJSONError as exc:
        raise ContractValidationError(str(exc)) from exc

    schema_version = doc.get("schema_version")
    match = (
        _SCHEMA_VERSION_RE.fullmatch(schema_version) if isinstance(schema_version, str) else None
    )
    if match is None:
        raise ContractValidationError(
            "schema_version is not a boylenet.integration.<family>.vN tag"
        )
    if match.group(1) != family:
        raise ContractValidationError(
            f"schema_version family {_show(match.group(1))} does not match expected {family}"
        )
    document_version = int(match.group(2))

    missing = _HEADER_KEYS - set(doc)
    if missing:
        raise ContractValidationError(f"missing document header field(s): {sorted(missing)}")
    ctx = _ReadContext(
        family=family,
        document_version=document_version,
        reader_version=reader_version,
        defaulted=[],
        ignored=[],
        needs_critical=set(),
    )
    for key in doc:
        if key in _HEADER_KEYS:
            continue
        if document_version > reader_version:
            ctx.ignored.append(f"$.{_show(key)}")
        else:
            raise ContractValidationError(f"unexpected document header field: {_show(key)}")

    producer = doc["producer"]
    allowed_producers = (*FAMILY_PEERS[family], REFERENCE_PRODUCER)
    if not isinstance(producer, str) or producer not in allowed_producers:
        raise ContractValidationError(
            f"producer must be one of {list(allowed_producers)} for {family}"
        )
    synthetic = doc["synthetic"]
    if not isinstance(synthetic, bool):
        raise ContractValidationError("synthetic must be a boolean")

    raw_critical = doc["critical_extensions"]
    if not isinstance(raw_critical, list) or len(raw_critical) > MAX_LIST_ITEMS:
        raise ContractValidationError("critical_extensions must be an array of field names")
    if not all(isinstance(item, str) and item for item in raw_critical):
        raise ContractValidationError("critical_extensions entries must be non-empty strings")
    if len(set(raw_critical)) != len(raw_critical):
        raise ContractValidationError("critical_extensions contains a duplicate entry")

    extensions = extension_fields(family)
    for name in raw_critical:
        if extensions.get(name, reader_version + 1) > reader_version:
            raise ForwardCompatibilityError(
                f"critical extension {_show(name)} is not understood by a v{reader_version} reader"
            )
        if extensions[name] > document_version:
            raise ContractValidationError(
                f"critical extension {_show(name)} is not defined by v{document_version}"
            )

    body = _read_object(spec, doc["body"], ctx, "body")

    undeclared = ctx.needs_critical - set(raw_critical)
    if undeclared:
        raise ContractValidationError(
            f"tightening field(s) {sorted(undeclared)} must be listed in critical_extensions"
        )
    post = _POST_VALIDATORS.get(family)
    if post is not None:
        post(body)

    if document_version == reader_version:
        compat = "exact"
    elif document_version < reader_version:
        compat = "upgraded"
    else:
        compat = "downgraded"
    return ContractRead(
        family=family,
        schema_version=schema_version_for(family, document_version),
        document_version=document_version,
        reader_version=reader_version,
        compat=compat,
        producer=producer,
        synthetic=synthetic,
        body=body,
        critical_extensions=tuple(sorted(ctx.needs_critical | set(raw_critical))),
        defaulted_fields=tuple(ctx.defaulted),
        ignored_fields=tuple(ctx.ignored),
        document_sha256=document_sha256,
    )


def upgrade_document(raw: Any, *, family: str) -> dict[str, Any]:
    """Rewrite a document as an explicit latest-version document with defaults written out."""
    return read_contract(raw, family=family, reader_version=LATEST_CONTRACT_VERSION).to_document()


def downgrade_document(raw: Any, *, family: str) -> dict[str, Any]:
    """Project a document onto v1, failing closed if it carries a critical extension."""
    return read_contract(raw, family=family, reader_version=1).to_document()


__all__ = [
    "DEVICE_KINDS",
    "FAMILY_PEERS",
    "FAMILY_SPECS",
    "INTEGRATION_FAMILIES",
    "INTEGRATION_SCHEMA_PREFIX",
    "LATEST_CONTRACT_VERSION",
    "MAX_LIST_ITEMS",
    "MAX_SEED",
    "MAX_WORKLOADS",
    "MULTIPATH_MODES",
    "NEUTRAL_CONTINUOUS_LOAD_FACTOR",
    "PRECISIONS",
    "REFERENCE_PRODUCER",
    "SUPPORTED_READER_VERSIONS",
    "ContractRead",
    "ForwardCompatibilityError",
    "assert_integration_opsec_clean",
    "critical_capable_fields",
    "downgrade_document",
    "extension_fields",
    "integration_opsec_findings",
    "read_contract",
    "schema_version_for",
    "upgrade_document",
]
