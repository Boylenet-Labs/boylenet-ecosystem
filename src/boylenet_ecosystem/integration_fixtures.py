"""Seeded, synthetic reference documents for the integration pipeline.

Everything here is illustrative. Device figures are round reference-class numbers
in the range of publicly documented hardware of that class; they are not vendor
attestations and not measurements of any real machine. Node and hypervisor names
are generic (``node-01``..``node-08``, ``hv-01``..``hv-04``).

The only source of variation is ``DeterministicStream``, a SHA-256 counter-mode
generator. It never touches the ``random`` module, the clock, or the host, so a
seed maps to the same documents on every platform and Python version.
"""

from __future__ import annotations

import hashlib
from typing import Any, Final

from boylenet_ecosystem.contracts import ContractValidationError
from boylenet_ecosystem.integration_contracts import (
    FAMILY_PEERS,
    INTEGRATION_FAMILIES,
    LATEST_CONTRACT_VERSION,
    MAX_SEED,
    REFERENCE_PRODUCER,
    SUPPORTED_READER_VERSIONS,
    read_contract,
    schema_version_for,
)
from boylenet_ecosystem.strict_json import is_exact_int

DEFAULT_SEED: Final[int] = 20261225
_STREAM_DOMAIN: Final[str] = "boylenet.integration.reference"
_UINT64_SPAN: Final[int] = 2**64

_HYPERVISORS: Final[tuple[str, ...]] = ("hv-01", "hv-02", "hv-03", "hv-04")
_NODES: Final[tuple[str, ...]] = (
    "node-01",
    "node-02",
    "node-03",
    "node-04",
    "node-05",
    "node-06",
    "node-07",
    "node-08",
)
_NODES_ON_15A: Final[int] = 6


def require_seed(seed: Any) -> int:
    """Return ``seed`` if it is an exact integer in ``[0, 2**63)``; raise otherwise."""
    if not is_exact_int(seed) or seed < 0 or seed > MAX_SEED:
        raise ContractValidationError(f"seed must be an integer in [0, {MAX_SEED}]")
    return int(seed)


class DeterministicStream:
    """Platform-independent pseudo-random stream keyed by ``(seed, label)``."""

    __slots__ = ("_counter", "_prefix")

    def __init__(self, seed: int, label: str) -> None:
        self._prefix = f"{_STREAM_DOMAIN}:{require_seed(seed)}:{label}:"
        self._counter = 0

    def _next_uint64(self) -> int:
        digest = hashlib.sha256(f"{self._prefix}{self._counter}".encode("ascii")).digest()
        self._counter += 1
        return int.from_bytes(digest[:8], "big")

    def below(self, bound: int) -> int:
        """Return a uniform integer in ``[0, bound)`` using rejection sampling (no modulo bias)."""
        if not is_exact_int(bound) or bound <= 0 or bound > _UINT64_SPAN:
            raise ContractValidationError("stream bound must be an integer in [1, 2**64]")
        limit = (_UINT64_SPAN // bound) * bound
        while True:
            value = self._next_uint64()
            if value < limit:
                return value % bound

    def between(self, low: int, high: int) -> int:
        """Return a uniform integer in the closed range ``[low, high]``."""
        if high < low:
            raise ContractValidationError("stream range must satisfy low <= high")
        return low + self.below(high - low + 1)

    def milli(self, low_milli: int, high_milli: int) -> float:
        """Return a uniform value on the 0.001 grid in ``[low_milli, high_milli] / 1000``."""
        return self.between(low_milli, high_milli) / 1000.0


def _atlas_body() -> dict[str, Any]:
    devices = [
        {
            "device_id": "sm75-turing-16g",
            "kind": "gpu_sm75",
            "peak_gflops": {"fp32": 8100.0, "fp16": 8100.0, "int8": 8100.0},
            "mem_bandwidth_gbs": 320.0,
            "active_power_w": 70.0,
            "idle_power_w": 12.0,
            "tensor_core_gflops": {"fp16": 65000.0, "int8": 130000.0},
            "memory_gb": 16.0,
        },
        {
            "device_id": "arrow-lake-hybrid-cpu",
            "kind": "cpu_hybrid",
            "peak_gflops": {"fp32": 900.0, "int8": 1800.0},
            "mem_bandwidth_gbs": 89.6,
            "active_power_w": 45.0,
            "idle_power_w": 6.0,
            "tensor_core_gflops": {},
            "memory_gb": 32.0,
        },
        {
            "device_id": "arrow-lake-npu",
            "kind": "npu",
            "peak_gflops": {"fp16": 6500.0, "int8": 13000.0},
            "mem_bandwidth_gbs": 89.6,
            "active_power_w": 8.0,
            "idle_power_w": 0.5,
            "tensor_core_gflops": {},
            "memory_gb": 32.0,
        },
    ]
    nodes = [
        {
            "node_id": name,
            "circuit_id": "circuit-20a",
            "device_ids": ["sm75-turing-16g"],
            "platform_idle_w": 110.0,
        }
        for name in _HYPERVISORS
    ]
    nodes.extend(
        {
            "node_id": name,
            "circuit_id": "circuit-15a" if index < _NODES_ON_15A else "circuit-20a",
            "device_ids": ["arrow-lake-hybrid-cpu", "arrow-lake-npu"],
            "platform_idle_w": 14.0,
        }
        for index, name in enumerate(_NODES)
    )
    return {
        "cluster_id": "synthetic-reference-cluster",
        "devices": devices,
        "nodes": nodes,
        "circuits": [
            {
                "circuit_id": "circuit-15a",
                "rated_amps": 15.0,
                "nominal_voltage_v": 120.0,
                "continuous_load_factor": 0.80,
            },
            {
                "circuit_id": "circuit-20a",
                "rated_amps": 20.0,
                "nominal_voltage_v": 120.0,
                "continuous_load_factor": 0.80,
            },
        ],
        "model_profiles": [
            {
                "model_id": "moe-30b-a3b-q4",
                "total_params_b": 30.0,
                "active_params_b": 3.0,
                "bits_per_weight": 4.5,
            }
        ],
    }


def _idle_w_by_circuit(atlas: dict[str, Any]) -> dict[str, float]:
    idle_by_device = {d["device_id"]: d["idle_power_w"] for d in atlas["devices"]}
    totals = {circuit["circuit_id"]: 0.0 for circuit in atlas["circuits"]}
    for node in atlas["nodes"]:
        totals[node["circuit_id"]] += node["platform_idle_w"] + sum(
            idle_by_device[device_id] for device_id in node["device_ids"]
        )
    return totals


def _grid_body(seed: int, atlas: dict[str, Any]) -> dict[str, Any]:
    stream = DeterministicStream(seed, "grid_envelope")
    idle = _idle_w_by_circuit(atlas)
    # The 15 A branch carries a heavy synthetic background load, so only its
    # low-power devices still fit under the 80 % continuous limit.
    background = {
        "circuit-15a": float(stream.between(1255, 1284)),
        "circuit-20a": float(stream.between(150, 450)),
    }
    return {
        "simulation_only": True,
        "speculative_credit_w": 0.0,
        "circuit_baseline_w": {cid: idle[cid] + background[cid] for cid in sorted(idle)},
        "unmeasured_allowance_w": 25.0,
        "thermal": {
            "inlet_c": 27.0,
            "limit_c": 85.0,
            "guard_band_c": 10.0,
            "theta_c_per_w": {"gpu_sm75": 0.6, "cpu_hybrid": 0.9, "npu": 2.0},
        },
        "transient_margin_w": 0.0,
        "ambient_derate_factor": 1.0,
    }


_KERNEL_ARCHETYPES: Final[tuple[tuple[str, str, float, float, float | None], ...]] = (
    # kernel_id, precision, base flops, base bytes, tensor-core fraction (None = seeded)
    ("gemm-fp16-dense", "fp16", 1.374e11, 1.0e8, 1.0),
    ("attn-fp16-mixed", "fp16", 6.0e10, 4.0e8, None),
    ("spmv-fp32-sparse", "fp32", 2.0e9, 1.2e10, 0.0),
    ("embed-int8-quant", "int8", 3.0e10, 2.0e8, 1.0),
    ("stream-fp16-membound", "fp16", 1.0e9, 8.0e9, 0.9),
)


def _turing_body(seed: int) -> dict[str, Any]:
    stream = DeterministicStream(seed, "turing_kernels")
    kernels = []
    for kernel_id, precision, flops, nbytes, fraction in _KERNEL_ARCHETYPES:
        scale = stream.milli(800, 1200)
        kernels.append(
            {
                "kernel_id": kernel_id,
                "flops": float(round(flops * scale)),
                "bytes": float(round(nbytes * scale)),
                "precision": precision,
                "tensor_core_fraction": stream.milli(550, 850) if fraction is None else fraction,
            }
        )
    return {"kernels": kernels, "min_hybrid_speedup": 1.05}


def _placement_body() -> dict[str, Any]:
    return {
        "paths": [
            {
                "path_id": "path-a",
                "bandwidth_gbps": 25.0,
                "latency_ms": 0.2,
                "node_ids": list(_HYPERVISORS),
                "nj_per_bit": 0.4,
            },
            {
                "path_id": "path-b",
                "bandwidth_gbps": 25.0,
                "latency_ms": 0.25,
                "node_ids": list(_HYPERVISORS),
                "nj_per_bit": 0.4,
            },
            {
                "path_id": "path-c",
                "bandwidth_gbps": 10.0,
                "latency_ms": 0.4,
                "node_ids": list(_NODES),
                "nj_per_bit": 0.6,
            },
            {
                "path_id": "path-d",
                "bandwidth_gbps": 1.0,
                "latency_ms": 0.8,
                "node_ids": list(_NODES),
                "nj_per_bit": 2.0,
            },
        ],
        "weights": {"latency": 0.3, "joule": 0.7},
        "multipath_mode": "weighted_split",
    }


def _bench_body(seed: int) -> dict[str, Any]:
    stream = DeterministicStream(seed, "bench_plan")
    kernel_ids = [archetype[0] for archetype in _KERNEL_ARCHETYPES]
    workloads = []
    for index in range(len(kernel_ids) + 1):
        kernel_id = (
            kernel_ids[index]
            if index < len(kernel_ids)
            else kernel_ids[stream.below(len(kernel_ids))]
        )
        workloads.append(
            {
                "workload_id": f"wl-{index + 1:02d}",
                "kernel_id": kernel_id,
                "calls": stream.between(50, 500),
                "payload_mb": float(stream.between(16, 2048)),
            }
        )
    return {"seed": seed, "workloads": workloads, "pinned_result_sha256": None}


def build_reference_documents(
    seed: int = DEFAULT_SEED,
    *,
    version: int = LATEST_CONTRACT_VERSION,
    as_peers: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return the five synthetic reference documents for ``seed``, keyed by family.

    ``version`` selects the emitted contract version. ``as_peers`` stamps each
    document with its owning project instead of the built-in reference producer,
    which is how the example peer payloads are generated.
    """
    seed = require_seed(seed)
    if not is_exact_int(version) or version not in SUPPORTED_READER_VERSIONS:
        raise ContractValidationError(f"unsupported contract version: {version!r}")
    atlas = _atlas_body()
    bodies = {
        "atlas_capability": atlas,
        "grid_envelope": _grid_body(seed, atlas),
        "turing_kernels": _turing_body(seed),
        "placement_profile": _placement_body(),
        "bench_plan": _bench_body(seed),
    }
    documents: dict[str, dict[str, Any]] = {}
    for family in INTEGRATION_FAMILIES:
        latest = {
            "schema_version": schema_version_for(family, LATEST_CONTRACT_VERSION),
            "producer": FAMILY_PEERS[family][0] if as_peers else REFERENCE_PRODUCER,
            "synthetic": True,
            "critical_extensions": [],
            "body": bodies[family],
        }
        documents[family] = read_contract(
            latest, family=family, reader_version=version
        ).to_document()
    return documents


__all__ = [
    "DEFAULT_SEED",
    "DeterministicStream",
    "build_reference_documents",
    "require_seed",
]
