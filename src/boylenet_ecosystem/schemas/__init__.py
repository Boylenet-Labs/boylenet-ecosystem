"""Wheel-safe loaders for bundled Draft 2020-12 JSON Schemas."""

from __future__ import annotations

from importlib import resources
from typing import Any

from boylenet_ecosystem.strict_json import strict_loads

CAPABILITY_SCHEMA_FILENAME = "capability.v1.schema.json"
RECEIPT_SCHEMA_FILENAME = "receipt.v1.schema.json"
BENCH_MANIFEST_SCHEMA_FILENAME = "bench_manifest.v1.schema.json"
BUNDLED_SCHEMA_FILENAMES = (
    BENCH_MANIFEST_SCHEMA_FILENAME,
    CAPABILITY_SCHEMA_FILENAME,
    RECEIPT_SCHEMA_FILENAME,
)


def load_schema_text(filename: str) -> str:
    """Read a bundled schema file safely from inside source trees or wheels."""
    return resources.files(__package__).joinpath(filename).read_text(encoding="utf-8")


def load_capability_schema() -> dict[str, Any]:
    """Load and strictly parse ``capability.v1.schema.json``."""
    data = strict_loads(load_schema_text(CAPABILITY_SCHEMA_FILENAME))
    if not isinstance(data, dict):
        raise ValueError("capability schema root must be an object")
    return data


def load_receipt_schema() -> dict[str, Any]:
    """Load and strictly parse ``receipt.v1.schema.json``."""
    data = strict_loads(load_schema_text(RECEIPT_SCHEMA_FILENAME))
    if not isinstance(data, dict):
        raise ValueError("receipt schema root must be an object")
    return data


def load_bench_manifest_schema() -> dict[str, Any]:
    """Load and strictly parse ``bench_manifest.v1.schema.json``."""
    data = strict_loads(load_schema_text(BENCH_MANIFEST_SCHEMA_FILENAME))
    if not isinstance(data, dict):
        raise ValueError("bench manifest schema root must be an object")
    return data


__all__ = [
    "BENCH_MANIFEST_SCHEMA_FILENAME",
    "BUNDLED_SCHEMA_FILENAMES",
    "CAPABILITY_SCHEMA_FILENAME",
    "RECEIPT_SCHEMA_FILENAME",
    "load_bench_manifest_schema",
    "load_capability_schema",
    "load_receipt_schema",
    "load_schema_text",
]
