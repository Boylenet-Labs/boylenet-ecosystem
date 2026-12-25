"""Canonical strict RFC 8259 JSON parser, serializer, and SHA-256 digester.

Pure standard library with zero sibling imports. Rejects duplicate object keys,
non-finite floats (NaN, Infinity, -Infinity), invalid UTF-8, excessive nesting,
and oversized payloads. Includes RFC 8785-compatible float normalization so
digests interoperate with strict public snapshot verifiers.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any, Final, TypeGuard

MAX_JSON_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB safety ceiling
MAX_JSON_DEPTH: Final[int] = 64
_JCS_INT_FLOAT_LIMIT: Final[float] = 1e21


class StrictJSONError(ValueError):
    """Raised when JSON parsing or canonical serialization fails strict RFC 8259 rules."""


def is_exact_int(value: Any) -> TypeGuard[int]:
    """Return True if value is an exact ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> TypeGuard[int | float]:
    """Return True if value is a finite ``int`` or ``float`` (excluding ``bool``)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _reject_constant(token: str) -> Any:
    raise StrictJSONError(f"non-standard JSON numeric constant rejected: {token}")


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise StrictJSONError(f"duplicate JSON object key rejected: {key!r}")
        obj[key] = value
    return obj


def _assert_valid_utf8_str(value: str, label: str = "JSON string") -> None:
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise StrictJSONError(f"{label} contains invalid Unicode surrogate") from exc


def _check_depth_and_finiteness(value: Any, *, max_depth: int, _depth: int = 0) -> None:
    if _depth > max_depth:
        raise StrictJSONError(f"JSON nesting depth exceeds maximum ({max_depth})")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        _assert_valid_utf8_str(value)
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise StrictJSONError("non-finite float rejected")
        return
    if isinstance(value, list):
        for item in value:
            _check_depth_and_finiteness(item, max_depth=max_depth, _depth=_depth + 1)
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise StrictJSONError("JSON object keys must be strings")
            _assert_valid_utf8_str(k, "JSON object key")
            _check_depth_and_finiteness(v, max_depth=max_depth, _depth=_depth + 1)
        return
    raise StrictJSONError(f"unsupported JSON value type: {type(value).__name__}")


def strict_loads(
    raw: str | bytes,
    *,
    max_bytes: int = MAX_JSON_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
) -> Any:
    """Parse strict RFC 8259 JSON rejecting duplicate keys and NaN/Infinity constants."""
    if isinstance(raw, bytes):
        if len(raw) > max_bytes:
            raise StrictJSONError(f"JSON payload exceeds max_bytes ({max_bytes})")
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise StrictJSONError("JSON payload is not valid strict UTF-8") from exc
    elif isinstance(raw, str):
        if len(raw) > max_bytes:
            raise StrictJSONError(f"JSON payload exceeds max_bytes ({max_bytes})")
        try:
            encoded = raw.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise StrictJSONError("JSON payload contains invalid Unicode surrogate") from exc
        if len(encoded) > max_bytes:
            raise StrictJSONError(f"JSON payload exceeds max_bytes ({max_bytes})")
        text = raw
    else:
        raise StrictJSONError("strict_loads requires str or bytes")

    if not text.strip():
        raise StrictJSONError("empty JSON payload")

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=_reject_constant,
        )
    except StrictJSONError:
        raise
    except RecursionError as exc:
        raise StrictJSONError(f"JSON nesting depth exceeds maximum ({max_depth})") from exc
    except json.JSONDecodeError as exc:
        raise StrictJSONError(f"invalid RFC 8259 JSON: {exc.msg}") from exc
    except (ValueError, OverflowError) as exc:
        raise StrictJSONError(f"invalid RFC 8259 JSON numeric value: {exc}") from exc

    _check_depth_and_finiteness(parsed, max_depth=max_depth)
    return parsed


def jcs_normalize(value: Any, *, max_depth: int = MAX_JSON_DEPTH, _depth: int = 0) -> Any:
    """Normalize JSON-compatible data for deterministic RFC 8785-style canonicalization.

    Whole-valued floats strictly inside (-1e21, 1e21) serialize as integers
    (matching ECMAScript / RFC 8785 number serialization); ``-0.0`` becomes ``0``.
    """
    if _depth > max_depth:
        raise StrictJSONError(f"JSON nesting depth exceeds maximum ({max_depth})")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        _assert_valid_utf8_str(value)
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise StrictJSONError("non-finite float cannot be canonically serialized")
        if value == 0.0:
            return 0
        if value.is_integer() and abs(value) < _JCS_INT_FLOAT_LIMIT:
            return int(value)
        return value
    if isinstance(value, (list, tuple)):
        return [jcs_normalize(item, max_depth=max_depth, _depth=_depth + 1) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise StrictJSONError("canonical JSON object keys must be strings")
            _assert_valid_utf8_str(k, "JSON object key")
            out[k] = jcs_normalize(v, max_depth=max_depth, _depth=_depth + 1)
        return out
    raise StrictJSONError(f"unsupported value for canonical JSON: {type(value).__name__}")


def strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize a JSON-compatible object strictly with ``allow_nan=False``."""
    _check_depth_and_finiteness(_to_plain_json_check(obj), max_depth=MAX_JSON_DEPTH)
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            indent=indent,
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise StrictJSONError(f"failed to serialize strict JSON: {exc}") from exc


def _to_plain_json_check(value: Any, _depth: int = 0) -> Any:
    if _depth > MAX_JSON_DEPTH:
        raise StrictJSONError(f"JSON nesting depth exceeds maximum ({MAX_JSON_DEPTH})")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_plain_json_check(item, _depth + 1) for item in value]
    if isinstance(value, Mapping):
        return {k: _to_plain_json_check(v, _depth + 1) for k, v in value.items()}
    raise StrictJSONError(f"unsupported JSON value type: {type(value).__name__}")


def canonical_dumps(obj: Any) -> str:
    """Serialize to compact sorted-key ASCII canonical JSON with RFC 8785 float normalization."""
    normalized = jcs_normalize(obj)
    try:
        return json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise StrictJSONError(f"failed to serialize canonical JSON: {exc}") from exc


def canonical_sha256(obj: Any) -> str:
    """Return lowercase 64-char SHA-256 hex digest of ``canonical_dumps(obj)`` UTF-8 bytes."""
    return hashlib.sha256(canonical_dumps(obj).encode("utf-8")).hexdigest()
