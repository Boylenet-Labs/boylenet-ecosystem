"""Fail-closed validator for the JSON Schema subset used by the bundled schemas.

Pure standard library. The bundled Draft 2020-12 schemas only use a small set of
keywords, so runtime validation does not need a third-party validator. Any
keyword outside that set raises ``SchemaSubsetError`` instead of being skipped,
so an instance can never appear valid because a constraint was not evaluated.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

MAX_SCHEMA_DEPTH: Final[int] = 64

_ANNOTATION_KEYWORDS: Final[frozenset[str]] = frozenset(
    {"$schema", "$id", "$comment", "$defs", "title", "description"}
)
_ASSERTION_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "$ref",
        "type",
        "const",
        "enum",
        "allOf",
        "if",
        "then",
        "else",
        "required",
        "properties",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
    }
)
SUPPORTED_KEYWORDS: Final[frozenset[str]] = _ANNOTATION_KEYWORDS | _ASSERTION_KEYWORDS
_TYPE_NAMES: Final[frozenset[str]] = frozenset(
    {"null", "boolean", "string", "array", "object", "number", "integer"}
)
_REF_PREFIX: Final[str] = "#/$defs/"
_NAME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


class SchemaSubsetError(ValueError):
    """Raised when a schema is malformed or uses a keyword outside the supported subset."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _matches_type(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, Mapping)
    if name == "number":
        return _is_number(value)
    # "integer": JSON Schema treats a float with a zero fractional part as an integer.
    return _is_number(value) and (isinstance(value, int) or value.is_integer())


def json_equal(left: Any, right: Any) -> bool:
    """JSON data-model equality: ``1 == 1.0`` but ``True != 1`` and ``False != 0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if _is_number(left) or _is_number(right):
        return _is_number(left) and _is_number(right) and left == right
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
            and all(json_equal(a, b) for a, b in zip(left, right, strict=True))
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    return False


def _require_non_negative_int(value: Any, keyword: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SchemaSubsetError(f"{keyword} must be a non-negative integer")
    return value


def _require_number(value: Any, keyword: str) -> int | float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SchemaSubsetError(f"{keyword} must be a number")
    return value


def _require_schema(value: Any, keyword: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaSubsetError(f"{keyword} must be a schema object")
    return value


def _show(name: Any) -> str:
    """Render an instance-supplied property name without repeating free text.

    Violations are reported onward (a manifest verifier quotes them), so only
    plain identifiers from the instance are echoed.
    """
    if isinstance(name, str) and _NAME_RE.fullmatch(name) is not None:
        return name
    return "<non-identifier>"


def _resolve_ref(ref: Any, root: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(ref, str) or not ref.startswith(_REF_PREFIX):
        raise SchemaSubsetError(f"only local {_REF_PREFIX}<name> references are supported")
    defs = root.get("$defs")
    name = ref[len(_REF_PREFIX) :]
    if not isinstance(defs, Mapping) or name not in defs:
        raise SchemaSubsetError(f"unresolvable $ref: {ref!r}")
    return _require_schema(defs[name], "$defs entry")


def _validate(
    instance: Any,
    schema: Mapping[str, Any],
    root: Mapping[str, Any],
    path: str,
    errors: list[str],
    depth: int,
) -> None:
    if depth > MAX_SCHEMA_DEPTH:
        raise SchemaSubsetError(f"schema evaluation depth exceeds maximum ({MAX_SCHEMA_DEPTH})")
    for keyword in schema:
        if keyword not in SUPPORTED_KEYWORDS:
            raise SchemaSubsetError(f"unsupported schema keyword: {keyword!r}")
    if ("then" in schema or "else" in schema) and "if" not in schema:
        raise SchemaSubsetError("then/else require a sibling if")

    if "$ref" in schema:
        _validate(instance, _resolve_ref(schema["$ref"], root), root, path, errors, depth + 1)

    if "type" in schema:
        declared = schema["type"]
        names = [declared] if isinstance(declared, str) else declared
        if not isinstance(names, list) or not names:
            raise SchemaSubsetError("type must be a string or a non-empty array of strings")
        for name in names:
            if not isinstance(name, str) or name not in _TYPE_NAMES:
                raise SchemaSubsetError(f"unsupported type name: {name!r}")
        if not any(_matches_type(instance, name) for name in names):
            errors.append(f"{path}: expected type {'|'.join(names)}")

    if "const" in schema and not json_equal(instance, schema["const"]):
        errors.append(f"{path}: value does not equal const")

    if "enum" in schema:
        options = schema["enum"]
        if not isinstance(options, list) or not options:
            raise SchemaSubsetError("enum must be a non-empty array")
        if not any(json_equal(instance, option) for option in options):
            errors.append(f"{path}: value is not one of the enum options")

    if "allOf" in schema:
        branches = schema["allOf"]
        if not isinstance(branches, list) or not branches:
            raise SchemaSubsetError("allOf must be a non-empty array of schemas")
        for branch in branches:
            _validate(instance, _require_schema(branch, "allOf"), root, path, errors, depth + 1)

    if "if" in schema:
        probe: list[str] = []
        _validate(instance, _require_schema(schema["if"], "if"), root, path, probe, depth + 1)
        branch_key = "else" if probe else "then"
        if branch_key in schema:
            branch = _require_schema(schema[branch_key], branch_key)
            _validate(instance, branch, root, path, errors, depth + 1)

    if isinstance(instance, str):
        _validate_string(instance, schema, path, errors)
    elif _is_number(instance):
        _validate_number(instance, schema, path, errors)
    elif isinstance(instance, list):
        _validate_array(instance, schema, root, path, errors, depth)
    elif isinstance(instance, Mapping):
        _validate_object(instance, schema, root, path, errors, depth)

    # Keywords that do not apply to this instance type still have to be well-formed.
    for keyword in ("minLength", "maxLength", "minItems", "maxItems"):
        if keyword in schema:
            _require_non_negative_int(schema[keyword], keyword)
    for keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if keyword in schema:
            _require_number(schema[keyword], keyword)


def _validate_string(
    instance: str, schema: Mapping[str, Any], path: str, errors: list[str]
) -> None:
    if "minLength" in schema and len(instance) < _require_non_negative_int(
        schema["minLength"], "minLength"
    ):
        errors.append(f"{path}: string is shorter than minLength")
    if "maxLength" in schema and len(instance) > _require_non_negative_int(
        schema["maxLength"], "maxLength"
    ):
        errors.append(f"{path}: string is longer than maxLength")
    if "pattern" in schema:
        pattern = schema["pattern"]
        if not isinstance(pattern, str):
            raise SchemaSubsetError("pattern must be a string")
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise SchemaSubsetError(f"invalid pattern: {pattern!r}") from exc
        if compiled.search(instance) is None:
            errors.append(f"{path}: string does not match pattern")


def _validate_number(
    instance: int | float, schema: Mapping[str, Any], path: str, errors: list[str]
) -> None:
    if "minimum" in schema and instance < _require_number(schema["minimum"], "minimum"):
        errors.append(f"{path}: number is below minimum")
    if "maximum" in schema and instance > _require_number(schema["maximum"], "maximum"):
        errors.append(f"{path}: number is above maximum")
    if "exclusiveMinimum" in schema and instance <= _require_number(
        schema["exclusiveMinimum"], "exclusiveMinimum"
    ):
        errors.append(f"{path}: number is not above exclusiveMinimum")
    if "exclusiveMaximum" in schema and instance >= _require_number(
        schema["exclusiveMaximum"], "exclusiveMaximum"
    ):
        errors.append(f"{path}: number is not below exclusiveMaximum")


def _validate_array(
    instance: list[Any],
    schema: Mapping[str, Any],
    root: Mapping[str, Any],
    path: str,
    errors: list[str],
    depth: int,
) -> None:
    if "minItems" in schema and len(instance) < _require_non_negative_int(
        schema["minItems"], "minItems"
    ):
        errors.append(f"{path}: array has fewer than minItems entries")
    if "maxItems" in schema and len(instance) > _require_non_negative_int(
        schema["maxItems"], "maxItems"
    ):
        errors.append(f"{path}: array has more than maxItems entries")
    if "uniqueItems" in schema:
        unique = schema["uniqueItems"]
        if not isinstance(unique, bool):
            raise SchemaSubsetError("uniqueItems must be a boolean")
        if unique and any(
            json_equal(instance[i], instance[j])
            for i in range(len(instance))
            for j in range(i + 1, len(instance))
        ):
            errors.append(f"{path}: array entries are not unique")
    if "items" in schema:
        item_schema = _require_schema(schema["items"], "items")
        for index, item in enumerate(instance):
            _validate(item, item_schema, root, f"{path}[{index}]", errors, depth + 1)


def _validate_object(
    instance: Mapping[str, Any],
    schema: Mapping[str, Any],
    root: Mapping[str, Any],
    path: str,
    errors: list[str],
    depth: int,
) -> None:
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            raise SchemaSubsetError("required must be an array of strings")
        for name in required:
            if name not in instance:
                errors.append(f"{path}: missing required property {name!r}")

    properties: Mapping[str, Any] = {}
    if "properties" in schema:
        properties = _require_schema(schema["properties"], "properties")
        for name in properties:
            if name in instance:
                sub_schema = _require_schema(properties[name], "properties entry")
                _validate(instance[name], sub_schema, root, f"{path}.{name}", errors, depth + 1)

    if "additionalProperties" in schema:
        additional = schema["additionalProperties"]
        if not isinstance(additional, (bool, Mapping)):
            raise SchemaSubsetError("additionalProperties must be a boolean or a schema object")
        for name in instance:
            if name in properties:
                continue
            if additional is False:
                errors.append(f"{path}: unexpected property {_show(name)}")
            elif isinstance(additional, Mapping):
                shown = f"{path}.{_show(name)}"
                _validate(instance[name], additional, root, shown, errors, depth + 1)


def _check_keyword_value(keyword: str, value: Any, root: Mapping[str, Any]) -> None:
    """Reject a malformed keyword value whatever instance is later validated against it."""
    if keyword == "$ref":
        _resolve_ref(value, root)
    elif keyword == "type":
        names = [value] if isinstance(value, str) else value
        if not isinstance(names, list) or not names:
            raise SchemaSubsetError("type must be a string or a non-empty array of strings")
        for name in names:
            if not isinstance(name, str) or name not in _TYPE_NAMES:
                raise SchemaSubsetError(f"unsupported type name: {name!r}")
    elif keyword == "enum":
        if not isinstance(value, list) or not value:
            raise SchemaSubsetError("enum must be a non-empty array")
    elif keyword == "required":
        if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
            raise SchemaSubsetError("required must be an array of strings")
    elif keyword == "pattern":
        if not isinstance(value, str):
            raise SchemaSubsetError("pattern must be a string")
        try:
            re.compile(value)
        except re.error as exc:
            raise SchemaSubsetError(f"invalid pattern: {value!r}") from exc
    elif keyword == "uniqueItems":
        if not isinstance(value, bool):
            raise SchemaSubsetError("uniqueItems must be a boolean")
    elif keyword in ("minLength", "maxLength", "minItems", "maxItems"):
        _require_non_negative_int(value, keyword)
    elif keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        _require_number(value, keyword)


def _walk_schema(schema: Any, depth: int, root: Mapping[str, Any]) -> None:
    if not isinstance(schema, Mapping):
        raise SchemaSubsetError("every schema and subschema must be an object")
    if depth > MAX_SCHEMA_DEPTH:
        raise SchemaSubsetError(f"schema nesting depth exceeds maximum ({MAX_SCHEMA_DEPTH})")
    if ("then" in schema or "else" in schema) and "if" not in schema:
        raise SchemaSubsetError("then/else require a sibling if")
    for keyword, value in schema.items():
        if keyword not in SUPPORTED_KEYWORDS:
            raise SchemaSubsetError(f"unsupported schema keyword: {keyword!r}")
        _check_keyword_value(keyword, value, root)
        if keyword in ("properties", "$defs"):
            if not isinstance(value, Mapping):
                raise SchemaSubsetError(f"{keyword} must be an object of schemas")
            for sub_schema in value.values():
                _walk_schema(sub_schema, depth + 1, root)
        elif keyword in ("items", "if", "then", "else"):
            _walk_schema(value, depth + 1, root)
        elif keyword == "allOf":
            if not isinstance(value, list) or not value:
                raise SchemaSubsetError("allOf must be a non-empty array of schemas")
            for sub_schema in value:
                _walk_schema(sub_schema, depth + 1, root)
        elif keyword == "additionalProperties":
            if not isinstance(value, (bool, Mapping)):
                raise SchemaSubsetError("additionalProperties must be a boolean or a schema object")
            if not isinstance(value, bool):
                _walk_schema(value, depth + 1, root)


def assert_schema_supported(schema: Any) -> None:
    """Raise ``SchemaSubsetError`` unless every (sub)schema stays inside the supported subset.

    The whole schema is walked up front, so an unsupported keyword is rejected even
    when it sits in a branch the instance being validated would never reach.
    """
    _walk_schema(schema, 0, schema)


def schema_violations(instance: Any, schema: Mapping[str, Any]) -> list[str]:
    """Return every violation of ``schema`` by ``instance`` (empty when it is valid).

    Raises ``SchemaSubsetError`` when the schema itself is malformed or uses a
    keyword this validator does not implement.
    """
    assert_schema_supported(schema)
    errors: list[str] = []
    _validate(instance, schema, schema, "$", errors, 0)
    return errors


__all__ = [
    "MAX_SCHEMA_DEPTH",
    "SUPPORTED_KEYWORDS",
    "SchemaSubsetError",
    "assert_schema_supported",
    "json_equal",
    "schema_violations",
]
