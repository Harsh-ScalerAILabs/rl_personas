"""Fail-closed JSON-schema subset for action inputs; no runtime dependencies.

Unsupported validation keywords disable the operation during discovery, rather
than silently accepting inputs that the server would reject.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any


class ContractError(ValueError):
    """An invalid manifest, unsupported schema, or invalid action input."""


ANNOTATIONS = {
    "title",
    "description",
    "default",
    "examples",
    "example",
    "deprecated",
    "readOnly",
    "writeOnly",
    "nullable",
    "discriminator",
    "$schema",
    "$id",
}
KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "anyOf",
    "oneOf",
    "allOf",
    "not",
}


def check_schema(schema: Any) -> None:
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise ContractError("Schema must be an object or boolean")
    unsupported = set(schema) - KEYWORDS - ANNOTATIONS
    if unsupported:
        raise ContractError(f"Unsupported schema keywords: {sorted(unsupported)}")
    kind = schema.get("type")
    types = kind if isinstance(kind, list) else [kind] if kind is not None else []
    if any(t not in {"object", "array", "string", "integer", "number", "boolean", "null"} for t in types):
        raise ContractError("Unsupported schema type")
    if schema.get("format") not in {None, "date", "date-time", "uuid", "email", "int32", "int64", "float", "double"}:
        raise ContractError(f"Unsupported format: {schema['format']}")
    if schema.get("discriminator"):
        raise ContractError("Discriminator schemas need an explicit adapter schema")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ContractError("enum must be a nonempty array")
    for key in ("nullable", "uniqueItems"):
        if key in schema and type(schema[key]) is not bool:
            raise ContractError(f"{key} must be boolean")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except (re.error, TypeError) as error:
            raise ContractError("Invalid schema pattern") from error
    props = schema.get("properties", {})
    if not isinstance(props, dict) or any(not isinstance(k, str) for k in props):
        raise ContractError("Invalid schema properties")
    required = schema.get("required", [])
    if not isinstance(required, list) or any(not isinstance(k, str) for k in required):
        raise ContractError("Invalid required fields")
    for key in ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"):
        if key in schema and (type(schema[key]) is not int or schema[key] < 0):
            raise ContractError(f"Invalid {key}")
    for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
        if key in schema and (type(schema[key]) not in (int, float) or not math.isfinite(schema[key])):
            raise ContractError(f"Invalid {key}")
    if "multipleOf" in schema and schema["multipleOf"] <= 0:
        raise ContractError("multipleOf must be positive")
    for value in props.values():
        check_schema(value)
    for key in ("items", "additionalProperties", "not"):
        if key in schema:
            check_schema(schema[key])
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            if not isinstance(schema[key], list) or not schema[key]:
                raise ContractError(f"Invalid {key}")
            for value in schema[key]:
                check_schema(value)


def validate(value: Any, schema: Any, path: str = "$", *, depth: int = 0) -> None:
    """Validate against an already checked schema."""
    if depth > 40:
        raise ContractError("Input nesting exceeds 40")
    if schema is True:
        return
    if schema is False:
        raise ContractError(f"{path}: value forbidden")

    def matches(child: Any) -> bool:
        try:
            validate(value, child, path, depth=depth + 1)
            return True
        except ContractError:
            return False

    for combinator in ("anyOf", "oneOf", "allOf"):
        if combinator in schema:
            results = [matches(s) for s in schema[combinator]]
            if not {"anyOf": any(results), "oneOf": sum(results) == 1, "allOf": all(results)}[combinator]:
                raise ContractError(f"{path}: {combinator} mismatch")
    if "not" in schema and matches(schema["not"]):
        raise ContractError(f"{path}: forbidden schema match")
    if "enum" in schema and not any(_equal(value, v) for v in schema["enum"]):
        raise ContractError(f"{path}: value outside enum")
    if "const" in schema and not _equal(value, schema["const"]):
        raise ContractError(f"{path}: constant mismatch")
    kinds = schema.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if kinds and schema.get("nullable"):
        kinds = [*kinds, "null"]
    actual = {
        dict: "object",
        list: "array",
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        type(None): "null",
    }.get(type(value))
    if actual is None or (kinds and actual not in kinds and not (actual == "integer" and "number" in kinds)):
        raise ContractError(f"{path}: expected {kinds}, got {actual}")
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise ContractError(f"{path}: keys must be strings")
        missing = set(schema.get("required", [])) - set(value)
        if missing:
            raise ContractError(f"{path}: missing {sorted(missing)}")
        _bounds(len(value), schema, "minProperties", "maxProperties", path)
        props = schema.get("properties", {})
        for key, item in value.items():
            child = props.get(key, schema.get("additionalProperties", True))
            validate(item, child, f"{path}.{key}", depth=depth + 1)
    elif isinstance(value, list):
        _bounds(len(value), schema, "minItems", "maxItems", path)
        if schema.get("uniqueItems") and any(_equal(v, w) for i, v in enumerate(value) for w in value[:i]):
            raise ContractError(f"{path}: duplicate items")
        for i, item in enumerate(value):
            validate(item, schema.get("items", True), f"{path}[{i}]", depth=depth + 1)
    elif isinstance(value, str):
        _bounds(len(value), schema, "minLength", "maxLength", path)
        if "pattern" in schema and not re.search(schema["pattern"], value):
            raise ContractError(f"{path}: pattern mismatch")
        fmt = schema.get("format")
        try:
            if fmt == "date":
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    raise ValueError("date")
                date.fromisoformat(value)
            elif fmt == "date-time":
                if "T" not in value or datetime.fromisoformat(value.replace("Z", "+00:00")).utcoffset() is None:
                    raise ValueError("timezone required")
            elif fmt == "uuid":
                from uuid import UUID

                UUID(value)
            elif fmt == "email" and not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
                raise ValueError("email")
        except ValueError as error:
            raise ContractError(f"{path}: invalid {fmt}") from error
    elif type(value) in (int, float):
        if not math.isfinite(value):
            raise ContractError(f"{path}: non-finite number")
        _bounds(value, schema, "minimum", "maximum", path)
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ContractError(f"{path}: below exclusive minimum")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            raise ContractError(f"{path}: above exclusive maximum")
        if "multipleOf" in schema and not math.isclose(
            value / schema["multipleOf"], round(value / schema["multipleOf"])
        ):
            raise ContractError(f"{path}: not a multiple")


def _bounds(value: float, schema: dict[str, Any], low: str, high: str, path: str) -> None:
    if (low in schema and value < schema[low]) or (high in schema and value > schema[high]):
        raise ContractError(f"{path}: outside bounds")


def _equal(left: Any, right: Any) -> bool:
    # JSON booleans must not compare equal to numbers (Python's True == 1).
    import json

    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)
