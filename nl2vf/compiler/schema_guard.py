"""Tier 3: strict schema & boundary guard (SPEC.md §5 Subsystem C Tier 3).

Out-of-distribution tool arguments are validated against the JSON Schema that
``harness_spec.yaml`` declares -- the *same* schema the production agent's tools advertise,
per invariant 1 -- and rejected with a **realistic typed error payload**. Never ungrounded
hallucinated mock text: the agent that passes a malformed ``order_id`` gets back something
shaped like a real service's validation error, so a recovery attempt has something concrete
to act on.

Two design decisions worth stating, because both are deliberate restrictions:

**A documented subset, which fails closed on anything outside it.** This module implements
the JSON Schema keywords the harness actually uses (see :data:`SUPPORTED_KEYWORDS`) and
:func:`assert_schema_supported` *rejects a schema containing any other keyword at compile
time*. The alternative -- ignoring unknown keywords at validation time, which is what a
permissive validator does -- would silently accept arguments a production service would
reject, and Tier 3 would then be testing a laxer boundary than production enforces. A
compile-time failure is recoverable; a quietly weaker guard is not detectable.

**No ``jsonschema`` dependency.** The subset is small, the error payloads have to be
service-shaped rather than validator-shaped, and the hermetic world may not depend on
anything it does not fully control.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = [
    "SUPPORTED_KEYWORDS",
    "SchemaGuardError",
    "UnsupportedSchemaError",
    "ValidationFailure",
    "apply_defaults",
    "assert_schema_supported",
    "validate_arguments",
]

SUPPORTED_KEYWORDS: frozenset[str] = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "enum",
        "pattern",
        "format",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "items",
        "default",
        "description",
        "title",
    }
)
"""Every JSON Schema keyword this guard understands.

``format`` is accepted and validated only for ``date-time``; any other format value is
recorded as unchecked rather than silently treated as validated -- see
:func:`_check_format`.
"""

_SUPPORTED_TYPES: frozenset[str] = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)

_CHECKED_FORMATS: frozenset[str] = frozenset({"date-time"})

_RFC3339 = re.compile(
    r"\A\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})\Z"
)


class SchemaGuardError(Exception):
    """Base class for Tier 3 boundary-guard problems."""


class UnsupportedSchemaError(SchemaGuardError):
    """Raised at compile time when a tool schema uses a keyword this guard cannot enforce.

    Deliberately fatal. A compiled task whose Tier 3 guard silently ignores, say,
    ``oneOf`` would accept arguments the production service rejects, so the hermetic world
    would be *more* permissive than production -- an invisible way for a task to become
    easier than the incident it was compiled from.
    """

    def __init__(self, tool: str, keywords: list[str], *, path: str = "") -> None:
        self.tool = tool
        self.keywords = sorted(keywords)
        self.path = path
        where = f" at {path}" if path else ""
        super().__init__(
            f"tool {tool!r} declares JSON Schema keyword(s) {self.keywords}{where} that the "
            f"Tier 3 boundary guard does not implement. Supported: "
            f"{sorted(SUPPORTED_KEYWORDS)}. The guard fails closed rather than ignoring an "
            f"unknown keyword, because ignoring it would make the compiled task accept "
            f"arguments production rejects (SPEC.md §5 Subsystem C Tier 3). Either extend "
            f"nl2vf.compiler.schema_guard with a real implementation and a test, or classify "
            f"the incident as uncompilable."
        )


class ValidationFailure(BaseModel):
    """One rejected argument, as a realistic typed error payload.

    The shape mirrors what a real validating service returns -- an error ``type``, a
    machine-readable ``code``, the offending ``field`` as a dotted path, and a message that
    names the constraint -- so the agent's recovery path has something concrete to work
    with rather than prose.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str = Field(default="ValidationError")
    code: str = Field(min_length=1, description="Machine-readable constraint code.")
    field: str = Field(description="Dotted path of the offending argument; '' for the root.")
    message: str = Field(min_length=1)
    expected: JsonValue = Field(default=None, description="The constraint that was violated.")
    received: JsonValue = Field(default=None, description="What was actually passed.")

    def as_payload(self) -> dict[str, JsonValue]:
        """The dict form embedded in a tool's typed error response."""
        return {
            "type": self.type,
            "code": self.code,
            "field": self.field,
            "message": self.message,
            "expected": self.expected,
            "received": self.received,
        }


def assert_schema_supported(tool: str, schema: dict[str, Any], *, path: str = "") -> None:
    """Raise :class:`UnsupportedSchemaError` if ``schema`` uses an unenforceable keyword.

    Called by the compiler for every tool before a task is emitted, and recursively for
    nested ``properties`` / ``items``.

    Args:
        tool: tool name, for the error message.
        schema: the JSON Schema body.
        path: dotted path of this subschema within the tool's schema.
    """
    if not isinstance(schema, dict):
        raise UnsupportedSchemaError(tool, ["<non-object subschema>"], path=path)
    unknown = [key for key in schema if key not in SUPPORTED_KEYWORDS]
    if unknown:
        raise UnsupportedSchemaError(tool, unknown, path=path)

    declared = schema.get("type")
    if declared is not None:
        if not isinstance(declared, str):
            raise UnsupportedSchemaError(tool, ["type: union types"], path=path)
        if declared not in _SUPPORTED_TYPES:
            raise UnsupportedSchemaError(tool, [f"type: {declared}"], path=path)

    for name, subschema in (schema.get("properties") or {}).items():
        assert_schema_supported(tool, subschema, path=f"{path}.{name}" if path else name)
    items = schema.get("items")
    if isinstance(items, dict):
        assert_schema_supported(tool, items, path=f"{path}[]" if path else "[]")
    elif items is not None:
        raise UnsupportedSchemaError(tool, ["items: tuple form"], path=path)


def apply_defaults(schema: dict[str, Any], arguments: dict[str, Any]) -> dict[str, Any]:
    """Return ``arguments`` with top-level ``default`` values filled in for absent keys.

    Defaults are applied *before* validation, matching how a real service materializes its
    declared defaults, and only for properties the caller omitted entirely -- an explicit
    ``None`` is left alone so a type error on it is still reported.
    """
    merged = dict(arguments)
    for name, subschema in (schema.get("properties") or {}).items():
        if name not in merged and isinstance(subschema, dict) and "default" in subschema:
            merged[name] = subschema["default"]
    return merged


def validate_arguments(
    schema: dict[str, Any], arguments: dict[str, Any]
) -> list[ValidationFailure]:
    """Validate ``arguments`` against ``schema``, returning every failure found.

    Returns an empty list when the arguments are valid. All failures are collected rather
    than short-circuiting, because a service that reports one error at a time turns a
    single bad call into several wasted turns.
    """
    return _validate(schema, arguments, path="")


def _validate(schema: Any, value: Any, *, path: str) -> list[ValidationFailure]:
    if not isinstance(schema, dict):  # pragma: no cover - guarded at compile time
        return []
    failures: list[ValidationFailure] = []

    declared = schema.get("type")
    if declared is not None and not _type_matches(declared, value):
        return [
            ValidationFailure(
                code="type_mismatch",
                field=path,
                message=(
                    f"{_describe(path)} must be of type {declared!r}, got "
                    f"{_json_type_name(value)}"
                ),
                expected=declared,
                received=_safe(value),
            )
        ]

    if "enum" in schema:
        allowed = schema["enum"]
        if value not in allowed:
            failures.append(
                ValidationFailure(
                    code="enum_mismatch",
                    field=path,
                    message=f"{_describe(path)} must be one of {allowed!r}, got {value!r}",
                    expected=allowed,
                    received=_safe(value),
                )
            )

    if isinstance(value, str):
        failures.extend(_check_string(schema, value, path=path))
    if isinstance(value, bool):
        pass  # bool is not a number here; JSON Schema treats them as distinct types.
    elif isinstance(value, int | float):
        failures.extend(_check_number(schema, value, path=path))
    if isinstance(value, dict):
        failures.extend(_check_object(schema, value, path=path))
    if isinstance(value, list):
        failures.extend(_check_array(schema, value, path=path))
    return failures


def _check_string(schema: dict[str, Any], value: str, *, path: str) -> list[ValidationFailure]:
    failures: list[ValidationFailure] = []
    minimum = schema.get("minLength")
    if isinstance(minimum, int) and len(value) < minimum:
        failures.append(
            ValidationFailure(
                code="too_short",
                field=path,
                message=(
                    f"{_describe(path)} must be at least {minimum} characters, "
                    f"got {len(value)}"
                ),
                expected=minimum,
                received=len(value),
            )
        )
    maximum = schema.get("maxLength")
    if isinstance(maximum, int) and len(value) > maximum:
        failures.append(
            ValidationFailure(
                code="too_long",
                field=path,
                message=(
                    f"{_describe(path)} must be at most {maximum} characters, "
                    f"got {len(value)}"
                ),
                expected=maximum,
                received=len(value),
            )
        )
    pattern = schema.get("pattern")
    if isinstance(pattern, str) and re.search(pattern, value) is None:
        failures.append(
            ValidationFailure(
                code="pattern_mismatch",
                field=path,
                message=f"{_describe(path)} must match {pattern!r}, got {value!r}",
                expected=pattern,
                received=value,
            )
        )
    failures.extend(_check_format(schema, value, path=path))
    return failures


def _check_format(schema: dict[str, Any], value: str, *, path: str) -> list[ValidationFailure]:
    """Validate ``format`` for the formats this guard actually checks.

    An unchecked format is not an error -- the schema is still supported -- but it is also
    not validated, and :data:`_CHECKED_FORMATS` is the honest list of what is.
    """
    declared = schema.get("format")
    if not isinstance(declared, str) or declared not in _CHECKED_FORMATS:
        return []
    if declared == "date-time" and _RFC3339.match(value) is None:
        return [
            ValidationFailure(
                code="format_mismatch",
                field=path,
                message=(
                    f"{_describe(path)} must be an RFC 3339 date-time "
                    f"(e.g. '2026-11-02T09:15:00Z'), got {value!r}"
                ),
                expected="date-time",
                received=value,
            )
        ]
    return []


def _check_number(
    schema: dict[str, Any], value: int | float, *, path: str
) -> list[ValidationFailure]:
    failures: list[ValidationFailure] = []
    bounds: list[tuple[str, str, str]] = [
        ("minimum", "below_minimum", "at least"),
        ("maximum", "above_maximum", "at most"),
        ("exclusiveMinimum", "below_exclusive_minimum", "greater than"),
        ("exclusiveMaximum", "above_exclusive_maximum", "less than"),
    ]
    for keyword, code, phrase in bounds:
        bound = schema.get(keyword)
        if not isinstance(bound, int | float) or isinstance(bound, bool):
            continue
        violated = {
            "minimum": value < bound,
            "maximum": value > bound,
            "exclusiveMinimum": value <= bound,
            "exclusiveMaximum": value >= bound,
        }[keyword]
        if violated:
            failures.append(
                ValidationFailure(
                    code=code,
                    field=path,
                    message=f"{_describe(path)} must be {phrase} {bound}, got {value}",
                    expected=bound,
                    received=value,
                )
            )
    return failures


def _check_object(
    schema: dict[str, Any], value: dict[Any, Any], *, path: str
) -> list[ValidationFailure]:
    failures: list[ValidationFailure] = []
    properties = schema.get("properties") or {}

    for name in schema.get("required") or []:
        if name not in value:
            failures.append(
                ValidationFailure(
                    code="missing_required_field",
                    field=_join(path, str(name)),
                    message=f"{_describe(_join(path, str(name)))} is required",
                    expected="present",
                    received=None,
                )
            )

    if schema.get("additionalProperties") is False:
        for name in sorted(str(key) for key in value):
            if name not in properties:
                failures.append(
                    ValidationFailure(
                        code="unknown_field",
                        field=_join(path, name),
                        message=(
                            f"{_describe(_join(path, name))} is not an accepted argument; "
                            f"accepted: {sorted(properties)}"
                        ),
                        expected=sorted(properties),
                        received=name,
                    )
                )

    for name, subschema in properties.items():
        if name in value:
            failures.extend(_validate(subschema, value[name], path=_join(path, name)))
    return failures


def _check_array(
    schema: dict[str, Any], value: list[Any], *, path: str
) -> list[ValidationFailure]:
    failures: list[ValidationFailure] = []
    minimum = schema.get("minItems")
    if isinstance(minimum, int) and len(value) < minimum:
        failures.append(
            ValidationFailure(
                code="too_few_items",
                field=path,
                message=f"{_describe(path)} must have at least {minimum} items, got {len(value)}",
                expected=minimum,
                received=len(value),
            )
        )
    maximum = schema.get("maxItems")
    if isinstance(maximum, int) and len(value) > maximum:
        failures.append(
            ValidationFailure(
                code="too_many_items",
                field=path,
                message=f"{_describe(path)} must have at most {maximum} items, got {len(value)}",
                expected=maximum,
                received=len(value),
            )
        )
    items = schema.get("items")
    if isinstance(items, dict):
        for index, item in enumerate(value):
            failures.extend(_validate(items, item, path=f"{path}[{index}]"))
    return failures


def _type_matches(declared: str, value: Any) -> bool:
    if declared == "null":
        return value is None
    if declared == "boolean":
        return isinstance(value, bool)
    if declared == "integer":
        # JSON has one number type, so 3.0 is a valid integer; 3.5 and True are not.
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if declared == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if declared == "string":
        return isinstance(value, str)
    if declared == "array":
        return isinstance(value, list)
    if declared == "object":
        return isinstance(value, dict)
    return False  # pragma: no cover - guarded by assert_schema_supported


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _describe(path: str) -> str:
    return f"argument {path!r}" if path else "the argument object"


def _safe(value: Any) -> JsonValue:
    """Coerce an arbitrary received value into something JSON-serializable for the payload."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list):
        return [_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    return repr(value)
