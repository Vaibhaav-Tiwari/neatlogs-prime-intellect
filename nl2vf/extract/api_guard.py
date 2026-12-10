"""Fail-closed guard on every Neatlogs Public API call ``nl2vf`` may make.

Why this exists as code rather than as a convention
---------------------------------------------------

Once this session holds a human OAuth token with ``configuration:write``, the credential is
strictly more powerful than the project needs. Two operations it would permit are governed by
SPEC.md §3 **invariant 6** -- "newly authored Detections remain inactive drafts until explicitly
confirmed by a Project Admin against the exact draft revision fingerprint" -- and a credential
that *can* perform them is exactly the condition under which someone performs them by accident:

* ``PATCH /detections/{detectionId}/status`` sets a Detection's activation state **without** the
  fingerprinted review. It is the governance hole: it accepts a service-account token as well,
  so it is reachable by the weaker credential too.
* ``POST /detection-authoring/{draftId}/commit`` is the confirmation itself. It is **the
  human's act, not ours.** Holding ``configuration:write`` means this session could approve its
  own draft, which is precisely the unattended auto-activation invariant 6 forbids. Authoring a
  draft is ours; approving it is not.

An instruction not to call them is not a control. This module makes the refusal structural:
every request routes through :func:`assert_operation_permitted`, mutations are **allowlisted**
rather than denylisted, and the two operations above are additionally named with their own
reason so the error explains itself.

Fail-closed, in two layers
--------------------------

1. :data:`FORBIDDEN_OPERATIONS` -- named operations that are refused with a specific reason.
   Checked first, so the message is the useful one.
2. **Default-deny on mutation.** Any ``POST``/``PUT``/``PATCH``/``DELETE`` that is not in
   :data:`PERMITTED_MUTATIONS` is refused. A new write surface therefore has to be added
   deliberately, which is the opposite of the failure mode where a credential quietly grows new
   reach.

``GET`` is allowed by default: reads cannot violate invariant 6, and the holdout firewall --
not this module -- is what governs which trace *content* may be read.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

__all__ = [
    "FORBIDDEN_OPERATIONS",
    "ForbiddenOperationError",
    "MUTATING_METHODS",
    "PERMITTED_MUTATIONS",
    "assert_operation_permitted",
    "normalize_path",
]

MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})

_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_HEX32_RE = re.compile(r"\b[0-9a-f]{32}\b")
_LONG_ID_RE = re.compile(r"\b[0-9a-zA-Z_-]{16,}\b")


def normalize_path(path: str) -> str:
    """Reduce a concrete request path to its OpenAPI template form.

    ``/api/v1/public/detections/4df87b45-.../status`` ->
    ``/api/v1/public/detections/{id}/status``, so a guard decision cannot be evaded by
    substituting a literal id. Query strings and trailing slashes are stripped.
    """
    cleaned = path.split("?", 1)[0].split("#", 1)[0]
    if len(cleaned) > 1:
        cleaned = cleaned.rstrip("/")
    cleaned = _UUID_RE.sub("{id}", cleaned)
    cleaned = _HEX32_RE.sub("{id}", cleaned)
    # Catch opaque non-UUID ids in path position, but never rewrite the literal API segments.
    parts = []
    for segment in cleaned.split("/"):
        if segment in ("", "api", "v1", "public") or segment.startswith("{"):
            parts.append(segment)
            continue
        if _LONG_ID_RE.fullmatch(segment) and not segment.islower():
            parts.append("{id}")
            continue
        parts.append(segment)
    return "/".join(parts)


FORBIDDEN_OPERATIONS: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("PATCH", "/api/v1/public/detections/{id}/status"): (
            "sets a Detection's activation state without the fingerprinted review that "
            "SPEC.md §3 invariant 6 requires. This is the governance hole: it accepts a "
            "service-account token too, so the weaker credential can reach it as well. "
            "Activation is a Project Admin's act via the detection-authoring commit route, "
            "with the exact draft revision fingerprint."
        ),
        ("POST", "/api/v1/public/detection-authoring/{id}/commit"): (
            "IS the invariant 6 confirmation -- the human's act, not nl2vf's. Holding "
            "configuration:write would let this session approve its own draft, which is the "
            "unattended auto-activation invariant 6 exists to forbid. nl2vf authors drafts; a "
            "Project Admin approves them."
        ),
        ("POST", "/api/v1/public/detections"): (
            "creates a Detection directly, bypassing the draft -> preview -> commit lifecycle "
            "that carries the human review. Use POST /detection-authoring instead, which "
            "produces a draft (activation_default: false)."
        ),
        ("DELETE", "/api/v1/public/detections/{id}"): (
            "destroys a Detection together with its change history and hit record. Reward "
            "Layer 1 translates Detections into parity assertions and Gate 2A scores against "
            "their hits, so deleting one silently invalidates past results."
        ),
        ("POST", "/api/v1/public/incidents/reviews"): (
            "publishes a coordinated incident *review* verdict. nl2vf has no standing to "
            "assert a review outcome on the project's incidents, and nothing in Subsystem B "
            "needs it."
        ),
    }
)
"""Operations ``nl2vf`` must never call, each with the reason it is refused."""

PERMITTED_MUTATIONS: frozenset[tuple[str, str]] = frozenset(
    {
        # Detection authoring, up to but NOT including the commit.
        ("POST", "/api/v1/public/detection-authoring"),
        ("POST", "/api/v1/public/detection-authoring/{id}/retest"),
        ("POST", "/api/v1/public/detection-authoring/{id}/revise"),
        ("POST", "/api/v1/public/detection-authoring/conversations"),
        ("POST", "/api/v1/public/detection-authoring/conversations/{id}/turns"),
        ("POST", "/api/v1/public/detection-authoring/conversations/{id}/cancel"),
        # Previewing a `code` Detection's source. Required before activation; no side effects
        # on project state beyond one bounded sample execution.
        ("POST", "/api/v1/public/detections/code/validate"),
        # Historical backfill of an ALREADY-CONFIRMED Detection, so its hits cover traces that
        # predate it. Classified destructive by the API because it consumes budget, not
        # because it changes the Detection.
        ("POST", "/api/v1/public/detections/{id}/backfills"),
        # Publishing our own incident snapshot as the external incident loop.
        ("POST", "/api/v1/public/incidents/external"),
        # Freezing a holdout Dataset. SPEC §9.9 routes the holdout freeze through the human
        # OAuth CLI (`datasets from-traces`); this entry exists so the Public API path is not
        # refused by default if that decision is ever revisited.
        ("POST", "/api/v1/public/datasets"),
    }
)
"""The only mutations ``nl2vf`` may make. Anything else mutating is refused by default."""


class ForbiddenOperationError(RuntimeError):
    """Raised when ``nl2vf`` attempts an API operation it must not perform.

    Carries :attr:`method`, :attr:`path` and :attr:`reason` so a caller can log the refusal
    without re-deriving why.
    """

    def __init__(self, method: str, path: str, reason: str) -> None:
        self.method = method
        self.path = path
        self.reason = reason
        super().__init__(
            f"nl2vf refuses {method} {path}: {reason} "
            f"(nl2vf.extract.api_guard -- this is a deliberate structural refusal, not a "
            f"missing feature; do not add it to PERMITTED_MUTATIONS to get past this)"
        )


def assert_operation_permitted(method: str, path: str) -> None:
    """Raise :class:`ForbiddenOperationError` unless this operation is permitted.

    Args:
        method: HTTP method, any case.
        path: request path, with or without concrete ids and a query string.

    Raises:
        ForbiddenOperationError: if the operation is explicitly forbidden, or is a mutation
            that is not explicitly permitted.
    """
    verb = method.strip().upper()
    template = normalize_path(path)

    reason = FORBIDDEN_OPERATIONS.get((verb, template))
    if reason is not None:
        raise ForbiddenOperationError(verb, template, reason)

    if verb in MUTATING_METHODS and (verb, template) not in PERMITTED_MUTATIONS:
        raise ForbiddenOperationError(
            verb,
            template,
            "is a mutation that is not in PERMITTED_MUTATIONS. Mutations are allowlisted, so a "
            "new write surface must be added deliberately with a stated reason rather than "
            "becoming reachable because a credential happens to allow it",
        )
