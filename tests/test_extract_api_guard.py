"""The Public API guard: invariant 6 is enforced in code, not by convention.

The point of these tests is that the refusals survive someone later holding a credential
powerful enough to perform them.
"""

from __future__ import annotations

import pytest

from nl2vf.extract.api_guard import (
    FORBIDDEN_OPERATIONS,
    MUTATING_METHODS,
    PERMITTED_MUTATIONS,
    ForbiddenOperationError,
    assert_operation_permitted,
    normalize_path,
)

PROJECT = "4df87b45-4746-48ac-9663-a1c05ed7bcdd"


# ---------------------------------------------------------------------------------------
# The two invariant-6 refusals
# ---------------------------------------------------------------------------------------


def test_setting_detection_status_is_refused():
    """The governance hole. Reachable by a service account too, hence a code-level refusal."""
    with pytest.raises(ForbiddenOperationError) as exc:
        assert_operation_permitted("PATCH", f"/api/v1/public/detections/{PROJECT}/status")
    assert "invariant 6" in exc.value.reason
    assert "fingerprinted review" in exc.value.reason


def test_committing_a_detection_draft_is_refused():
    """Approving our own draft is the unattended auto-activation invariant 6 forbids."""
    with pytest.raises(ForbiddenOperationError) as exc:
        assert_operation_permitted(
            "POST", f"/api/v1/public/detection-authoring/{PROJECT}/commit"
        )
    assert "the human's act" in exc.value.reason


def test_authoring_a_draft_is_permitted_but_committing_it_is_not():
    """The boundary this module exists to draw: author yes, approve no."""
    assert_operation_permitted("POST", "/api/v1/public/detection-authoring")
    assert_operation_permitted("POST", f"/api/v1/public/detection-authoring/{PROJECT}/retest")
    assert_operation_permitted("POST", f"/api/v1/public/detection-authoring/{PROJECT}/revise")
    with pytest.raises(ForbiddenOperationError):
        assert_operation_permitted(
            "POST", f"/api/v1/public/detection-authoring/{PROJECT}/commit"
        )


# ---------------------------------------------------------------------------------------
# Evasion
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/public/detections/{id}/status",
        f"/api/v1/public/detections/{PROJECT}/status",
        f"/api/v1/public/detections/{PROJECT}/status/",
        f"/api/v1/public/detections/{PROJECT}/status?force=true",
        f"/api/v1/public/detections/{PROJECT.upper()}/status",
        "/api/v1/public/detections/7b7c67a3-0846-448c-850c-69d6e3632715/status",
    ],
)
def test_a_literal_id_or_query_string_does_not_evade_the_guard(path: str):
    with pytest.raises(ForbiddenOperationError):
        assert_operation_permitted("PATCH", path)


def test_method_case_does_not_evade_the_guard():
    for verb in ("patch", "Patch", "PATCH", " patch "):
        with pytest.raises(ForbiddenOperationError):
            assert_operation_permitted(verb, f"/api/v1/public/detections/{PROJECT}/status")


def test_normalize_path_collapses_ids_but_keeps_api_segments():
    assert (
        normalize_path(f"/api/v1/public/detections/{PROJECT}/status")
        == "/api/v1/public/detections/{id}/status"
    )
    # A 32-hex trace id in path position collapses too.
    assert (
        normalize_path("/api/v1/public/traces/7c0510d6ec3b1bcafcb3791791899c1f")
        == "/api/v1/public/traces/{id}"
    )
    assert normalize_path("/api/v1/public/detections") == "/api/v1/public/detections"


# ---------------------------------------------------------------------------------------
# Default-deny on mutation
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("verb", sorted(MUTATING_METHODS))
def test_an_unknown_mutation_is_refused_by_default(verb: str):
    """Fail-closed: a new write surface must be added deliberately, not inherited."""
    with pytest.raises(ForbiddenOperationError) as exc:
        assert_operation_permitted(verb, "/api/v1/public/some/future/write/surface")
    assert "not in PERMITTED_MUTATIONS" in exc.value.reason


def test_reads_are_allowed_by_default():
    """Reads cannot violate invariant 6; the holdout firewall governs what content is read."""
    for path in (
        "/api/v1/public/detections",
        f"/api/v1/public/detections/{PROJECT}/hits",
        "/api/v1/public/datasets",
        "/api/v1/public/anything/at/all",
    ):
        assert_operation_permitted("GET", path)


@pytest.mark.parametrize(("verb", "path"), sorted(PERMITTED_MUTATIONS))
def test_every_permitted_mutation_is_actually_permitted(verb: str, path: str):
    assert_operation_permitted(verb, path)


def test_no_operation_is_both_permitted_and_forbidden():
    """A contradiction here would make the guard's behaviour depend on check order."""
    overlap = set(PERMITTED_MUTATIONS) & set(FORBIDDEN_OPERATIONS)
    assert overlap == set(), f"contradictory guard entries: {overlap}"


def test_every_forbidden_operation_states_a_reason():
    for (verb, path), reason in FORBIDDEN_OPERATIONS.items():
        assert verb.isupper()
        assert path.startswith("/api/v1/public/")
        assert len(reason) > 60, f"{verb} {path} needs a real reason, not a label"


def test_direct_detection_creation_is_refused_in_favour_of_the_authoring_route():
    with pytest.raises(ForbiddenOperationError) as exc:
        assert_operation_permitted("POST", "/api/v1/public/detections")
    assert "draft -> preview -> commit" in exc.value.reason


def test_detection_deletion_is_refused():
    with pytest.raises(ForbiddenOperationError) as exc:
        assert_operation_permitted("DELETE", f"/api/v1/public/detections/{PROJECT}")
    assert "Gate 2A" in exc.value.reason


def test_publishing_an_incident_review_is_refused_but_a_snapshot_is_not():
    assert_operation_permitted("POST", "/api/v1/public/incidents/external")
    with pytest.raises(ForbiddenOperationError):
        assert_operation_permitted("POST", "/api/v1/public/incidents/reviews")


def test_error_message_warns_against_the_obvious_workaround():
    with pytest.raises(ForbiddenOperationError) as exc:
        assert_operation_permitted("PATCH", f"/api/v1/public/detections/{PROJECT}/status")
    assert "do not add it to PERMITTED_MUTATIONS" in str(exc.value)


# ---------------------------------------------------------------------------------------
# The MCP client stays read-only too
# ---------------------------------------------------------------------------------------


def test_mcp_client_exposes_no_triage_or_detection_mutation():
    """The guard covers the Public API; the MCP client's refusal is structural absence.

    Asserted here as well so both halves of "nl2vf does not mutate the corpus it measures"
    live in one place.
    """
    from nl2vf.extract.mcp import NeatlogsMcpClient

    for forbidden in (
        "create_detection",
        "create_detection_group",
        "triage_accept",
        "triage_dismiss",
        "triage_update",
        "triage_update_status",
        "triage_restore_version",
        "log_trace",
    ):
        assert not hasattr(NeatlogsMcpClient, forbidden), forbidden
