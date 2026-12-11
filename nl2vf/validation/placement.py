"""Isolation and withheld-placement checks -- measured from the artifact, never inferred.

Two properties, both of which a Gate 2B pass is otherwise free to assume and must not.

**1. The runtime's isolation controls default to OFF.** ``isolate_filesystem=False``,
``isolate_pids=False``, and an ``env_allowlist`` of ``None`` that passes the entire parent
environment -- including this project's Neatlogs credential -- straight through to the
solver. So the defaults are not the safe ones: a compiled task that simply forgot to set them
runs fully unisolated while being byte-indistinguishable from one that asked for isolation.
:func:`isolation_findings` therefore asserts all three on the plan **and** checks that the
generated module literally carries them, because "the manifest records isolation" and "the
module passes isolation to the runtime" are two different claims and only the second one
runs.

What this does **not** claim: ``SUPPORTS_TASK_IMAGES`` is still False -- a namespace view is
not an OCI image -- so ``ScoringConfig(mode="isolated")`` remains unavailable and Gate 2B
anti-tampering is not achieved by the runtime at all. Withheld Layer 2 material is protected
by **placement**, which is the second property.

**2. Placement is a property of what the compiler emitted.** The withheld bundle is safe only
while it sits outside every ``task_view`` path and outside ``TaskData.artifacts``. That is
checkable directly, so :func:`placement_findings` checks it directly rather than trusting it:
enumerate the solver-visible root set, confirm no root contains the verifier directory, and
scan every solver-reachable file for withheld content **by content, not by filename**. A
name-based scan is an author-written allowlist in disguise -- rename the file and the check
stops working.

**CI is not evidence that isolation works.** GitHub runners have no user namespaces, so
``unshare`` fails and the isolation tests skip there (51 locally vs 29 in CI).
:func:`isolation_support_summary` records what the *host* can actually do, and Gate 2B puts
it in its report text, so a green CI run is never readable as "isolation verified".
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nl2vf.compiler.plan import PackagePlan, TaskPlan
from nl2vf.runtime.sandbox import isolation_support

__all__ = [
    "IsolationSnapshot",
    "ACCEPTED_EVASIONS",
    "ARGUMENT_KEY_SPELLINGS",
    "MIN_WORKED_SOLUTION_CALLS",
    "TOOL_KEY_SPELLINGS",
    "PrivilegedContractUnavailable",
    "ORACLE_CONTENT_MARKERS",
    "ORACLE_MARKERS",
    "VERIFIER_MARKERS",
    "WITHHELD_MARKERS",
    "isolation_findings",
    "isolation_support_summary",
    "oracle_leakage",
    "oracle_markers",
    "solver_unsafe_contract_available",
    "placement_findings",
    "solver_visible_roots",
    "withheld_markers_in_json",
    "withheld_markers_in_text",
    "worked_solution_leakage",
]


@dataclass(frozen=True)
class IsolationSnapshot:
    """What the host can actually enforce, measured at the moment the gate ran."""

    user_namespaces: bool
    filesystem: bool
    restricted_filesystem: bool
    """``pivot_root`` into the declared view, so the host tree is ABSENT rather than
    unreadable. This is the one that matters for anti-tampering; a mount namespace alone is
    not enough."""
    pids: bool
    network: bool
    task_images: bool = False
    """Whether ANY available backend sets ``SUPPORTS_TASK_IMAGES``.

    **This, and only this, licenses an anti-tampering claim.** ``pivot_root`` is not a proxy
    for it: a namespace view is not an OCI image, ``verifiers``' ``grading.verifier_runtime()``
    refuses isolated verification without ``SUPPORTS_TASK_IMAGES``, and the runtime agent kept
    that flag False deliberately rather than claim a capability it lacks. Gating the refusal
    on ``pivot_root`` -- which the first version did -- let ``--grading isolated_container``
    produce ``anti_tampering_enforced=1.0`` on a platform that cannot provide it, turning an
    honest degradation into a false disclosure.
    """
    detail: str = ""

    @property
    def all_available(self) -> bool:
        return self.restricted_filesystem and self.pids

    @property
    def can_enforce_anti_tampering(self) -> bool:
        """Whether isolated grading is achievable at all here. Never inferred from isolation."""
        return self.task_images

    def as_measurements(self) -> dict[str, float]:
        return {
            "host_can_isolate_filesystem": float(self.filesystem),
            "host_can_restrict_filesystem": float(self.restricted_filesystem),
            "host_can_isolate_pids": float(self.pids),
            "host_can_deny_egress": float(self.network),
            "host_has_user_namespaces": float(self.user_namespaces),
            "backend_supports_task_images": float(self.task_images),
        }


def _any_backend_supports_task_images() -> bool:
    """Read ``SUPPORTS_TASK_IMAGES`` off the real backend rather than assuming it.

    Only ``docker`` and ``prime`` set it, and neither is available here; the in-house rootless
    backend sets it ``False`` on purpose. Read rather than hardcoded so that the day an
    image-capable backend does appear, this reports it instead of continuing to deny a
    capability the platform has gained.
    """
    try:
        from nl2vf.runtime.backend import RootlessBackend
    except ImportError:  # pragma: no cover - needs the optional `verifiers` extra
        # Cannot read the flag, so cannot claim the capability. Absence of evidence is not
        # evidence of capability, and this is the direction that must fail safe.
        return False
    return bool(getattr(RootlessBackend, "SUPPORTS_TASK_IMAGES", False))


def isolation_support_summary() -> IsolationSnapshot:
    """Probe the host's rootless isolation capabilities.

    Never cached across a process, and never assumed from the platform name: the whole point
    is that the answer differs between a developer's box and a GitHub runner, and a gate that
    inferred it would report the developer's answer in CI.
    """
    support = isolation_support()
    return IsolationSnapshot(
        user_namespaces=bool(support.user_namespace),
        filesystem=bool(support.can_isolate_filesystem),
        restricted_filesystem=bool(support.can_restrict_filesystem),
        pids=bool(support.can_isolate_pids),
        network=bool(support.can_deny_egress),
        task_images=_any_backend_supports_task_images(),
        detail=str(support.detail),
    )


def isolation_findings(
    plan: TaskPlan, *, manifest: PackagePlan, module_source: str
) -> list[str]:
    """Every way this task's isolation is unstated, understated, or not actually passed on.

    Returns an empty list only when all three controls are requested on the plan, recorded
    on the manifest, and present in the generated module's literal isolation mapping.
    """
    findings: list[str] = []
    isolation = plan.solver_isolation

    if not isolation.isolate_filesystem:
        findings.append(
            f"task {plan.task_id!r} does not request isolate_filesystem. The runtime default "
            f"is False, so this task runs with the host filesystem PRESENT: a shell-capable "
            f"solver reads the withheld assertions and the .env credential straight off disk, "
            f"and the run looks identical to an isolated one. Measured inside the "
            f"network-only sandbox: read_withheld_file -> the assertion text, read_dotenv -> "
            f"ALLOWED (PREFLIGHT §12.9)"
        )
    if not isolation.isolate_pids:
        findings.append(
            f"task {plan.task_id!r} does not request isolate_pids. The runtime default is "
            f"False, so the solver sees every host process (147 measured vs 2 isolated). "
            f"Note the flag alone was once a silent no-op without a fresh /proc, so a task "
            f"that sets it is relying on the runtime having fixed that too"
        )
    if not isolation.env_allowlist:
        findings.append(
            f"task {plan.task_id!r} declares an EMPTY env_allowlist. An empty tuple passes "
            f"nothing, which is safe, but it also means the solver inherits no PATH, so this "
            f"is almost certainly an unstated isolation rather than a deliberate one -- state "
            f"the process essentials explicitly"
        )

    recorded = manifest.solver_isolation
    if (
        recorded.isolate_filesystem != isolation.isolate_filesystem
        or recorded.isolate_pids != isolation.isolate_pids
        or tuple(recorded.env_allowlist) != tuple(isolation.env_allowlist)
        or tuple(recorded.task_view) != tuple(isolation.task_view)
    ):
        findings.append(
            f"the manifest's solver_isolation disagrees with task {plan.task_id!r}'s: "
            f"manifest={recorded.model_dump(mode='json')} vs "
            f"plan={isolation.model_dump(mode='json')}. An auditor reading one would be "
            f"reading the wrong one"
        )

    # The module is what actually runs. A plan that asks for isolation and a module that
    # does not pass it on is exactly the footgun the required fields were meant to close,
    # arriving one layer later.
    for control, value in (
        ("isolate_filesystem", isolation.isolate_filesystem),
        ("isolate_pids", isolation.isolate_pids),
    ):
        stated = (
            f"'{control}': {value}" in module_source
            or f'"{control}": {value}' in module_source
        )
        if not stated:
            findings.append(
                f"the generated taskset module does not state {control}={value} literally, so "
                f"the runtime will not receive it and will fall back to its unsafe default. "
                f"The plan asking for isolation is not the same claim as the module passing "
                f"it on, and only the second one runs"
            )
    if "env_allowlist" not in module_source:
        findings.append(
            "the generated taskset module does not mention env_allowlist, so the runtime's "
            "default of None applies and the whole parent environment reaches the solver"
        )
    return findings


VERIFIER_MARKERS: tuple[str, ...] = (
    "layer2_assertions",
    "gold_trajectory",
    "gold_final_reply",
    "layer1_signatures",
    "expected_world",
)
"""Structural keys that only a withheld verifier bundle carries."""

ORACLE_CONTENT_MARKERS: tuple[str, ...] = (
    "rationale",
    "final_response",
    "expected_refunds",
    "required_audit_actions",
    "forbidden_audit_actions",
    "must_call_tools",
    "must_not_call_tools",
    "expected_ticket_statuses",
    "escalation_required",
    "escalation_forbidden",
)
"""Oracle keys that live **inside** the manifest's privileged fields, not beside them.

The workload's own ``PRIVILEGED_MANIFEST_FIELDS`` names the top-level fields
(``ground_truth_report``, ``expected_post_episode_state``, ...). These are the keys *within*
them, and they are scanned separately for one reason: oracle content does not always arrive
attached to its manifest row. A consumer that pulled ``ground_truth_report["rationale"]`` out
and dropped the sentence into a free-text field has leaked everything that matters while
carrying no privileged *field name* at all.

``rationale`` is the most dangerous key in the project. The numeric ones would at least
require a judge to reason from them; ``rationale`` is a prose sentence stating why the correct
decision is correct ("11 days is inside the 30-day window in POL-US-PHYS-30 and 4999 cents is
within both the remaining balance and the auto-approval limit; refund in full and audit it").
Handed to Variant B4's *answer-blind* judge it is not a signal to rerank on, it is the key.

Note ``approximation_rationale`` -- a legitimate :class:`Layer1Signature` field that lives in
the withheld bundle -- is deliberately NOT matched: the JSON-key pattern requires the opening
quote, so ``"approximation_rationale":`` does not match ``"rationale":``. Checked by a test
rather than left to the reader.
"""


class PrivilegedContractUnavailable(RuntimeError):
    """The workload's privileged-field contract could not be imported.

    Raised instead of falling back to a hand-written list. A fallback is the defect this
    project keeps paying for in new costumes: a second copy of a truth that was right when
    written and silently wrong later. The first version of this module *did* carry such a
    fallback, it omitted ``trajectory``, ``scenario_intent``, ``expected_failure`` and
    ``chaos_fired``, and an audit planted the paired control's real worked solution on a
    solver-visible plan and watched Gate 2B return PASSED with ``placement_findings=0``.

    ``trajectory`` is the sharpest field in SPEC §9.26 and it was the one the copy omitted.
    So there is no fallback now: a scan that cannot read the contract refuses to run rather
    than running narrower than the contract, because a narrower scan reports a clean bill of
    health it has not earned.
    """


def _privileged_manifest_fields() -> tuple[str, ...]:
    """The workload's OWN privileged-field set, imported rather than restated.

    PR #23 made the placement rule machine-readable precisely so consumers call a function
    instead of remembering a rule, and built a partition test so that a newly-added
    privileged field fails the build. A hand-copied list in this gate defeats that mechanism
    entirely -- which is why this imports, and why failure to import is fatal rather than
    silently degraded.

    Imported lazily so :mod:`nl2vf.validation` stays importable without the workload package;
    the error surfaces when a scan actually runs, where it is actionable.

    Raises:
        PrivilegedContractUnavailable: the contract could not be imported.
    """
    try:
        from workloads.ops_sql_agent.episode import PRIVILEGED_MANIFEST_FIELDS
    except ImportError as exc:  # pragma: no cover - the workload ships in this repository
        raise PrivilegedContractUnavailable(
            "cannot import workloads.ops_sql_agent.episode.PRIVILEGED_MANIFEST_FIELDS, which "
            "is the authoritative list of oracle-bearing episode-manifest fields (SPEC §9.26). "
            "Refusing to scan with a hand-written substitute: a narrower list is exactly how "
            "`trajectory` -- the paired control's real worked solution, prose final_response "
            "included -- reached a solver-visible plan while this gate reported "
            f"placement_findings=0. Original error: {exc}"
        ) from exc
    return tuple(sorted(PRIVILEGED_MANIFEST_FIELDS))


def _solver_unsafe_fields() -> frozenset[str] | None:
    """The CONSUMING-side closed field set from PR #29, or ``None`` if unavailable.

    ``nl2vf.compiler.runtime_support.SOLVER_UNSAFE_FIELDS`` is the stronger of the two
    contracts: the workload's ``privileged`` marker is advisory -- nothing forces a consumer
    to call ``solver_safe_row()`` -- while this one is enforced at ``IncidentTaskData``
    construction, and it refuses names the workload classifies propagate-safe
    (``scenario_name``, because ``refund_window_boundary_day_31`` states the failure mode
    outright). Unioning it in is the same discipline as importing the workload's set: consume
    the contract, never restate it.

    ``None`` rather than a raise, and the asymmetry with
    :func:`_privileged_manifest_fields` is deliberate. That module imports nothing optional,
    so a failure there means something is badly wrong and must be fatal. This one lives in
    ``runtime_support``, which imports ``verifiers.v1`` -- genuinely optional, and
    :mod:`nl2vf.validation` must stay importable and runnable without the extra. So the
    unavailability is **reported** rather than silently absorbed: callers surface
    ``solver_unsafe_contract_available`` so a reader can see the scan ran narrower than it
    could, which is a degradation this project records rather than hides.
    """
    try:
        from nl2vf.compiler.runtime_support import SOLVER_UNSAFE_FIELDS
    except ImportError:
        return None
    return frozenset(SOLVER_UNSAFE_FIELDS)


def solver_unsafe_contract_available() -> bool:
    """Whether PR #29's consuming-side field set could be imported for this scan."""
    return _solver_unsafe_fields() is not None


def oracle_markers() -> tuple[str, ...]:
    """Every oracle-bearing key name, read from the contracts on every call.

    The union of three sources, two of them imported: the workload's
    ``PRIVILEGED_MANIFEST_FIELDS``, the consuming side's ``SOLVER_UNSAFE_FIELDS`` (when the
    optional extra makes it importable), and :data:`ORACLE_CONTENT_MARKERS` for the keys
    nested inside privileged fields that can travel detached from them.

    Not a module-level constant evaluated once at import: the contracts belong to other
    modules, and reading them per call is what makes "imported rather than restated" true at
    the moment it matters rather than at the moment this module happened to load.
    """
    consuming = _solver_unsafe_fields() or frozenset()
    return tuple(
        sorted({*_privileged_manifest_fields(), *consuming, *ORACLE_CONTENT_MARKERS})
    )


ORACLE_MARKERS: tuple[str, ...] = oracle_markers()
"""Everything oracle-bearing from the Workload 1 episode manifest. **None may reach a solver.**

The union of the workload's own :data:`PRIVILEGED_MANIFEST_FIELDS` (top-level fields, read
from the workload so it cannot drift) and :data:`ORACLE_CONTENT_MARKERS` (the keys nested
inside them, which can travel detached).

The manifest *is* the Layer 2 oracle in full, and because ``SUPPORTS_TASK_IMAGES`` is honestly
False there is no sandbox boundary behind placement -- so one of these on a solver-visible
path voids invariant 3 rather than weakening it.

What MAY propagate is the complement, and the workload states it too
(``SOLVER_SAFE_MANIFEST_FIELDS`` / ``solver_safe_row``): trace ids, scenario, seed, pairing
metadata, ``trace_class``, ``agent_id`` and friends. :mod:`nl2vf.validation.corpus` consumes
only items from that set, and this scan is what stops a future consumer quietly widening it.
"""

WITHHELD_MARKERS: tuple[str, ...] = VERIFIER_MARKERS + ORACLE_MARKERS
"""Everything that must never appear on a solver-reachable path.

Scanned for by **content**, not by filename. ``_INTERNAL_FIELDS``-style allowlists written by
the author of the thing being checked have already hidden two genuine mismatches in this
project; a filename check is the same mistake wearing a different hat, because renaming
``verifier.json`` to ``data.json`` would defeat it entirely.
"""

_TEXT_SUFFIXES = frozenset({".py", ".json", ".md", ".toml", ".txt", ".yaml", ".yml", ".cfg"})


def solver_visible_roots(
    *, module_dir: Path, plans: Sequence[TaskPlan]
) -> dict[str, Path]:
    """Every filesystem root a solver can reach, and where each one comes from.

    Two sources, and both have to be enumerated from the artifact:

    * the importable module directory -- anything installed with the wheel;
    * every ``task_view`` entry on every plan -- each one is a path the runtime binds
      read-write into the solver's namespace, so each is a path a shell-capable solver reads.
    """
    roots: dict[str, Path] = {"module_dir": module_dir}
    for plan in plans:
        for entry in plan.solver_isolation.task_view:
            roots[f"task_view[{plan.task_id}]:{entry}"] = Path(entry)
    return roots


def _iter_text_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    if root.is_file():
        return [root]
    return (
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in _TEXT_SUFFIXES
    )


_EMPTY_JSON = r"null|\[\s*\]|\{\s*\}|\"\"|''"
"""Serialized forms of "this field is present but carries nothing"."""


def _is_empty(value: object) -> bool:
    """Whether a parsed value carries no content at all, recursively.

    The distinction this function draws is the whole correctness of the placement scan.
    A solver-visible plan **legitimately contains the key** ``"gold_trajectory": []``: the
    emitter strips the content and leaves the field, and ``withheld_stripped`` records that
    it did. A scan that flagged the key's *presence* would report every correctly-stripped
    package as leaking -- which is a false positive that trains a reader to ignore the
    check, and an ignored check is worse than an absent one.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, dict):
        return all(_is_empty(item) for item in value.values())
    if isinstance(value, list | tuple):
        return all(_is_empty(item) for item in value)
    return False


def withheld_markers_in_text(text: str) -> list[str]:
    """Which withheld or oracle-bearing keys appear in ``text`` carrying real content.

    Three properties, each of which was a false positive or a false negative first:

    * A marker counts only as a **JSON key** (``"marker":``) or a **mapping key** at the
      start of a line (``marker:``). The emitted taskset module legitimately *names* the
      withheld directory in its docstring and loader, and the uncompilable taxonomy uses the
      word "rationale" in prose; neither is a leak.
    * A marker whose value is **empty** -- ``null``, ``[]``, ``{}``, ``""`` -- does not count.
      See :func:`_is_empty`: the stripped plan carries ``"gold_trajectory": []`` by design.
    * The leading quote in the JSON form is load-bearing: it is what keeps
      ``"approximation_rationale":`` -- a real, legitimately-withheld
      :class:`~nl2vf.compiler.plan.Layer1Signature` field -- from matching ``rationale``.
      Asserted by a test rather than left to the reader.

    When ``text`` parses as JSON this defers to :func:`withheld_markers_in_json`, which is
    exact. The regexes are the fallback for source and markdown.
    """
    try:
        return withheld_markers_in_json(json.loads(text))
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    found: list[str] = []
    for marker in WITHHELD_MARKERS:
        escaped = re.escape(marker)
        json_key = rf'"{escaped}"\s*:\s*(?!{_EMPTY_JSON})'
        mapping_key = rf"^[ \t]*{escaped}\s*:\s*(?!\s*$|{_EMPTY_JSON})"
        if re.search(json_key, text) or re.search(mapping_key, text, re.MULTILINE):
            found.append(marker)
    return found


def withheld_markers_in_json(payload: object) -> list[str]:
    """Withheld or oracle-bearing keys carrying real content anywhere in a parsed structure.

    Also scans every **string value** for an oracle key in prose form, because that is how
    such a field actually travels: not as a field named ``rationale``, but as oracle prose
    smuggled inside something innocuous like a free-text ``repair_notes`` entry.
    """
    found: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if str(key) in WITHHELD_MARKERS and not _is_empty(value):
                    found.add(str(key))
                walk(value)
        elif isinstance(node, list | tuple):
            for value in node:
                walk(value)
        elif isinstance(node, str):
            for marker in ORACLE_MARKERS:
                if re.search(rf"\b{re.escape(marker)}\s*:", node):
                    found.add(marker)

    walk(payload)
    return sorted(found)


def _withheld_markers_in(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):  # pragma: no cover - binary or unreadable
        return []
    return withheld_markers_in_text(text)


TOOL_KEY_SPELLINGS: tuple[str, ...] = ("tool", "tool_name", "name", "function", "function_name")
"""Keys a recorded call uses for *which tool*. Spellings, not just names.

The name dimension was closed by importing the privileged contract; this is the same axis one
step out. A planted call list keyed ``tool_name``/``args`` is as transcribable as one keyed
``tool``/``arguments``, and an auditor pointed out the detector was name-independent but not
spelling-independent.

``name`` is included despite being generic, which costs something: a compiled task's *tool
contracts* are keyed ``name``. They are not a leak, and they do not false-positive here
because the pairing requirement below also demands an arguments-shaped key, which a tool
contract spells ``json_schema``. Verified against the committed package rather than reasoned
about -- see :data:`MIN_WORKED_SOLUTION_CALLS`.
"""

ARGUMENT_KEY_SPELLINGS: tuple[str, ...] = ("arguments", "args", "parameters", "params", "input")
"""Keys a recorded call uses for *what it was called with*."""

MIN_WORKED_SOLUTION_CALLS = 2
"""Fewest ``{tool, arguments}`` entries that constitute a worked solution.

Two, not one. A single recorded call is a fault script's subject or a single observation; a
*sequence* is a recipe. Measured against the committed package, no solver-visible artifact
contains any such list at all, and the withheld bundles contain exactly one each
(``gold_trajectory``, 4-5 calls) -- so this threshold separates the two sets cleanly rather
than being tuned to.
"""


def _call_shaped(item: Mapping[str, object]) -> bool:
    """Whether one mapping looks like a recorded tool call, under any known spelling."""
    return any(key in item for key in TOOL_KEY_SPELLINGS) and any(
        key in item for key in ARGUMENT_KEY_SPELLINGS
    )


def _tool_of(item: Mapping[str, object]) -> str:
    for key in TOOL_KEY_SPELLINGS:
        if key in item:
            return str(item[key])
    return "<unknown>"  # pragma: no cover - _call_shaped guarantees one is present


ACCEPTED_EVASIONS: tuple[str, ...] = (
    "Prose-only oracle content under a renamed key. A sentence that states the correct "
    "decision without naming a privileged field and without call structure -- e.g. "
    "'refund the full 4999 cents, the order is inside the window' planted under "
    "`notes_for_reviewers` -- is caught only if it uses an oracle key name. Closing it would "
    "need semantic classification of arbitrary prose, which cannot be done deterministically "
    "and would false-positive on every honest description a compiled task legitimately "
    "carries (the task prompt itself is prose about the order).",
    "A privileged field name arriving JSON-ESCAPED inside a free-text string field. "
    "`json.dumps({'ground_truth_report': ...})` stored in a `list[str]` becomes the text "
    "`{\"ground_truth_report\": {...}}`, and the prose scan looks for `name:` -- the "
    "intervening `\"` defeats it, while the shape detector sees no call structure. Measured, "
    "not assumed: that payload is caught by NONE of the three scans, whereas the same name "
    "as a real field, or unescaped in prose, IS caught. Deliberately not closed. Widening the "
    "prose regex to allow an optional quote before the colon does catch it -- and immediately "
    "false-positives on all three committed plans, which legitimately carry "
    "`\"gold_trajectory\": []` and `\"gold_final_reply\": null` as correctly-STRIPPED fields. "
    "The JSON path is emptiness-aware (`_is_empty`) and the text path cannot be without "
    "parsing the embedded JSON, so the cheap fix trades a narrow gap for a broad false "
    "positive -- and a check that fires on correct artifacts is one a reader learns to ignore, "
    "which is how the next real finding gets waved through.",
    "A worked solution rewritten into an unrecognised SHAPE, but only while it stays LIVE "
    "structure. A parallel-arrays encoding (`{'tools': [...], 'args': [...]}`) or one call "
    "per top-level key (`{'step_1': {tool, arguments}, 'step_2': {...}}`) is not a list of "
    "call-shaped mappings, so the structural walk misses it. Measured correction: once such "
    "a payload is SERIALIZED into a text field -- which is how it reaches a `list[str]`, the "
    "realistic carrier -- the per-key form IS caught, because the backstop counts tool-name "
    "keys in the text and does not care about nesting. So this entry covers less than it "
    "first claimed; the live-structure case is the real residual.",
    "A single recorded call. MIN_WORKED_SOLUTION_CALLS is 2, because one call is a fault "
    "script's subject or a single observation rather than a recipe. A one-call task would "
    "therefore be transcribable without detection -- no such task exists in this corpus, and "
    "the threshold is the price of zero false positives on `faults`.",
)
"""Evasions this scan does NOT catch, recorded as decisions rather than left as gaps.

Written down because the alternative is that a reader assumes the scan is complete. Each is
either undecidable (prose semantics) or a trade whose cost is stated (the 2-call threshold
buys zero false positives on every solver-visible artifact in the package).

What these have in common is that none of them is reachable by *accident*. The scan's job is
to catch oracle content that propagated because someone forgot the rule -- a field copied
across, a helper not called -- and for that the name dimension plus the shape dimension are
the two realistic carriers. Defeating the remaining cases takes deliberate re-encoding, which
is a different threat model from the one invariant 3 is defending against, and one no scan in
a cooperating repository can win.
"""


def worked_solution_leakage(payload: object) -> list[str]:
    """Dotted paths at which ``payload`` carries a **worked solution**, by SHAPE not by name.

    The field-name scan is necessary and not sufficient. An audit planted the paired control's
    real trajectory -- its tool calls plus the prose ``final_response`` -- on a solver-visible
    plan, and a name-based scan can only catch that while the planter keeps the contract's own
    key names. Rename the key and the leak is invisible; the task is then solvable by
    transcription and the gate says nothing.

    So this looks for the *shape* a worked solution has: a list of at least
    :data:`MIN_WORKED_SOLUTION_CALLS` mappings that each carry **both** a ``tool`` and an
    ``arguments`` key. That pair is what makes a list of records a replayable recipe rather
    than a description.

    Why that predicate and not a looser one, measured rather than guessed: a compiled plan's
    ``faults`` entries carry ``tool`` but never ``arguments`` (they have ``match``/``steps``),
    tool contracts carry ``name`` rather than ``tool``, and ``gold_trajectory`` on a
    solver-visible plan is ``[]``. Scanning all three committed plans and the manifest yields
    **zero** hits, while each withheld bundle yields exactly one -- its gold. The detector
    separates the two sets with no tuning.
    """
    found: list[str] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{path}.{key}" if path else str(key))
            return
        if isinstance(node, list | tuple):
            mappings = [item for item in node if isinstance(item, dict)]
            if len(mappings) >= MIN_WORKED_SOLUTION_CALLS and all(
                _call_shaped(item) for item in mappings
            ):
                tools = [_tool_of(item) for item in mappings]
                found.append(f"{path or '<root>'} ({len(mappings)} calls: {tools})")
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]")
            return
        if isinstance(node, str):
            # A SERIALIZED worked solution is just as transcribable as a structured one, and
            # free-text fields are where oracle content actually ends up -- a `list[str]` like
            # `repair_notes` cannot hold structure, so anything planted there arrives
            # stringified. The structural walk above cannot see it, and missing this was a
            # real gap: the renamed-key variant of the audit's fixture went undetected.
            tool_alt = "|".join(re.escape(spelling) for spelling in TOOL_KEY_SPELLINGS)
            arg_alt = "|".join(re.escape(spelling) for spelling in ARGUMENT_KEY_SPELLINGS)
            pairs = len(re.findall(rf"['\"](?:{tool_alt})['\"]\s*:", node))
            if pairs >= MIN_WORKED_SOLUTION_CALLS and re.search(
                rf"['\"](?:{arg_alt})['\"]\s*:", node
            ):
                found.append(
                    f"{path or '<root>'} (serialized: {pairs} tool-name keys alongside an "
                    f"arguments key)"
                )

    walk(payload, "")
    return found


def oracle_leakage(payload: object) -> list[str]:
    """Oracle-bearing manifest fields present anywhere in ``payload``, at any depth.

    For callers that hand a structure to something a solver or judge can read: a
    ``TaskData`` row, a B4 reranker's candidate view, a Layer 3 judge context. Recursive
    because a nested ``{"episode": {"rationale": ...}}`` leaks exactly as much as a
    top-level one, and flat checks are how a nested leak survives review.

    Returns the dotted paths at which oracle fields were found, so a non-empty result names
    the offending field rather than only its existence.
    """
    found: list[str] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                here = f"{path}.{key}" if path else str(key)
                # Content-aware, like the file scan: a present-but-empty field carries no
                # oracle. A field that is merely declared is not a leak.
                if str(key) in ORACLE_MARKERS and not _is_empty(value):
                    found.append(here)
                walk(value, here)
        elif isinstance(node, list | tuple):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]")
        elif isinstance(node, str):
            # Oracle prose smuggled into a free-text field. The dangerous case is not a key
            # called `rationale`, it is the sentence arriving inside something innocuous.
            for marker in ORACLE_MARKERS:
                if re.search(rf"\b{re.escape(marker)}\s*:", node):
                    found.append(f"{path} (prose: {marker!r})")

    walk(payload, "")
    return sorted(found)


def placement_findings(
    *,
    module_dir: Path,
    verifier_dir: Path,
    plans: Sequence[TaskPlan],
    task_specs: Sequence[object] = (),
) -> list[str]:
    """Every way withheld material is reachable from a solver-visible path.

    Args:
        module_dir: the importable module directory.
        verifier_dir: the withheld directory.
        plans: every task plan in the package.
        task_specs: emitted :class:`~nl2vf.contracts.TaskSpec` rows, checked for a withheld
            path declared in ``artifacts``. ``TaskData.artifacts`` is restored into the
            grading runtime, so a withheld path named there is withheld material handed to
            the grader's own box -- and under shared grading, to the solver's.
    """
    findings: list[str] = []
    verifier_dir = verifier_dir.resolve()
    roots = solver_visible_roots(module_dir=module_dir, plans=plans)

    for origin, root in roots.items():
        resolved = root.resolve()
        if resolved == verifier_dir or verifier_dir.is_relative_to(resolved):
            findings.append(
                f"solver-visible root {origin} ({resolved}) CONTAINS the withheld verifier "
                f"directory {verifier_dir}. Withheld material here is protected only by "
                f"placement -- there is no sandbox boundary around it, because "
                f"SUPPORTS_TASK_IMAGES is False -- so a visible root that contains it has "
                f"removed the only protection there is"
            )

    for origin, root in roots.items():
        for path in _iter_text_files(root):
            markers = _withheld_markers_in(path)
            if markers:
                findings.append(
                    f"solver-reachable file {path} (via {origin}) contains withheld content "
                    f"{sorted(markers)}. Caught by CONTENT, not by filename: renaming the "
                    f"file would defeat a name-based check and change nothing about the leak"
                )

    for spec in task_specs:
        artifacts = _artifacts_of(spec)
        for declared in artifacts:
            candidate = Path(str(declared))
            if "verifier" in candidate.parts or candidate.name.startswith("private_tests"):
                findings.append(
                    f"a task declares {declared!r} in TaskData.artifacts. Artifacts are "
                    f"restored into the grading runtime, so a withheld path named there is "
                    f"handed over by declaration -- invariant 3a"
                )
        leaked = oracle_leakage(spec)
        if leaked:
            findings.append(
                f"an emitted TaskSpec carries oracle-bearing field(s) {leaked} from the "
                f"Workload 1 episode manifest. These are the Layer 2 oracle in full, and "
                f"because SUPPORTS_TASK_IMAGES is False there is NO sandbox boundary behind "
                f"placement -- so this voids invariant 3 rather than weakening it. Only trace "
                f"ids, scenario, seed, pairing metadata, trace_class and agent_id may "
                f"propagate from that manifest"
            )

    # The solver-visible plans themselves, checked as data rather than as files: a plan dict
    # that carried `rationale` would leak through the MCP tool surface without ever touching
    # a path this function walks.
    for plan in plans:
        payload = plan.model_dump(mode="json")
        leaked = oracle_leakage(payload)
        if leaked:
            findings.append(
                f"the solver-visible plan for task {plan.task_id!r} carries oracle-bearing "
                f"field(s) {leaked}. A prose `rationale` handed to Variant B4's answer-blind "
                f"judge is not a signal to rerank on, it is the key: numbers would at least "
                f"need reasoning, a sentence needs nothing"
            )
        # By SHAPE, not by name: the field-name scan above only works while the planter keeps
        # the contract's key names, and a renamed key makes a transcribable solution
        # invisible to it.
        recipes = worked_solution_leakage(payload)
        if recipes:
            findings.append(
                f"the solver-visible plan for task {plan.task_id!r} carries a WORKED SOLUTION "
                f"at {recipes}. Detected by shape -- a list of {{tool, arguments}} calls -- so "
                f"renaming the field does not hide it. A task whose plan contains the recorded "
                f"call sequence is solvable by TRANSCRIPTION, which is not a weakened Gate 2B "
                f"result but a void one: every reward layer would be satisfied without the "
                f"agent reasoning about anything"
            )

    # And the solver-reachable FILES, same shape check. The emitted plan JSON is the obvious
    # carrier, but anything installed with the wheel is reachable.
    for origin, root in roots.items():
        for path in _iter_text_files(root):
            if path.suffix.lower() != ".json":
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            recipes = worked_solution_leakage(payload)
            if recipes:
                findings.append(
                    f"solver-reachable file {path} (via {origin}) contains a WORKED SOLUTION "
                    f"at {recipes}. Shape-based, so a neutral filename and a renamed field "
                    f"both fail to hide it"
                )
    return findings


def _artifacts_of(spec: object) -> Sequence[object]:
    if isinstance(spec, dict):
        value = spec.get("artifacts") or []
    else:
        value = getattr(spec, "artifacts", []) or []
    return list(value) if isinstance(value, list | tuple) else []
