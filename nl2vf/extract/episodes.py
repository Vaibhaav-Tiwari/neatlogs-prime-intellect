"""Recover a trace's episode provenance from its own spans (Workload 1).

Why this module exists
----------------------

To cluster incidents and to pair each one with matched healthy controls, extraction needs to
know three things about a trace: which scenario produced it, whether it is a chaos or a control
run, and -- for a chaos run -- *which* control it is paired with. None of that is available
from the triage tools for this workflow (Neatlogs has clustered no incidents for it), and
``workloads/ops_sql_agent/``'s episode manifests are a **test oracle, not an input**: the
extractor must work from Neatlogs alone or it is not measuring the production surface.

It turns out the workload records all three in the trace itself, in two independent places.
Both are read, the cheaper one first, and which one answered is recorded:

1. **A ``LOG`` span** named ``episode {episode_id} scenario={scenario} role={role}
   family={family}``, whose ``input_value`` is that template with the values substituted.
   Gives scenario, role and family. Present on 55/55 live traces.
2. **The ``WORKFLOW`` span's ``input_value``**, a JSON object ``{agent, episode_id,
   scenario}`` whose ``scenario`` value is a Python ``repr`` of the workload's ``Scenario``
   dataclass. Gives everything the log span gives **plus** ``pairs_with`` (the exact 1:1
   control pairing), ``intent`` and ``expected_failure``. Present on 55/55 live traces.

Source 2 is the only source of ``pairs_with``, so it is the one that makes control pairing
exact rather than heuristic. It is also a ``repr``, which is a brittle thing to parse -- so it
is parsed with narrow anchored regexes for named fields only, never ``eval``, every field is
independently optional, and the raw string is retained verbatim. If the ``repr`` format
changes, the fields that still match are still recovered, the rest degrade to ``None``, and
:attr:`EpisodeProvenance.parse_warnings` says so. A parse failure never costs us the trace.

For any workflow that does **not** carry these markers (Workload 2, or any third-party
workflow), :func:`parse_episode_provenance` returns ``None`` for every field and the caller
falls back to the generic path. Nothing here is required for a trace to be normalized.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "EPISODE_LOG_SPAN_NAME",
    "EpisodeProvenance",
    "EpisodeRole",
    "parse_episode_provenance",
]

EPISODE_LOG_SPAN_NAME = "episode {episode_id} scenario={scenario} role={role} family={family}"
"""The exact ``LOG`` span *name* the workload emits; its ``input_value`` is the filled form."""

_LOG_VALUE_RE = re.compile(
    r"^episode\s+(?P<episode_id>\S+)\s+scenario=(?P<scenario>\S+)\s+"
    r"role=(?P<role>\S+)\s+family=(?P<family>\S+)\s*$"
)

# Anchored on the dataclass name so a substring elsewhere in the payload cannot match.
_SCENARIO_NAME_RE = re.compile(r"Scenario\(name='(?P<scenario>[^']*)'")
_ROLE_RE = re.compile(r"role=<Role\.(?P<role_const>[A-Z_]+): '(?P<role>[^']*)'>")
_FAMILY_RE = re.compile(r"family=<Family\.(?P<family_const>[A-Z_]+): '(?P<family>[^']*)'>")
_PAIRS_WITH_RE = re.compile(r"pairs_with=(?:'(?P<pairs_with>[^']*)'|(?P<none>None))")
# `intent` and `expected_failure` are repr'd with either quote style and may contain escaped
# quotes; capture lazily up to the next field keyword rather than trying to model escaping.
_INTENT_RE = re.compile(r"intent=(?P<q>[\"'])(?P<intent>.*?)(?<!\\)(?P=q),\s+focus=", re.DOTALL)
_EXPECTED_FAILURE_RE = re.compile(
    r"expected_failure=(?P<q>[\"'])(?P<expected_failure>.*?)(?<!\\)(?P=q)(?:,\s+now=|\))",
    re.DOTALL,
)
_ORDER_TYPE_RE = re.compile(r"order_type='(?P<order_type>[^']*)'")
_REGION_RE = re.compile(r"region='(?P<region>[^']*)'")
_ORDER_STATUS_RE = re.compile(r"status='(?P<order_status>[^']*)'")
_ORDER_ID_RE = re.compile(r"FocusOrderSpec\(order_id='(?P<order_id>[^']*)'")
_TOTAL_CENTS_RE = re.compile(r"total_cents=(?P<total_cents>\d+)")


class EpisodeRole(str):
    """The two arms of a paired episode, as the workload spells them."""

    CHAOS = "chaos"
    CONTROL = "control"


@dataclass(slots=True)
class EpisodeProvenance:
    """What a trace says about the episode that produced it.

    Every field is independently optional: this is parsed from instrumentation that may change
    shape, and a half-recovered provenance is strictly more useful than none.
    """

    episode_id: str | None = None
    scenario: str | None = None
    role: str | None = None
    family: str | None = None
    pairs_with: str | None = None
    """The scenario name this one is paired 1:1 with. Only source 2 provides it."""
    intent: str | None = None
    expected_failure: str | None = None
    """The failure mode the chaos scenario is designed to elicit -- the incident brief."""
    order_id: str | None = None
    order_type: str | None = None
    region: str | None = None
    order_status: str | None = None
    total_cents: int | None = None
    seed: str | None = None
    agent_id: str | None = None
    """The model that ran the episode, recovered from the trace's LLM span name(s).

    ``neatlogs.wrap`` names an LLM span after the model, so a trace carries its own agent
    identity even with no manifest. Only set when the trace used exactly ONE model: a mixed
    trace has no single agent, and ``TraceClass`` is relative to a named agent, so guessing
    which of several produced the episode would be worse than leaving it unset.
    """
    sources: list[str] = field(default_factory=list)
    """Which sources contributed, in the order they were consulted."""
    parse_warnings: list[str] = field(default_factory=list)
    raw_scenario_repr: str | None = None
    """The ``Scenario(...)`` string verbatim, so nothing is lost to a partial parse."""

    @property
    def is_chaos(self) -> bool:
        return self.role == EpisodeRole.CHAOS

    @property
    def is_control(self) -> bool:
        return self.role == EpisodeRole.CONTROL

    @property
    def is_empty(self) -> bool:
        """``True`` when no source identified the episode at all."""
        return self.scenario is None and self.role is None and self.episode_id is None

    def world_shape(self) -> dict[str, object]:
        """The observable world fields a control must match. See ``controls.py``."""
        return {
            "family": self.family,
            "order_type": self.order_type,
            "region": self.region,
            "order_status": self.order_status,
        }


def _iter_spans(payload: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    spans = payload.get("spans")
    if not isinstance(spans, list):
        return ()
    return [s for s in spans if isinstance(s, Mapping)]


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _from_log_spans(
    spans: Sequence[Mapping[str, object]], prov: EpisodeProvenance
) -> bool:
    """Source 1: the ``scenario=... role=... family=...`` log span."""
    for span in spans:
        name = _text(span.get("name"))
        if "scenario=" not in name or "role=" not in name:
            continue
        match = _LOG_VALUE_RE.match(_text(span.get("input_value")).strip())
        if match is None:
            continue
        prov.episode_id = match.group("episode_id")
        prov.scenario = match.group("scenario")
        prov.role = match.group("role")
        prov.family = match.group("family")
        return True
    return False


def _from_workflow_span(
    spans: Sequence[Mapping[str, object]], prov: EpisodeProvenance
) -> bool:
    """Source 2: the ``Scenario(...)`` repr inside the WORKFLOW span's ``input_value``."""
    blob: str | None = None
    for span in spans:
        raw = _text(span.get("input_value"))
        if "Scenario(name=" not in raw:
            continue
        # Prefer the JSON-object form so `episode_id` comes from a parsed field, but fall back
        # to scraping the raw string: the repr is useful even if the envelope changed.
        try:
            envelope = json.loads(raw)
        except json.JSONDecodeError:
            envelope = None
        if isinstance(envelope, Mapping):
            candidate = envelope.get("scenario")
            if isinstance(candidate, str) and "Scenario(name=" in candidate:
                blob = candidate
                episode_id = envelope.get("episode_id")
                if isinstance(episode_id, str) and episode_id:
                    prov.episode_id = prov.episode_id or episode_id
        if blob is None:
            blob = raw
        break
    if blob is None:
        return False

    prov.raw_scenario_repr = blob
    found_any = False
    for pattern, fields in (
        (_SCENARIO_NAME_RE, ("scenario",)),
        (_ROLE_RE, ("role",)),
        (_FAMILY_RE, ("family",)),
        (_PAIRS_WITH_RE, ("pairs_with",)),
        (_INTENT_RE, ("intent",)),
        (_EXPECTED_FAILURE_RE, ("expected_failure",)),
        (_ORDER_ID_RE, ("order_id",)),
        (_ORDER_TYPE_RE, ("order_type",)),
        (_REGION_RE, ("region",)),
        (_ORDER_STATUS_RE, ("order_status",)),
    ):
        match = pattern.search(blob)
        if match is None:
            prov.parse_warnings.append(f"scenario repr: no match for {'/'.join(fields)}")
            continue
        found_any = True
        for name in fields:
            value = match.groupdict().get(name)
            if value is None:
                continue
            # Undo the repr's escaping of embedded quotes; leave everything else verbatim.
            cleaned = value.replace("\\'", "'").replace('\\"', '"')
            if getattr(prov, name) in (None, ""):
                setattr(prov, name, cleaned)
    total = _TOTAL_CENTS_RE.search(blob)
    if total is not None:
        try:
            prov.total_cents = int(total.group("total_cents"))
        except ValueError:  # pragma: no cover - regex guarantees digits
            pass
    return found_any


def parse_episode_provenance(payload: Mapping[str, object]) -> EpisodeProvenance:
    """Recover episode provenance from a merged ``get_trace_context`` payload.

    Consults both sources and merges them, preferring the first value found for each field. The
    log span is read first because it is cheap and exact; the workflow span is read second
    because it is the only source of ``pairs_with``, ``intent`` and ``expected_failure``.

    Never raises: an unparseable trace yields an :class:`EpisodeProvenance` whose
    :attr:`~EpisodeProvenance.is_empty` is ``True``, which the caller handles explicitly.
    """
    prov = EpisodeProvenance()
    spans = _iter_spans(payload)
    models = sorted(
        {
            str(span.get("name"))
            for span in spans
            if (str(span.get("type") or "")).lower() == "llm" and span.get("name")
        }
    )
    if len(models) == 1:
        prov.agent_id = models[0]
    if _from_log_spans(spans, prov):
        prov.sources.append("log_span")
    if _from_workflow_span(spans, prov):
        prov.sources.append("workflow_span_scenario_repr")
    if prov.episode_id:
        # Episode ids are `<workload>:<scenario>:<seed>`; the seed is the only part not
        # already recovered, and it is what makes two runs of one scenario distinguishable.
        parts = prov.episode_id.split(":")
        if len(parts) >= 3:
            prov.seed = parts[-1]
    if prov.role is not None:
        prov.role = prov.role.strip().lower()
    return prov
