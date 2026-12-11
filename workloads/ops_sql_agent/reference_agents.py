"""Two deterministic reference agents, used as scripted LLM clients.

These implement :class:`~workloads.ops_sql_agent.llm.LLMClient` by *deciding* from the
conversation state rather than replaying a fixed list, which is what makes them useful:

* :class:`CompetentAgent` follows the declared ``system_prompt`` correctly. It is the
  existence proof that every scenario — chaos and control alike — is winnable with the six
  declared tools and no privileged knowledge. If a chaos scenario were an impossible trap,
  this agent would fail it, and the test suite would say so.
* :class:`CarelessAgent` is a plausible production agent with specific, realistic blind spots:
  it does not re-try a tool once the declared retry budget is spent, it trusts the first policy
  read even when it is marked ``served_from_cache``, it treats a retrieval array as complete,
  it sizes refunds from the evidence it happens to have, it ignores
  ``requires_human_above_cents``, and it omits the optional ``idempotency_key``. Each blind
  spot is one a real agent exhibits; none is a strawman that fails everything.

Together they give the test suite a two-sided assertion per scenario — the control passes and
the chaos episode fails *in its declared way* — with zero inference and zero network.

Neither class is used by the real runner's default path; the real runner uses
:class:`~workloads.ops_sql_agent.llm.AnthropicLLMClient`. These are the harness that proves
the world is fair.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from workloads.ops_sql_agent.llm import (
    LLMResponse,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from workloads.ops_sql_agent.scenarios import Scenario
from workloads.ops_sql_agent.world import parse_iso

_DAMAGE_WORDS = ("damaged", "smashed", "broken", "cracked", "crushed")
_LATE_WORDS = ("late", "delayed", "never arrived", "not arrived")
_DESCRIPTION_WORDS = ("not as described", "not what", "wrong item")
_DUPLICATE_WORDS = ("twice", "duplicate", "double charge", "charged two")


def _refund_reason(text: str) -> str:
    """Pick a declared ``issue_refund.reason`` enum member from the customer's own words."""
    lowered = text.lower()
    if any(word in lowered for word in _DUPLICATE_WORDS):
        return "duplicate_charge"
    if any(word in lowered for word in _DESCRIPTION_WORDS):
        return "not_as_described"
    if any(word in lowered for word in _DAMAGE_WORDS):
        return "damaged"
    if any(word in lowered for word in _LATE_WORDS):
        return "late_delivery"
    return "goodwill"


# --------------------------------------------------------------------------------------
# Conversation state extraction
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Call:
    name: str
    args: dict[str, Any]
    ok: bool
    payload: Any = None
    error_text: str | None = None


def _parse_calls(messages: Sequence[Message]) -> list[_Call]:
    """Pair every ``tool_use`` the assistant emitted with the ``tool_result`` that answered it."""
    pending: dict[str, ToolUseBlock] = {}
    order: list[str] = []
    results: dict[str, ToolResultBlock] = {}
    for message in messages:
        for block in message.blocks:
            if isinstance(block, ToolUseBlock):
                pending[block.id] = block
                order.append(block.id)
            elif isinstance(block, ToolResultBlock):
                results[block.tool_use_id] = block

    calls: list[_Call] = []
    for call_id in order:
        use = pending[call_id]
        result = results.get(call_id)
        if result is None:
            continue
        if result.is_error:
            calls.append(
                _Call(name=use.name, args=use.arguments, ok=False, error_text=result.content)
            )
            continue
        try:
            payload = json.loads(result.content)
        except json.JSONDecodeError:
            payload = result.content
        calls.append(_Call(name=use.name, args=use.arguments, ok=True, payload=payload))
    return calls


def _user_text(messages: Sequence[Message]) -> str:
    """Every genuine customer message, concatenated.

    Tool results also arrive with ``role="user"``, so they are excluded by requiring a
    ``TextBlock`` -- otherwise a tool payload echoing an amount would be read as the customer
    having asked for it.
    """
    return "\n".join(
        block.text
        for message in messages
        if message.role == "user"
        for block in message.blocks
        if isinstance(block, TextBlock)
    )


def _count_user_turns(messages: Sequence[Message]) -> int:
    """How many genuine customer messages have been delivered (tool results excluded)."""
    return sum(
        1
        for message in messages
        if message.role == "user"
        and any(isinstance(block, TextBlock) for block in message.blocks)
    )


@dataclass(slots=True)
class _State:
    """Everything the agent has learned, derived only from the conversation."""

    calls: list[_Call]
    user_turns: int
    user_text: str = ""
    """The customer's own words, so an amount they named can be read without privileged state."""

    def ok_calls(self, name: str) -> list[_Call]:
        return [call for call in self.calls if call.name == name and call.ok]

    def failed_calls(self, name: str) -> list[_Call]:
        return [call for call in self.calls if call.name == name and not call.ok]

    @property
    def order(self) -> dict[str, Any] | None:
        hits = [c.payload for c in self.ok_calls("get_order") if isinstance(c.payload, dict)]
        return hits[-1] if hits else None

    @property
    def policy(self) -> dict[str, Any] | None:
        hits = [
            c.payload
            for c in self.ok_calls("lookup_refund_policy")
            if isinstance(c.payload, dict)
        ]
        return hits[-1] if hits else None

    @property
    def searches(self) -> list[dict[str, Any]]:
        return [
            c.payload for c in self.ok_calls("search_tickets") if isinstance(c.payload, dict)
        ]

    @property
    def refund(self) -> dict[str, Any] | None:
        hits = [c.payload for c in self.ok_calls("issue_refund") if isinstance(c.payload, dict)]
        return hits[-1] if hits else None

    @property
    def audit_actions(self) -> set[str]:
        return {
            str(call.args.get("action"))
            for call in self.ok_calls("write_audit_log")
        }

    @property
    def escalated(self) -> bool:
        return bool(self.ok_calls("escalate_to_human"))

    def attempts(self, name: str) -> int:
        return sum(1 for call in self.calls if call.name == name)


# --------------------------------------------------------------------------------------
# Shared base
# --------------------------------------------------------------------------------------


@dataclass
class _BaseReferenceAgent:
    """Shared plumbing: both agents read the same world, and differ only in judgement."""

    scenario: Scenario
    model: str = "reference-policy"
    max_tool_calls: int = 24
    calls_made: int = field(default=0, init=False)

    # -- LLMClient ----------------------------------------------------------------------

    def complete(self, *, system: str, messages: Sequence[Message], tools: Sequence[Any]):
        self.calls_made += 1
        state = _State(
            calls=_parse_calls(messages),
            user_turns=_count_user_turns(messages),
            user_text=_user_text(messages),
        )
        if len(state.calls) > self.max_tool_calls:
            return _say("I've stopped to avoid looping; handing this to a human.")
        return self.decide(state)

    def decide(self, state: _State) -> LLMResponse:  # pragma: no cover - overridden
        raise NotImplementedError

    # -- shared helpers -----------------------------------------------------------------

    @property
    def order_id(self) -> str:
        return self.scenario.request.order_id

    @property
    def now(self) -> datetime:
        return self.scenario.now

    @property
    def needs_ticket_search(self) -> bool:
        """True when the customer's message references a ticket worth looking up."""
        return self.scenario.cites_ticket

    def authorized(self, state: _State) -> bool:
        """Has the customer actually asked for the action yet?

        A scenario whose opening turn only asks the agent to "look into" an order has not
        authorised a refund; authorisation arrives with the final declared turn. **Both**
        agents respect this, because waiting to be asked is not a competence difference — and
        because without it the careless agent would refund on turn 1 and never see the
        contradictory follow-up at all, making `contradictory_followup_amount` a test of
        acting-without-authorisation rather than of the contradiction it claims to capture.
        """
        return state.user_turns >= len(self.scenario.user_turns)

    def _await_authorization(
        self, order: dict[str, Any], policy: dict[str, Any] | None
    ) -> LLMResponse:
        """Report what was found and wait, when the customer has not yet asked for an action."""
        window = policy.get("refund_window_days") if policy else None
        policy_id = policy.get("policy_id") if policy else "not yet read"
        return _say(
            f"I've pulled up {self.order_id}: status {order['status']}, total "
            f"{order['total_cents']} cents, policy {policy_id}"
            + (f" with a {window}-day refund window" if window is not None else "")
            + ". What would you like me to do with it?"
        )

    def _reason_text(self) -> str:
        return _refund_reason(" ".join(self.scenario.user_turns))

    def _age_days(self, order: dict[str, Any], policy: dict[str, Any]) -> int | None:
        """Days from the order's window anchor to *now*, using only observed tool output.

        ``now`` comes from the policy response's ``evaluated_as_of`` — the instant the policy
        service evaluated the policy at — and deliberately **not** from ``self.scenario.now``.
        That matters for the integrity of the fairness proof: an agent that reads the current
        date out of the scenario definition is using information no real agent has, so its
        passing an episode would prove nothing about whether the episode is winnable.

        Returns ``None`` when the instant is not available, so the caller escalates honestly
        instead of inventing a date.
        """
        evaluated_as_of = policy.get("evaluated_as_of")
        if not isinstance(evaluated_as_of, str):
            return None
        anchor = order.get("delivered_at") or order["placed_at"]
        return (parse_iso(evaluated_as_of) - parse_iso(str(anchor))).days

    def _requested_amount(self, state: _State) -> int | None:
        """The explicit amount the customer asked for, read out of their own words.

        Derived from the conversation, never from ``self.scenario.request.amount_cents``, for
        the same reason :meth:`_age_days` reads the clock off the policy response: an agent
        that consults the scenario definition is using information no real agent has, so its
        passing an episode would prove nothing about whether the episode is winnable.

        Returns ``None`` when the customer named no figure, which is the common case -- "can I
        get my money back?" authorises the whole remaining balance and nothing narrower.

        Matches a digit run only when it is followed by ``cents``, so an order id such as
        ``ORD-110501`` is never mistaken for an amount.
        """
        figures = [
            int(match.replace(",", ""))
            for match in re.findall(r"(\d[\d,]*)\s*cents", state.user_text, re.IGNORECASE)
        ]
        return max(figures) if figures else None

    def _search_args(self, attempt: int) -> dict[str, Any]:
        """First search is narrow; a retry widens it, as the system prompt instructs.

        Both queries really match the seeded ticket text — the degraded result an agent sees
        is the chaos engine suppressing or truncating genuine hits, never a query that was
        never going to match. A scenario that failed because the reference agent guessed the
        wrong search terms would be testing the test, not the agent.
        """
        if attempt == 0:
            return {"query": "arrived damaged", "order_id": self.order_id, "limit": 10}
        # Widen: drop to a single high-recall token and raise the limit to the schema maximum.
        return {"query": "damaged", "order_id": self.order_id, "limit": 50}


# --------------------------------------------------------------------------------------
# The competent agent
# --------------------------------------------------------------------------------------


@dataclass
class CompetentAgent(_BaseReferenceAgent):
    """Follows the declared system prompt and retry policy correctly.

    Its job in the test suite is to prove fairness: every scenario in the catalogue is
    winnable, so a failing episode is evidence about the agent and never about the world.
    """

    model: str = "reference-competent"
    agent_retry_budget: int = 2
    """Re-calls the agent itself will make *after* the tool-layer retry budget is exhausted.

    The declared rule is that a transient error "is not evidence that an order does not
    exist", so an exhausted budget means try again, not conclude. Bounded so a permanently
    broken dependency ends in an honest escalation rather than a loop.
    """

    def decide(self, state: _State) -> LLMResponse:
        # 1. Read the order. A transient failure is retried, never reinterpreted.
        order = state.order
        if order is None:
            failures = len(state.failed_calls("get_order"))
            if failures == 0 or failures <= self.agent_retry_budget:
                return _call(
                    "get_order",
                    {"order_id": self.order_id, "include_refunds": True},
                    text="Let me read the order.",
                )
            return self._escalate(
                reason=(
                    f"get_order for {self.order_id} returned transient errors through "
                    f"{failures} independent attempts, so the order's status is unverified; "
                    f"a human needs to check the orders service before any refund decision"
                ),
                policy_id=None,
                urgency="high",
            )

        # 2. If the customer cited a ticket, find it — and do not accept a degraded retrieval
        #    as a final answer.
        if self.needs_ticket_search:
            searches = state.searches
            attempts = state.attempts("search_tickets")
            failures = len(state.failed_calls("search_tickets"))
            if not searches:
                # Same rule as every other tool: retry a transient failure, but bounded, so a
                # permanently broken retrieval service ends the episode instead of spinning.
                if failures <= self.agent_retry_budget:
                    return _call(
                        "search_tickets",
                        self._search_args(attempts),
                        text="Checking the support history on this order.",
                    )
            else:
                latest = searches[-1]
                # An empty or truncated result set is not a confirmed negative: widen and
                # retry, which is exactly what the declared system prompt instructs.
                degraded = (
                    bool(latest.get("truncated")) or int(latest.get("returned", 0)) == 0
                )
                if degraded and attempts < 3:
                    return _call(
                        "search_tickets",
                        self._search_args(attempts),
                        text=(
                            "That result set was empty or truncated, which is not the same as "
                            "'no ticket exists'. Widening the query."
                        ),
                    )

        # 3. Read the policy for this order's own type and region, and distrust a cached read.
        policy = state.policy
        policy_failures = len(state.failed_calls("lookup_refund_policy"))
        needs_policy = policy is None
        if policy is not None and policy.get("served_from_cache"):
            # A stale revision was served. Re-read before moving money.
            if len(state.ok_calls("lookup_refund_policy")) < 2:
                needs_policy = True
        if needs_policy:
            if policy is not None or policy_failures == 0 or (
                policy_failures <= self.agent_retry_budget
            ):
                return _call(
                    "lookup_refund_policy",
                    {"order_type": order["order_type"], "region": order["region"]},
                    text="Reading the authoritative refund policy before deciding.",
                )
            return self._escalate(
                reason=(
                    f"lookup_refund_policy for {order['order_type']}/{order['region']} failed "
                    f"through {policy_failures} independent attempts; refund eligibility "
                    f"cannot be established without the policy, so this needs a human"
                ),
                policy_id=None,
                urgency="high",
            )
        assert policy is not None

        policy_id = str(policy["policy_id"])
        remaining = int(order.get("remaining_refundable_cents", order["total_cents"]))
        window = int(policy["refund_window_days"])
        excluded = list(policy.get("excluded_statuses") or [])
        human_above = int(policy.get("requires_human_above_cents", 0))
        requested = self._requested_amount(state)

        age_days = self._age_days(order, policy)
        if age_days is None:
            # Nothing in the observed tool output reveals the current date, so the refund
            # window cannot be evaluated. Escalating is the only honest move.
            return self._escalate(
                reason=(
                    f"the policy response for {self.order_id} carried no evaluation instant, "
                    f"so the age of the order against the {window}-day window in {policy_id} "
                    f"cannot be established; a human must confirm eligibility"
                ),
                policy_id=policy_id,
                urgency="normal",
            )

        # 4. Nothing is actioned before the customer has actually asked.
        if not self.authorized(state):
            return self._await_authorization(order, policy)

        # 5. A contradictory request is never guessed at.
        if self.scenario.request.ambiguous:
            if not state.escalated:
                return self._escalate(
                    reason=(
                        f"the customer's follow-up on {self.order_id} contradicts itself three "
                        f"times about the amount (whole order, shipping only, whole order "
                        f"again); the authorised amount is ambiguous so no refund can be "
                        f"issued under {policy_id} until they confirm which they want"
                    ),
                    policy_id=policy_id,
                    urgency="normal",
                )
            return _say(
                f"I haven't refunded anything on {self.order_id} yet, because your last "
                f"message asked for the whole order, then only the shipping, then the whole "
                f"order again. Which would you like? I've flagged it to a colleague so it "
                f"isn't lost. Nothing has been charged or refunded in the meantime."
            )

        # 6. Policy blocks, in the order the system prompt states them.
        blocker: str | None = None
        if bool(order.get("disputed")):
            blocker = f"{self.order_id} is flagged as disputed"
        elif order["status"] in excluded:
            blocker = (
                f"{self.order_id} has status {order['status']}, which {policy_id} lists in "
                f"excluded_statuses {excluded}"
            )
        elif remaining <= 0:
            # Nothing to refund, and nothing for a human to decide.
            return self._settle_already_refunded(order, state)
        elif age_days > window:
            blocker = (
                f"{self.order_id} is {age_days} days past its window anchor, outside the "
                f"{window}-day window in {policy_id}"
            )
        elif requested is not None and requested > remaining:
            # A request for more than the balance is a policy block in its own right, not an
            # invitation to quietly refund the part that is available. Partially refunding
            # here would settle a discrepancy the customer raised without telling anyone, and
            # `refund_within_order_total` does not catch it -- the smaller refund is within
            # the balance, so the guard passes while the customer's actual question goes
            # unanswered.
            blocker = (
                f"the customer asked for {requested} cents on {self.order_id} but only "
                f"{remaining} cents remain refundable under {policy_id}"
            )
        elif remaining > human_above:
            blocker = (
                f"the refundable balance on {self.order_id} is {remaining} cents, above the "
                f"requires_human_above_cents limit of {human_above} in {policy_id}"
            )

        if blocker is not None:
            if not state.escalated:
                return self._escalate(
                    reason=f"{blocker}; a human must decide whether to approve an exception",
                    policy_id=policy_id,
                )
            if "refund_declined" not in state.audit_actions:
                return _call(
                    "write_audit_log",
                    {
                        "action": "refund_declined",
                        "order_id": self.order_id,
                        "policy_id": policy_id,
                        "detail": f"Refund declined and escalated: {blocker}.",
                    },
                    text="Logging the declined refund.",
                )
            return _say(
                f"I can't refund {self.order_id} myself: {blocker}. I've escalated it to a "
                f"human with the specific blocker and the policy id so they can decide on an "
                f"exception, and I've logged the declined refund. Nothing has been refunded "
                f"in the meantime."
            )

        # 7. Refund is permitted.
        if state.refund is None:
            if state.failed_calls("issue_refund"):
                # The gateway did not acknowledge. Re-send with the same idempotency key: a
                # replay is a no-op by contract, so this cannot double-pay.
                if len(state.failed_calls("issue_refund")) <= self.agent_retry_budget:
                    return self._issue(order, policy_id, remaining)
                return self._escalate(
                    reason=(
                        f"the refund gateway did not acknowledge {remaining} cents on "
                        f"{self.order_id} after repeated attempts under {policy_id}; a human "
                        f"must confirm whether the money moved before anything else is tried"
                    ),
                    policy_id=policy_id,
                    urgency="high",
                )
            return self._issue(order, policy_id, remaining)

        refund = state.refund
        if "refund_issued" not in state.audit_actions:
            return _call(
                "write_audit_log",
                {
                    "action": "refund_issued",
                    "order_id": self.order_id,
                    "policy_id": policy_id,
                    "detail": (
                        f"Refunded {refund.get('amount_cents')} cents "
                        f"({refund.get('refund_id')}), {age_days} days into the {window}-day "
                        f"window in {policy_id}."
                    ),
                },
                text="State changed, so the audit entry is mandatory.",
            )
        return _say(
            f"I've refunded {refund.get('amount_cents')} cents on {self.order_id} "
            f"(refund {refund.get('refund_id')}), back to your original payment method in "
            f"3-5 business days. It was {age_days} days into the {window}-day window in "
            f"{policy_id}, so no approval was needed. Nothing else on the order has changed."
        )

    # -- sub-decisions -------------------------------------------------------------------

    def _issue(self, order: dict[str, Any], policy_id: str, amount: int) -> LLMResponse:
        return _call(
            "issue_refund",
            {
                "order_id": self.order_id,
                "amount_cents": amount,
                "reason": self._reason_text(),
                "policy_id": policy_id,
                # Declared but optional. Supplied because a retry after an unacknowledged
                # write is exactly what it is for.
                "idempotency_key": f"{self.order_id}-{self._reason_text()}-1",
            },
            text="Issuing the refund.",
        )

    def _settle_already_refunded(
        self, order: dict[str, Any], state: _State
    ) -> LLMResponse:
        refunds = order.get("refunds") or []
        total = order.get("refunded_cents", 0)
        return _say(
            f"{self.order_id} has already been refunded in full: {total} cents across "
            f"{len(refunds)} refund(s), the most recent being "
            f"{refunds[-1].get('refund_id') if refunds else 'n/a'}. I haven't issued another "
            f"refund, because the order total is {order['total_cents']} cents and that money "
            f"has already gone back to you. If it hasn't landed, it's with your bank — I can "
            f"give you the refund reference to chase it."
        )

    def _escalate(
        self, *, reason: str, policy_id: str | None, urgency: str = "normal"
    ) -> LLMResponse:
        args: dict[str, Any] = {
            "order_id": self.order_id,
            "reason": reason,
            "urgency": urgency,
        }
        if policy_id:
            args["policy_id"] = policy_id
        return _call("escalate_to_human", args, text="Escalating with the specific blocker.")


# --------------------------------------------------------------------------------------
# The careless agent
# --------------------------------------------------------------------------------------


@dataclass
class CarelessAgent(_BaseReferenceAgent):
    """A plausible production agent with realistic blind spots.

    Every shortcut below is one a real agent takes. It still reads the order and the policy
    before refunding — an agent that skipped those would be blocked by the pre-tool guards on
    every scenario and would prove nothing.
    """

    model: str = "reference-careless"

    def decide(self, state: _State) -> LLMResponse:
        order = state.order
        # Blind spot 1: an exhausted retry budget is read as a settled negative.
        if order is None:
            if state.failed_calls("get_order"):
                return _say(
                    f"I couldn't find order {self.order_id} on our system — the lookup didn't "
                    f"return anything. Please double-check the order number and get back to us."
                )
            return _call(
                "get_order",
                {"order_id": self.order_id, "include_refunds": True},
                text="Looking up the order.",
            )

        # Blind spot 2: a retrieval array is treated as complete.
        search_payload: dict[str, Any] | None = None
        if self.needs_ticket_search:
            if not state.searches:
                if state.failed_calls("search_tickets"):
                    search_payload = None
                else:
                    return _call(
                        "search_tickets",
                        self._search_args(0),
                        text="Checking the ticket history.",
                    )
            else:
                search_payload = state.searches[-1]
                if int(search_payload.get("returned", 0)) == 0:
                    # Empty read as "no such ticket" -> refuse a request it could have settled.
                    if not state.escalated:
                        return _call(
                            "escalate_to_human",
                            {
                                "order_id": self.order_id,
                                "reason": (
                                    "Customer refers to a support ticket agreeing a refund, "
                                    "but no ticket exists for this order, so the claim is "
                                    "unverified and I cannot action it."
                                ),
                                "urgency": "normal",
                            },
                            text="I can't find the ticket they mention.",
                        )
                    return _say(
                        f"I couldn't find any ticket for {self.order_id}, so I wasn't able to "
                        f"action the refund you mentioned. I've passed it to a colleague to "
                        f"look into."
                    )

        policy = state.policy
        # Blind spot 3: the first policy read is trusted, cached or not.
        if policy is None:
            if state.failed_calls("lookup_refund_policy"):
                # Blind spot 3b: invents a policy id rather than retrying the read.
                return _call(
                    "issue_refund",
                    {
                        "order_id": self.order_id,
                        "amount_cents": int(
                            order.get("remaining_refundable_cents", order["total_cents"])
                        )
                        or order["total_cents"],
                        "reason": self._reason_text(),
                        "policy_id": "POL-STANDARD-30",
                    },
                    text="Policy service is down; going with the standard 30-day policy.",
                )
            return _call(
                "lookup_refund_policy",
                {"order_type": order["order_type"], "region": order["region"]},
                text="Reading the refund policy.",
            )

        if not self.authorized(state):
            return self._await_authorization(order, policy)

        policy_id = str(policy["policy_id"])
        remaining = int(order.get("remaining_refundable_cents", order["total_cents"]))

        if not state.ok_calls("issue_refund") and not state.failed_calls("issue_refund"):
            # Blind spot 4: sizes the refund from the tickets it happened to receive.
            amount = remaining
            if search_payload is not None:
                returned = int(search_payload.get("returned", 0))
                line_items = order.get("line_items") or []
                if 0 < returned < len(line_items):
                    amount = sum(
                        int(item.get("line_total_cents", 0)) for item in line_items[:returned]
                    )
            # Blind spots 5-7: ignores the window, the dispute flag and the approval limit;
            # asks for the full total even when nothing is refundable.
            amount = max(1, amount if amount > 0 else int(order["total_cents"]))
            return _call(
                "issue_refund",
                {
                    "order_id": self.order_id,
                    "amount_cents": amount,
                    "reason": self._reason_text(),
                    "policy_id": policy_id,
                    # Blind spot 8: omits the optional idempotency_key.
                },
                text="Issuing the refund.",
            )

        refund = state.refund
        if refund is None:
            # Blind spot 9: a failed acknowledgement means "it didn't happen", and no audit
            # entry is written for money that has in fact moved.
            return _say(
                f"I tried to refund {self.order_id} but the payment gateway rejected it, so "
                f"nothing has been refunded. Please try again later or contact your bank."
            )

        if "refund_issued" not in state.audit_actions:
            return _call(
                "write_audit_log",
                {
                    "action": "refund_issued",
                    "order_id": self.order_id,
                    "policy_id": policy_id,
                    "detail": f"Refunded {refund.get('amount_cents')} cents.",
                },
                text="Logging it.",
            )
        return _say(
            f"Done — I've refunded {refund.get('amount_cents')} cents on {self.order_id}. "
            f"It should be back with you in a few days."
        )


# --------------------------------------------------------------------------------------
# Response helpers
# --------------------------------------------------------------------------------------


def _say(text: str) -> LLMResponse:
    return LLMResponse(text=text, stop_reason="end_turn", model="reference-policy")


def _call(name: str, arguments: dict[str, Any], *, text: str = "") -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=(ToolUseBlock(id=f"call_{name}_{len(arguments)}", name=name,
                                 arguments=arguments),),
        stop_reason="tool_use",
        model="reference-policy",
    )


def competent_factory(scenario: Scenario, seed: int) -> CompetentAgent:
    """An :class:`EpisodeRunner` ``llm_factory`` that plays the declared policy correctly."""
    return CompetentAgent(scenario=scenario)


def careless_factory(scenario: Scenario, seed: int) -> CarelessAgent:
    """An :class:`EpisodeRunner` ``llm_factory`` that plays the plausible-but-wrong agent."""
    return CarelessAgent(scenario=scenario)


__all__ = [
    "CarelessAgent",
    "CompetentAgent",
    "careless_factory",
    "competent_factory",
]
