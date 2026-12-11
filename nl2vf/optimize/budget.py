"""Spend ceiling enforcement: stop *before* the limit, not after.

The project owner's constraint is a hard one: **~$2 per run without checking first, and stop
and report BEFORE exceeding it, not after.** A budget that is checked after the call has
already been billed is an accounting record, not a ceiling, so :meth:`Budget.reserve` is
called with an estimate *before* each billable call and raises
:class:`BudgetExceeded` if that call could cross the line.

Two further defaults, both chosen so that the expensive mistake takes an explicit act:

* **Live inference is opt-in.** A :class:`Budget` with ``ceiling_usd=0`` -- the default --
  admits only free work. A backend that would bill asks :meth:`Budget.require_paid`, which
  explains what to pass rather than silently running up a bill.
* **The estimate is pessimistic.** :func:`estimate_message_cost` prices every input token at
  the uncached rate and assumes ``max_tokens`` output, because an optimistic estimate that
  undershoots is how a ceiling gets crossed by the call that was supposed to fit under it.

Pricing is Claude Haiku 4.5's published rate -- $1.00 / MTok input, $5.00 / MTok output -- and
the three input categories bill differently: cache *writes* at ~1.25x the base input rate and
cache *reads* at ~0.1x. ``nl2vf.contracts.TokenUsage`` records all three separately because
cache tokens are **additional to** ``prompt_tokens``, not included in it, and a measured
Workload 2 run performed 6.8M cache reads -- a cost axis that ignored them would omit the
dominant token category outright.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nl2vf.contracts import TokenUsage

__all__ = [
    "Budget",
    "BudgetExceeded",
    "DEFAULT_RUN_CEILING_USD",
    "ModelPricing",
    "PRICING",
    "actual_cost",
    "estimate_message_cost",
    "pricing_for",
]

DEFAULT_RUN_CEILING_USD = 2.0
"""The owner's per-run ceiling. Not a default that silently applies: see :class:`Budget`."""


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD per million tokens, by billing category."""

    input_per_mtok: float
    output_per_mtok: float
    cache_write_multiplier: float = 1.25
    cache_read_multiplier: float = 0.1

    def cost(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> float:
        per_input = self.input_per_mtok / 1_000_000.0
        per_output = self.output_per_mtok / 1_000_000.0
        return (
            input_tokens * per_input
            + cache_write_tokens * per_input * self.cache_write_multiplier
            + cache_read_tokens * per_input * self.cache_read_multiplier
            + output_tokens * per_output
        )


PRICING: dict[str, ModelPricing] = {
    # SPEC.md §9.17: current-generation ids are 429-throttled on this relay, so Haiku 4.5 is
    # the model every arm actually runs on. Rate from the bundled claude-api reference.
    "claude-haiku-4-5-20251001": ModelPricing(input_per_mtok=1.00, output_per_mtok=5.00),
    "claude-haiku-4-5": ModelPricing(input_per_mtok=1.00, output_per_mtok=5.00),
}
"""Published per-MTok rates for the models this project is allowed to call."""

_FALLBACK_PRICING = ModelPricing(input_per_mtok=5.00, output_per_mtok=25.00)
"""Used for an unlisted model: deliberately expensive, so an unknown model is over-reserved."""


def pricing_for(model: str) -> ModelPricing:
    """Pricing for ``model``, falling back to a deliberately pessimistic rate.

    An unknown model is priced *high* rather than at zero. A zero-cost default would make the
    ceiling vanish for exactly the case where it is least understood.
    """
    return PRICING.get(model, _FALLBACK_PRICING)


def estimate_message_cost(
    model: str, *, prompt_chars: int, max_output_tokens: int, calls: int = 1
) -> float:
    """Pessimistically estimate the cost of ``calls`` identical model calls.

    Input tokens are approximated at 3 characters per token -- lower than the usual ~4, so the
    estimate overshoots -- every input token is priced as uncached, and the full
    ``max_output_tokens`` is assumed to be generated. The result is a reservation, not a
    prediction: :func:`actual_cost` records what was really spent once ``usage`` comes back.
    """
    approx_input_tokens = max(1, prompt_chars // 3)
    return pricing_for(model).cost(
        input_tokens=approx_input_tokens * calls,
        output_tokens=max_output_tokens * calls,
    )


def actual_cost(model: str, usage: TokenUsage | None) -> float:
    """Cost of a call from its reported usage, weighting the three input categories.

    ``None`` usage returns ``0.0`` and is **not** the same as a free call -- it means the
    provider reported nothing. A :class:`Budget` whose reservations are honoured still bounds
    such a call, which is why reservations are released only by an explicit
    :meth:`Budget.settle`.
    """
    if usage is None:
        return 0.0
    return pricing_for(model).cost(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cache_write_tokens=usage.cache_creation_input_tokens or 0,
        cache_read_tokens=usage.cache_read_input_tokens or 0,
    )


class BudgetExceeded(RuntimeError):
    """Raised *before* a call that would take the run over its ceiling.

    Carries the numbers so the caller can report them without re-deriving: the owner asked to
    be told before the ceiling is crossed, which means the message has to be the report.
    """

    def __init__(
        self,
        *,
        ceiling_usd: float,
        committed_usd: float,
        requested_usd: float,
        what: str | None = None,
    ) -> None:
        self.ceiling_usd = ceiling_usd
        self.committed_usd = committed_usd
        self.requested_usd = requested_usd
        self.what = what
        if what is not None and ceiling_usd <= 0.0:
            super().__init__(
                f"{what} would spend money, and this Budget has no ceiling "
                f"(ceiling_usd={ceiling_usd}), which admits only free work. Billable work is "
                f"opt-in on purpose: pass Budget(ceiling_usd=...) explicitly -- the project "
                f"owner's standing limit is ~${DEFAULT_RUN_CEILING_USD:.2f} per run -- or use "
                f"the deterministic reference-agent backend, which costs nothing and is what "
                f"the offline test suite runs on."
            )
            return
        super().__init__(
            f"refusing a call estimated at ${requested_usd:.4f}: ${committed_usd:.4f} of the "
            f"${ceiling_usd:.2f} run ceiling is already committed, and this call could take "
            f"the run to ${committed_usd + requested_usd:.4f}. Stopping before the ceiling is "
            f"crossed rather than reporting after. Raise the ceiling explicitly "
            f"(Budget(ceiling_usd=...)) only with the project owner's agreement, or reduce the "
            f"work: fewer generations, fewer candidates, fewer trials, or the deterministic "
            f"reference-agent backend, which costs nothing."
        )


@dataclass(slots=True)
class Budget:
    """A per-run spend ceiling with pre-call reservations.

    ``ceiling_usd`` defaults to ``0.0``: a freshly constructed budget admits only free work,
    so a backend that would bill has to be given a budget on purpose. That is the opposite of
    the usual default, and it is the right way round here -- the expensive mistake should
    require an argument, not an omission.

    Usage per billable call::

        token = budget.reserve(estimate)      # raises BudgetExceeded instead of billing
        usage = provider_call()
        budget.settle(token, actual_cost(model, usage))

    :meth:`settle` replaces the reservation with the real figure. A reservation that is never
    settled stays committed, so a crashed call cannot quietly free up headroom.
    """

    ceiling_usd: float = 0.0
    spent_usd: float = 0.0
    reserved: dict[int, float] = field(default_factory=dict)
    calls: int = 0
    _next_token: int = 1

    @property
    def committed_usd(self) -> float:
        """Spent plus outstanding reservations: what the ceiling is actually measured against."""
        return self.spent_usd + sum(self.reserved.values())

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.ceiling_usd - self.committed_usd)

    @property
    def is_free_only(self) -> bool:
        return self.ceiling_usd <= 0.0

    def require_paid(self, what: str) -> None:
        """Raise unless this budget permits billable work.

        Called by a backend before it starts, so "this would have cost money" is reported up
        front rather than on the first provider call halfway through a generation.
        """
        if self.is_free_only:
            raise BudgetExceeded(
                ceiling_usd=self.ceiling_usd,
                committed_usd=self.committed_usd,
                requested_usd=0.0,
                what=what,
            )

    def reserve(self, estimate_usd: float) -> int:
        """Commit ``estimate_usd`` of headroom and return a settlement token.

        Raises:
            BudgetExceeded: if the estimate would take the run past the ceiling. Nothing is
                committed when this raises, so the caller can retry with less work.
        """
        if estimate_usd < 0.0:
            raise ValueError(f"estimate_usd must not be negative, got {estimate_usd}")
        if self.committed_usd + estimate_usd > self.ceiling_usd:
            raise BudgetExceeded(
                ceiling_usd=self.ceiling_usd,
                committed_usd=self.committed_usd,
                requested_usd=estimate_usd,
            )
        token = self._next_token
        self._next_token += 1
        self.reserved[token] = estimate_usd
        return token

    def settle(self, token: int, actual_usd: float) -> None:
        """Replace reservation ``token`` with the real cost.

        An actual cost above the reservation is recorded in full -- the ceiling is not a
        refund mechanism -- and the overrun shows up in :attr:`committed_usd` immediately, so
        the next :meth:`reserve` refuses sooner.
        """
        estimate = self.reserved.pop(token, None)
        if estimate is None:
            raise KeyError(
                f"budget reservation {token} is not outstanding; settle() must be called once "
                f"per reserve() and the token must not be reused"
            )
        self.spent_usd += max(0.0, actual_usd)
        self.calls += 1

    def record_free(self) -> None:
        """Count a call that genuinely costs nothing (a scripted or reference-agent rollout)."""
        self.calls += 1

    def as_payload(self) -> dict[str, float]:
        """JSON-serializable form, for the research log's ``details``."""
        return {
            "ceiling_usd": self.ceiling_usd,
            "spent_usd": round(self.spent_usd, 6),
            "committed_usd": round(self.committed_usd, 6),
            "calls": float(self.calls),
        }
