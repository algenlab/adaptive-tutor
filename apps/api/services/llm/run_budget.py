"""Context-local LLM call budgets for controlled experiments.

The production agent graph may invoke several nested agents.  A budget at the
benchmark runner alone cannot see or stop those calls, so the guard lives at
the provider boundary and is enabled only inside an explicit ``budget_scope``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any, Iterator


class LLMBudgetExceeded(RuntimeError):
    """Raised before a provider call that would exceed the active budget."""


@dataclass
class CallUsage:
    method: str
    estimated_input_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class RunBudget:
    label: str
    max_calls: int
    max_total_tokens: int
    max_output_tokens_per_call: int
    enforce_limits: bool = True
    calls: list[CallUsage] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(item.input_tokens + item.output_tokens for item in self.calls)

    def before_call(self, method: str, payload: Any, requested_max_tokens: int | None = None) -> tuple[CallUsage, int | None]:
        estimated_input = estimate_tokens(payload)
        if not self.enforce_limits:
            call = CallUsage(method=method, estimated_input_tokens=estimated_input)
            self.calls.append(call)
            return call, requested_max_tokens
        if len(self.calls) >= self.max_calls:
            raise LLMBudgetExceeded(f"{self.label}: LLM call limit {self.max_calls} reached")
        output_limit = min(
            self.max_output_tokens_per_call,
            max(1, int(requested_max_tokens or self.max_output_tokens_per_call)),
        )
        if self.total_tokens + estimated_input + output_limit > self.max_total_tokens:
            raise LLMBudgetExceeded(
                f"{self.label}: next {method} call could exceed {self.max_total_tokens} tokens"
            )
        call = CallUsage(method=method, estimated_input_tokens=estimated_input)
        self.calls.append(call)
        return call, output_limit

    def after_call(self, call: CallUsage, usage: dict[str, Any] | None) -> None:
        usage = usage or {}
        call.input_tokens = int(usage.get("input_tokens") or 0)
        call.output_tokens = int(usage.get("output_tokens") or 0)
        if self.enforce_limits and self.total_tokens > self.max_total_tokens:
            raise LLMBudgetExceeded(
                f"{self.label}: observed usage {self.total_tokens} exceeded {self.max_total_tokens} tokens"
            )

    def snapshot(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "calls": len(self.calls),
            "input_tokens": sum(item.input_tokens for item in self.calls),
            "output_tokens": sum(item.output_tokens for item in self.calls),
            "total_tokens": self.total_tokens,
            "limits": {
                "max_calls": self.max_calls if self.enforce_limits else None,
                "max_total_tokens": self.max_total_tokens if self.enforce_limits else None,
                "max_output_tokens_per_call": self.max_output_tokens_per_call if self.enforce_limits else None,
            },
            "enforce_limits": self.enforce_limits,
            "call_trace": [asdict(item) for item in self.calls],
        }


_ACTIVE_BUDGET: ContextVar[RunBudget | None] = ContextVar("active_llm_run_budget", default=None)


def get_active_budget() -> RunBudget | None:
    return _ACTIVE_BUDGET.get()


@contextmanager
def budget_scope(budget: RunBudget) -> Iterator[RunBudget]:
    token = _ACTIVE_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _ACTIVE_BUDGET.reset(token)


def estimate_tokens(payload: Any) -> int:
    """Conservative provider-independent estimate used only before a call."""
    if not isinstance(payload, str):
        payload = json.dumps(payload, ensure_ascii=False, default=str)
    # Chinese text is frequently close to one or two characters per token.
    return max(1, math.ceil(len(payload) / 2))
