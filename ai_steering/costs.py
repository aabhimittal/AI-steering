"""Usage & cost tracking — quantify what model routing actually saves.

Records per-model token usage as requests flow through the system and
reports spend, plus a counterfactual: what the same traffic would have cost
if every request had gone to the most expensive tier. That difference is the
concrete dollar value of the routing skill.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# USD per million tokens (input, output). Update alongside published pricing.
PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


@dataclass
class ModelUsage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class UsageReport:
    total_cost: float
    baseline_cost: float
    savings: float
    savings_pct: float
    per_model: dict[str, ModelUsage]


@dataclass
class UsageTracker:
    """Accumulates token usage per model and prices it against `pricing`."""

    pricing: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(PRICING))
    per_model: dict[str, ModelUsage] = field(default_factory=dict)

    def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        usage = self.per_model.setdefault(model, ModelUsage())
        usage.requests += 1
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens

    def record_response(self, model: str, response) -> None:
        """Convenience: record straight from an API response's `usage` object."""
        self.record(model, response.usage.input_tokens, response.usage.output_tokens)

    def _cost_for(self, model: str, usage: ModelUsage) -> float:
        if model not in self.pricing:
            raise KeyError(f"No pricing entry for model {model!r} — add it to tracker.pricing")
        input_price, output_price = self.pricing[model]
        return (usage.input_tokens * input_price + usage.output_tokens * output_price) / 1_000_000

    @property
    def total_cost(self) -> float:
        return sum(self._cost_for(model, usage) for model, usage in self.per_model.items())

    def report(self, baseline_model: str = "claude-opus-4-8") -> UsageReport:
        """Price the recorded traffic, and what it would have cost on `baseline_model`.

        The baseline re-prices the *same token volumes* at the baseline
        model's rates — an estimate (a different model wouldn't emit exactly
        the same output tokens), but a fair one for demonstrating routing value.
        """
        total = self.total_cost
        baseline_usage = ModelUsage(
            input_tokens=sum(u.input_tokens for u in self.per_model.values()),
            output_tokens=sum(u.output_tokens for u in self.per_model.values()),
        )
        baseline = self._cost_for(baseline_model, baseline_usage)
        savings = baseline - total
        return UsageReport(
            total_cost=total,
            baseline_cost=baseline,
            savings=savings,
            savings_pct=(savings / baseline * 100) if baseline else 0.0,
            per_model=dict(self.per_model),
        )
