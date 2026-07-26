"""Steering Pipeline — all four skills composed into one chat entry point.

Each message flows through: input guardrail → complexity routing → a
token-budgeted conversation buffer → the routed model → output PII
redaction, with optional cost tracking. The result carries a per-stage
trace so you can see exactly what each skill decided and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import anthropic

from .context import ConversationBuffer
from .costs import UsageTracker
from .guardrails import GuardrailConfig, check_input, redact_pii
from .routing import ROUTES, classify_complexity


@dataclass
class StageTrace:
    stage: str
    decision: str


@dataclass
class PipelineResult:
    answer: str
    blocked: bool
    model_used: str | None
    stages: list[StageTrace]
    pii_redacted: dict[str, int]


@dataclass
class SteeringPipeline:
    """A guarded, routed, budgeted, redacting chat loop in one object.

    >>> pipeline = SteeringPipeline(client=get_client(),
    ...     guardrails=GuardrailConfig(allowed_topics=["billing"]))
    >>> result = pipeline.chat("How do I upgrade my plan?")
    >>> result.model_used, [s.decision for s in result.stages]
    """

    client: anthropic.Anthropic
    system: str | None = None
    guardrails: GuardrailConfig | None = None
    max_input_tokens: int = 8000
    keep_recent: int = 6
    redact_output: bool = True
    tracker: UsageTracker | None = None
    max_tokens: int = 2048
    _buffer: ConversationBuffer = field(init=False)

    def __post_init__(self) -> None:
        self._buffer = ConversationBuffer(
            client=self.client,
            system=self.system,
            max_input_tokens=self.max_input_tokens,
            keep_recent=self.keep_recent,
        )

    @property
    def history(self) -> list[dict]:
        return list(self._buffer.messages)

    def chat(self, message: str) -> PipelineResult:
        stages: list[StageTrace] = []

        # 1. Input guardrail — blocked messages never touch the buffer or a big model.
        if self.guardrails is not None:
            verdict = check_input(self.client, message, self.guardrails)
            stages.append(
                StageTrace("guardrail", f"{'allowed' if verdict.allowed else 'BLOCKED'} ({verdict.category}): {verdict.reason}")
            )
            if not verdict.allowed:
                return PipelineResult(
                    answer=f"I can't help with that ({verdict.category}): {verdict.reason}",
                    blocked=True,
                    model_used=None,
                    stages=stages,
                    pii_redacted={},
                )
        else:
            stages.append(StageTrace("guardrail", "skipped (no config)"))

        # 2. Route by complexity before spending tokens on a big model.
        complexity, reason = classify_complexity(self.client, message)
        model = ROUTES[complexity]
        stages.append(StageTrace("routing", f"{complexity} → {model} ({reason})"))

        # 3. Add to the budgeted buffer (may condense older turns) and call the model.
        self._buffer.add("user", message)
        stages.append(
            StageTrace("context", f"{len(self._buffer.messages)} messages in buffer (~{self._buffer.token_count} tokens)")
        )
        response = self.client.messages.create(
            model=model,
            max_tokens=self.max_tokens,
            system=self.system,
            messages=list(self._buffer.messages),
        )
        answer = next(b.text for b in response.content if b.type == "text")

        if self.tracker is not None and getattr(response, "usage", None) is not None:
            self.tracker.record_response(model, response)

        # 4. Scrub the response before the user (or the history) sees it.
        pii_found: dict[str, int] = {}
        if self.redact_output:
            redaction = redact_pii(answer)
            answer = redaction.text
            pii_found = redaction.found
            stages.append(
                StageTrace("redaction", f"redacted {sum(pii_found.values())} PII match(es): {pii_found}" if pii_found else "clean")
            )
        else:
            stages.append(StageTrace("redaction", "skipped (disabled)"))

        self._buffer.add("assistant", answer)
        return PipelineResult(
            answer=answer,
            blocked=False,
            model_used=model,
            stages=stages,
            pii_redacted=pii_found,
        )
