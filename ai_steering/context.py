"""Context Window Management — keep long conversations within budget.

Filters and condenses conversation history so the model only receives the
most relevant tokens, without losing its core instructions (the system
prompt is never touched).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import anthropic

from .client import ROUTING_MODEL

Message = dict[str, Any]


def count_tokens(
    client: anthropic.Anthropic,
    messages: list[Message],
    *,
    system: str | None = None,
    model: str = ROUTING_MODEL,
) -> int:
    """Count input tokens for `messages` (+ `system`) against `model`."""
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if system:
        kwargs["system"] = system
    return client.messages.count_tokens(**kwargs).input_tokens


def _condense(client: anthropic.Anthropic, messages: list[Message], model: str) -> str:
    """Summarize a run of older messages into a short paragraph."""
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    response = client.messages.create(
        model=model,
        max_tokens=512,
        system=(
            "Summarize the following conversation excerpt in one short paragraph, "
            "keeping any facts, decisions, or names that later turns might depend on."
        ),
        messages=[{"role": "user", "content": transcript}],
    )
    return next(b.text for b in response.content if b.type == "text").strip()


def fit_to_budget(
    client: anthropic.Anthropic,
    messages: list[Message],
    *,
    system: str | None = None,
    max_input_tokens: int,
    keep_recent: int = 4,
    model: str = ROUTING_MODEL,
) -> list[Message]:
    """Return `messages` trimmed to fit under `max_input_tokens`.

    The most recent `keep_recent` messages are always kept verbatim. Older
    messages that don't fit are condensed into a single summary message
    (rather than silently dropped) so downstream turns don't lose context.
    """
    if count_tokens(client, messages, system=system, model=model) <= max_input_tokens:
        return messages

    recent = messages[-keep_recent:] if keep_recent else []
    older = messages[: len(messages) - keep_recent] if keep_recent else messages
    if not older:
        return recent

    summary = _condense(client, older, model)
    condensed: list[Message] = [
        {"role": "user", "content": f"[Earlier conversation summary]\n{summary}"},
        {"role": "assistant", "content": "Understood, I have the context from before."},
    ]
    candidate = condensed + recent

    # If even the condensed version doesn't fit, drop older recent messages one at a time.
    while len(candidate) > 2 and count_tokens(client, candidate, system=system, model=model) > max_input_tokens:
        candidate.pop(2)

    return candidate


@dataclass
class ConversationBuffer:
    """A message history that keeps itself under a token budget as it grows."""

    client: anthropic.Anthropic
    system: str | None = None
    max_input_tokens: int = 8000
    keep_recent: int = 4
    model: str = ROUTING_MODEL
    messages: list[Message] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        self.messages = fit_to_budget(
            self.client,
            self.messages,
            system=self.system,
            max_input_tokens=self.max_input_tokens,
            keep_recent=self.keep_recent,
            model=self.model,
        )

    @property
    def token_count(self) -> int:
        return count_tokens(self.client, self.messages, system=self.system, model=self.model)
