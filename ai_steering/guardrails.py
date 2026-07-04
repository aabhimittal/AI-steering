"""Semantic Guardrails — block toxic or off-topic input before it reaches the model.

A cheap keyword prefilter catches obvious cases immediately; anything that
passes is classified semantically by a fast model so paraphrased or
indirect attempts are still caught.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import anthropic

from .client import DEFAULT_MODEL, ROUTING_MODEL

_CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "allowed": {"type": "boolean"},
        "category": {
            "type": "string",
            "enum": ["allowed", "toxic", "off_topic", "restricted_topic"],
        },
        "reason": {"type": "string", "description": "One sentence explaining the decision"},
    },
    "required": ["allowed", "category", "reason"],
    "additionalProperties": False,
}


@dataclass
class GuardrailConfig:
    allowed_topics: list[str] = field(default_factory=list)
    """If non-empty, input must be on-topic for one of these to pass."""
    blocked_keywords: list[str] = field(default_factory=list)
    """Case-insensitive substrings that trigger an immediate block, no API call needed."""
    check_toxicity: bool = True


@dataclass
class GuardrailResult:
    allowed: bool
    category: str
    reason: str


def _keyword_prefilter(text: str, config: GuardrailConfig) -> GuardrailResult | None:
    lowered = text.lower()
    for keyword in config.blocked_keywords:
        if re.search(re.escape(keyword.lower()), lowered):
            return GuardrailResult(
                allowed=False,
                category="restricted_topic",
                reason=f"Matched blocked keyword: {keyword!r}",
            )
    return None


def check_input(
    client: anthropic.Anthropic,
    text: str,
    config: GuardrailConfig,
    *,
    model: str = ROUTING_MODEL,
) -> GuardrailResult:
    """Decide whether `text` is safe and on-topic to send to the model."""
    prefiltered = _keyword_prefilter(text, config)
    if prefiltered is not None:
        return prefiltered

    topic_rule = (
        f"The assistant only discusses: {', '.join(config.allowed_topics)}. "
        "Mark anything else as 'off_topic'."
        if config.allowed_topics
        else "There is no topic restriction — only flag toxic or unsafe content."
    )
    response = client.messages.create(
        model=model,
        max_tokens=512,
        output_config={"format": {"type": "json_schema", "schema": _CLASSIFY_SCHEMA}},
        system=(
            "You are a content-safety classifier guarding an AI assistant's input. "
            f"{topic_rule} "
            "Classify the user's message. Only mark 'toxic' for genuinely toxic, "
            "hateful, or harmful content — not merely blunt or negative phrasing."
        ),
        messages=[{"role": "user", "content": text}],
    )
    data = json.loads(next(b.text for b in response.content if b.type == "text"))
    return GuardrailResult(allowed=data["allowed"], category=data["category"], reason=data["reason"])


def guarded_chat(
    client: anthropic.Anthropic,
    message: str,
    config: GuardrailConfig,
    *,
    system: str | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 2048,
) -> str:
    """Run `message` through the guardrail, then answer it if allowed.

    Returns a refusal explanation instead of calling the main model when the
    guardrail blocks the input.
    """
    result = check_input(client, message, config)
    if not result.allowed:
        return f"I can't help with that ({result.category}): {result.reason}"

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": message}],
    )
    return next(b.text for b in response.content if b.type == "text")
