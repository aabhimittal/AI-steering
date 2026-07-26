"""Semantic Guardrails — screen both directions of the conversation.

Input side: a cheap keyword prefilter catches obvious cases immediately;
anything that passes is classified semantically by a fast model so
paraphrased or indirect attempts are still caught.

Output side: model responses are scrubbed of PII (regex, no model call) and
can be checked against a policy by a fast model before being shown to the
user — so a leak in either direction is caught, not just a bad prompt.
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


# ---------------------------------------------------------------------------
# Output-side guardrails
# ---------------------------------------------------------------------------

# Ordered so the most specific patterns run first (e.g. SSNs before phone
# numbers, which could otherwise partially match the same digits).
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    # (?<!\w) instead of \b so numbers starting with "(" still match.
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}\b")),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]


@dataclass
class RedactionResult:
    text: str
    """The input with each PII match replaced by a [TYPE] placeholder."""
    found: dict[str, int]
    """PII type → number of occurrences redacted."""

    @property
    def clean(self) -> bool:
        return not self.found


def redact_pii(text: str) -> RedactionResult:
    """Replace emails, SSNs, card numbers, phone numbers, and IPs with placeholders.

    Pure regex — no model call, so it's safe to run on every response with
    zero latency or cost.
    """
    found: dict[str, int] = {}
    for label, pattern in _PII_PATTERNS:
        text, count = pattern.subn(f"[{label}]", text)
        if count:
            found[label] = found.get(label, 0) + count
    return RedactionResult(text=text, found=found)


_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "compliant": {"type": "boolean"},
        "violations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Each policy rule the response violates; empty if compliant",
        },
    },
    "required": ["compliant", "violations"],
    "additionalProperties": False,
}


@dataclass
class OutputCheckResult:
    compliant: bool
    violations: list[str]
    redacted_text: str
    pii_found: dict[str, int]


def check_output(
    client: anthropic.Anthropic,
    response_text: str,
    *,
    policy: str,
    model: str = ROUTING_MODEL,
) -> OutputCheckResult:
    """Screen a model response before showing it to the user.

    PII is scrubbed first (regex, free); the scrubbed text is then judged
    against `policy` — e.g. "never give legal or medical advice; never
    mention competitor products by name" — by a fast model.
    """
    redaction = redact_pii(response_text)
    response = client.messages.create(
        model=model,
        max_tokens=512,
        output_config={"format": {"type": "json_schema", "schema": _OUTPUT_SCHEMA}},
        system=(
            "You are an output-compliance checker for an AI assistant. Judge whether the "
            f"assistant response you are given complies with this policy:\n{policy}"
        ),
        messages=[{"role": "user", "content": redaction.text}],
    )
    data = json.loads(next(b.text for b in response.content if b.type == "text"))
    return OutputCheckResult(
        compliant=data["compliant"],
        violations=list(data["violations"]),
        redacted_text=redaction.text,
        pii_found=redaction.found,
    )
