"""Model Routing — send simple questions to a cheap model, hard ones to a stronger one.

A fast, cheap model classifies each incoming request's complexity; the
request is then answered by whichever model tier matches, so straightforward
lookups don't pay Opus-tier prices.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import anthropic

from .client import DEFAULT_MODEL, MID_MODEL, ROUTING_MODEL

ROUTES = {
    "simple": ROUTING_MODEL,
    "moderate": MID_MODEL,
    "complex": DEFAULT_MODEL,
}

_ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "complexity": {"type": "string", "enum": list(ROUTES.keys())},
        "reason": {"type": "string", "description": "One short phrase explaining the classification"},
    },
    "required": ["complexity", "reason"],
    "additionalProperties": False,
}


@dataclass
class RoutedResponse:
    complexity: str
    model_used: str
    answer: str
    routing_reason: str


def classify_complexity(client: anthropic.Anthropic, prompt: str) -> tuple[str, str]:
    """Classify `prompt` as 'simple', 'moderate', or 'complex' using a cheap model.

    Returns (complexity, reason).
    """
    response = client.messages.create(
        model=ROUTING_MODEL,
        max_tokens=256,
        output_config={"format": {"type": "json_schema", "schema": _ROUTE_SCHEMA}},
        system=(
            "Classify the complexity of the user's request:\n"
            "- simple: factual lookup, definition, short rewrite, basic classification\n"
            "- moderate: multi-step reasoning, everyday coding, summarization of a document\n"
            "- complex: deep analysis, hard math/logic, architecture design, "
            "long-horizon planning, or anything requiring careful judgment"
        ),
        messages=[{"role": "user", "content": prompt}],
    )
    data = json.loads(next(b.text for b in response.content if b.type == "text"))
    return data["complexity"], data["reason"]


def route_and_answer(
    client: anthropic.Anthropic,
    prompt: str,
    *,
    system: str | None = None,
    max_tokens: int = 4096,
) -> RoutedResponse:
    """Classify `prompt`'s complexity, then answer it with the matching model tier."""
    complexity, reason = classify_complexity(client, prompt)
    model = ROUTES[complexity]

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = next(b.text for b in response.content if b.type == "text")
    return RoutedResponse(complexity=complexity, model_used=model, answer=answer, routing_reason=reason)
