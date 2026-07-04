"""Shared Claude API client configuration."""

from __future__ import annotations

import anthropic

DEFAULT_MODEL = "claude-opus-4-8"
"""Model used for the actual work — reasoning, guarded chat, complex routes."""

ROUTING_MODEL = "claude-haiku-4-5"
"""Cheap, fast model used to make routing/classification decisions."""

MID_MODEL = "claude-sonnet-5"
"""Mid-tier model used for the 'moderate' route."""


def get_client() -> anthropic.Anthropic:
    """Return an Anthropic client, resolving credentials from the environment."""
    return anthropic.Anthropic()
