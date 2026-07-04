"""AI Steering — four practical techniques for steering LLM applications.

Reasoning Enhancement, Context Window Management, Semantic Guardrails,
and Model Routing, each implemented against the Claude API.
"""

from .client import DEFAULT_MODEL, ROUTING_MODEL, get_client
from .context import ConversationBuffer, count_tokens, fit_to_budget
from .guardrails import GuardrailConfig, GuardrailResult, check_input, guarded_chat
from .reasoning import ReasoningResult, ToTBranch, ToTResult, chain_of_thought, tree_of_thoughts
from .routing import ROUTES, RoutedResponse, classify_complexity, route_and_answer

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MODEL",
    "ROUTING_MODEL",
    "get_client",
    "ConversationBuffer",
    "count_tokens",
    "fit_to_budget",
    "GuardrailConfig",
    "GuardrailResult",
    "check_input",
    "guarded_chat",
    "ReasoningResult",
    "ToTBranch",
    "ToTResult",
    "chain_of_thought",
    "tree_of_thoughts",
    "ROUTES",
    "RoutedResponse",
    "classify_complexity",
    "route_and_answer",
]
