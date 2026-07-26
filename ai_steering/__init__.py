"""AI Steering — four practical techniques for steering LLM applications.

Reasoning Enhancement, Context Window Management, Semantic Guardrails,
and Model Routing, each implemented against the Claude API.
"""

from .client import DEFAULT_MODEL, ROUTING_MODEL, get_client
from .context import ConversationBuffer, count_tokens, fit_to_budget
from .costs import PRICING, UsageReport, UsageTracker
from .guardrails import (
    GuardrailConfig,
    GuardrailResult,
    OutputCheckResult,
    RedactionResult,
    check_input,
    check_output,
    guarded_chat,
    redact_pii,
)
from .pipeline import PipelineResult, StageTrace, SteeringPipeline
from .reasoning import (
    ReasoningResult,
    SelfConsistencyResult,
    ToTBranch,
    ToTResult,
    chain_of_thought,
    self_consistency,
    tree_of_thoughts,
)
from .routing import ROUTES, RoutedResponse, classify_complexity, route_and_answer

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_MODEL",
    "ROUTING_MODEL",
    "get_client",
    "ConversationBuffer",
    "count_tokens",
    "fit_to_budget",
    "PRICING",
    "UsageReport",
    "UsageTracker",
    "GuardrailConfig",
    "GuardrailResult",
    "OutputCheckResult",
    "RedactionResult",
    "check_input",
    "check_output",
    "guarded_chat",
    "redact_pii",
    "PipelineResult",
    "StageTrace",
    "SteeringPipeline",
    "ReasoningResult",
    "SelfConsistencyResult",
    "ToTBranch",
    "ToTResult",
    "chain_of_thought",
    "self_consistency",
    "tree_of_thoughts",
    "ROUTES",
    "RoutedResponse",
    "classify_complexity",
    "route_and_answer",
]
