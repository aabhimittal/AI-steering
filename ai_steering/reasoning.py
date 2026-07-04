"""Reasoning Enhancement — Chain of Thought and Tree of Thoughts prompting.

Forces the model to break down complex problems step-by-step instead of
guessing, using Claude's adaptive thinking plus, for harder problems, a
tree-of-thoughts search over multiple independent reasoning branches.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import anthropic

from .client import DEFAULT_MODEL

Effort = str  # "low" | "medium" | "high" | "xhigh" | "max"


@dataclass
class ReasoningResult:
    answer: str
    thinking: str
    model: str


@dataclass
class ToTBranch:
    approach: str
    reasoning: str
    answer: str
    score: float
    critique: str


@dataclass
class ToTResult:
    branches: list[ToTBranch]
    best: ToTBranch


def chain_of_thought(
    client: anthropic.Anthropic,
    question: str,
    *,
    model: str = DEFAULT_MODEL,
    effort: Effort = "high",
    max_tokens: int = 4096,
) -> ReasoningResult:
    """Answer `question` with explicit step-by-step reasoning.

    Uses adaptive thinking with a summarized trace so the reasoning is
    visible, rather than guessing at a final answer directly.
    """
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort},
        system=(
            "Think through the problem step by step before answering. "
            "State the final answer clearly at the end, prefixed with 'Answer:'."
        ),
        messages=[{"role": "user", "content": question}],
    )
    thinking = "\n".join(b.thinking for b in response.content if b.type == "thinking")
    answer = "\n".join(b.text for b in response.content if b.type == "text")
    return ReasoningResult(answer=answer.strip(), thinking=thinking.strip(), model=model)


_BRANCH_SCHEMA = {
    "type": "object",
    "properties": {
        "approach": {"type": "string", "description": "One-line name for this reasoning approach"},
        "reasoning": {"type": "string", "description": "The step-by-step reasoning for this approach"},
        "answer": {"type": "string", "description": "The final answer this approach arrives at"},
    },
    "required": ["approach", "reasoning", "answer"],
    "additionalProperties": False,
}

_EVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "description": "Quality score from 0.0 to 1.0"},
        "critique": {"type": "string", "description": "One or two sentences on this branch's strengths/weaknesses"},
    },
    "required": ["score", "critique"],
    "additionalProperties": False,
}


def _generate_branch(client: anthropic.Anthropic, question: str, model: str, effort: Effort, branch_index: int) -> ToTBranch:
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        output_config={
            "effort": effort,
            "format": {"type": "json_schema", "schema": _BRANCH_SCHEMA},
        },
        system=(
            f"You are exploring reasoning approach #{branch_index + 1} to a problem. "
            "Pick a distinct angle of attack from other approaches one might take, "
            "reason through it, and give your answer."
        ),
        messages=[{"role": "user", "content": question}],
    )
    data = next(b.text for b in response.content if b.type == "text")
    parsed = json.loads(data)
    return ToTBranch(
        approach=parsed["approach"],
        reasoning=parsed["reasoning"],
        answer=parsed["answer"],
        score=0.0,
        critique="",
    )


def _evaluate_branch(client: anthropic.Anthropic, question: str, model: str, branch: ToTBranch) -> ToTBranch:
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        output_config={"format": {"type": "json_schema", "schema": _EVAL_SCHEMA}},
        system="Critically evaluate the following candidate answer to the question. Be skeptical of unverified claims.",
        messages=[
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Candidate approach: {branch.approach}\n"
                    f"Reasoning: {branch.reasoning}\n"
                    f"Answer: {branch.answer}"
                ),
            }
        ],
    )
    data = json.loads(next(b.text for b in response.content if b.type == "text"))
    branch.score = float(data["score"])
    branch.critique = data["critique"]
    return branch


def tree_of_thoughts(
    client: anthropic.Anthropic,
    question: str,
    *,
    num_branches: int = 3,
    model: str = DEFAULT_MODEL,
    effort: Effort = "high",
) -> ToTResult:
    """Explore `num_branches` independent reasoning paths in parallel, then pick the best.

    Each branch reasons from a distinct angle; a separate evaluation pass
    scores every branch so the search doesn't rely on a single guess.
    """
    with ThreadPoolExecutor(max_workers=num_branches) as pool:
        branches = list(
            pool.map(
                lambda i: _generate_branch(client, question, model, effort, i),
                range(num_branches),
            )
        )
        branches = list(pool.map(lambda b: _evaluate_branch(client, question, model, b), branches))

    best = max(branches, key=lambda b: b.score)
    return ToTResult(branches=branches, best=best)
