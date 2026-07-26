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


@dataclass
class SelfConsistencyResult:
    answer: str
    """The majority-vote answer."""
    votes: dict[str, int]
    """Normalized answer → how many samples produced it."""
    samples: list[str]
    """Every raw sampled answer, in completion order."""
    agreement: float
    """Fraction of samples that agree with the winning answer (0.0–1.0)."""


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


_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "The final answer only — short and canonical, no working shown"},
    },
    "required": ["answer"],
    "additionalProperties": False,
}


def _normalize_answer(answer: str) -> str:
    """Canonicalize an answer so trivially-different phrasings vote together."""
    return " ".join(answer.strip().lower().rstrip(".!").split())


def _sample_answer(client: anthropic.Anthropic, question: str, model: str, effort: Effort, sample_index: int) -> str:
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        output_config={
            "effort": effort,
            "format": {"type": "json_schema", "schema": _ANSWER_SCHEMA},
        },
        system=(
            "Reason through the problem independently and give only your final answer. "
            f"This is independent attempt #{sample_index + 1}; do not hedge — commit to one answer."
        ),
        messages=[{"role": "user", "content": question}],
    )
    data = json.loads(next(b.text for b in response.content if b.type == "text"))
    return data["answer"]


def self_consistency(
    client: anthropic.Anthropic,
    question: str,
    *,
    num_samples: int = 5,
    model: str = DEFAULT_MODEL,
    effort: Effort = "medium",
) -> SelfConsistencyResult:
    """Sample `num_samples` independent answers in parallel and majority-vote.

    A single reasoning chain can go wrong at any step; independent chains
    rarely go wrong the *same* way, so the modal answer is much more reliable
    than any one sample. `agreement` doubles as a confidence signal — low
    agreement means the question deserves escalation to a stronger method
    (e.g. `tree_of_thoughts`) or a human.
    """
    if num_samples < 2:
        raise ValueError("self_consistency needs at least 2 samples to vote")

    with ThreadPoolExecutor(max_workers=num_samples) as pool:
        samples = list(
            pool.map(
                lambda i: _sample_answer(client, question, model, effort, i),
                range(num_samples),
            )
        )

    votes: dict[str, int] = {}
    canonical: dict[str, str] = {}
    for sample in samples:
        key = _normalize_answer(sample)
        votes[key] = votes.get(key, 0) + 1
        canonical.setdefault(key, sample)  # keep the first raw phrasing per bucket

    winner_key = max(votes, key=lambda k: votes[k])
    return SelfConsistencyResult(
        answer=canonical[winner_key],
        votes=votes,
        samples=samples,
        agreement=votes[winner_key] / num_samples,
    )
