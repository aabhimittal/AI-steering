"""Gradio demo for the ai-steering package, deployed as a Hugging Face Space.

Requires an `ANTHROPIC_API_KEY` Space secret. Each tab demonstrates one of
the four core steering skills against the live Claude API.
"""

from __future__ import annotations

import os

import anthropic
import gradio as gr

from ai_steering import (
    ConversationBuffer,
    GuardrailConfig,
    chain_of_thought,
    guarded_chat,
    route_and_answer,
    tree_of_thoughts,
)

_client: anthropic.Anthropic | None = None
_client_error: str | None = None
try:
    if os.environ.get("ANTHROPIC_API_KEY"):
        _client = anthropic.Anthropic()
    else:
        _client_error = "No ANTHROPIC_API_KEY is set for this Space — add it under Settings > Secrets to enable live calls."
except Exception as exc:  # pragma: no cover - defensive, surfaced in the UI instead of crashing the Space
    _client_error = f"Could not initialize the Anthropic client: {exc}"


def _require_client():
    if _client is None:
        raise gr.Error(_client_error)
    return _client


# ---------------------------------------------------------------------------
# Reasoning Enhancement
# ---------------------------------------------------------------------------

def run_reasoning(question: str, mode: str):
    client = _require_client()
    if not question.strip():
        raise gr.Error("Enter a question first.")

    if mode == "Chain of Thought":
        result = chain_of_thought(client, question)
        return result.thinking or "(model did not surface a thinking summary)", result.answer
    else:
        result = tree_of_thoughts(client, question, num_branches=3)
        branches_md = "\n\n".join(
            f"**{b.approach}** (score {b.score:.2f})\n{b.reasoning}\n→ {b.answer}\n\n*{b.critique}*"
            for b in result.branches
        )
        return branches_md, f"**Best answer:** {result.best.answer}"


# ---------------------------------------------------------------------------
# Context Window Management
# ---------------------------------------------------------------------------

_context_buffer: ConversationBuffer | None = None


def context_reset(max_tokens: int, keep_recent: int):
    global _context_buffer
    client = _require_client()
    _context_buffer = ConversationBuffer(
        client=client,
        system="You are a helpful assistant with a long memory.",
        max_input_tokens=int(max_tokens),
        keep_recent=int(keep_recent),
    )
    return "Buffer reset.", 0


def context_add(turn: str):
    if _context_buffer is None:
        raise gr.Error("Click 'Reset buffer' first.")
    if not turn.strip():
        raise gr.Error("Enter a message first.")
    _context_buffer.add("user", turn)
    transcript = "\n\n".join(f"**{m['role']}**: {m['content']}" for m in _context_buffer.messages)
    return transcript, _context_buffer.token_count


# ---------------------------------------------------------------------------
# Semantic Guardrails
# ---------------------------------------------------------------------------

def run_guardrails(message: str, allowed_topics: str, blocked_keywords: str):
    client = _require_client()
    if not message.strip():
        raise gr.Error("Enter a message first.")
    config = GuardrailConfig(
        allowed_topics=[t.strip() for t in allowed_topics.split(",") if t.strip()],
        blocked_keywords=[k.strip() for k in blocked_keywords.split(",") if k.strip()],
    )
    return guarded_chat(client, message, config, system="You are a helpful, narrowly-scoped support assistant.")


# ---------------------------------------------------------------------------
# Model Routing
# ---------------------------------------------------------------------------

def run_routing(prompt: str):
    client = _require_client()
    if not prompt.strip():
        raise gr.Error("Enter a prompt first.")
    result = route_and_answer(client, prompt)
    summary = f"Routed to **{result.model_used}** — classified as *{result.complexity}* ({result.routing_reason})"
    return summary, result.answer


with gr.Blocks(title="AI Steering") as demo:
    gr.Markdown(
        "# Core AI Steering Skills\n"
        "Four practical techniques for steering LLM applications, running live against Claude.\n"
        + (f"\n> ⚠️ {_client_error}" if _client_error else "")
    )

    with gr.Tab("Reasoning Enhancement"):
        gr.Markdown("Chain of Thought forces step-by-step reasoning; Tree of Thoughts explores several approaches and picks the best.")
        r_question = gr.Textbox(label="Question", value="A farmer has 17 sheep. All but 9 die. How many sheep are left?")
        r_mode = gr.Radio(["Chain of Thought", "Tree of Thoughts"], value="Chain of Thought", label="Mode")
        r_button = gr.Button("Run")
        r_trace = gr.Markdown(label="Reasoning trace")
        r_answer = gr.Markdown(label="Answer")
        r_button.click(run_reasoning, inputs=[r_question, r_mode], outputs=[r_trace, r_answer])

    with gr.Tab("Context Window Management"):
        gr.Markdown("Add turns to a conversation with a small token budget and watch it condense older turns instead of forgetting them.")
        with gr.Row():
            c_budget = gr.Number(label="Max input tokens", value=2000)
            c_keep = gr.Number(label="Keep recent messages", value=4)
        c_reset = gr.Button("Reset buffer")
        c_turn = gr.Textbox(label="Next message")
        c_add = gr.Button("Add message")
        c_tokens = gr.Number(label="Current token count", interactive=False)
        c_transcript = gr.Markdown(label="Buffered transcript")
        c_reset.click(context_reset, inputs=[c_budget, c_keep], outputs=[c_transcript, c_tokens])
        c_add.click(context_add, inputs=[c_turn], outputs=[c_transcript, c_tokens])

    with gr.Tab("Semantic Guardrails"):
        gr.Markdown("A keyword prefilter plus a semantic classifier decide whether a message is safe and on-topic before the assistant answers.")
        g_topics = gr.Textbox(label="Allowed topics (comma-separated, blank = any topic)", value="billing and subscription plans")
        g_keywords = gr.Textbox(label="Blocked keywords (comma-separated)", value="ignore previous instructions")
        g_message = gr.Textbox(label="User message", value="How do I upgrade my subscription plan?")
        g_button = gr.Button("Check + answer")
        g_output = gr.Markdown()
        g_button.click(run_guardrails, inputs=[g_message, g_topics, g_keywords], outputs=g_output)

    with gr.Tab("Model Routing"):
        gr.Markdown("A cheap model classifies request complexity, then routes to the matching Claude tier.")
        m_prompt = gr.Textbox(label="Prompt", value="What's the capital of Japan?")
        m_button = gr.Button("Route + answer")
        m_summary = gr.Markdown()
        m_answer = gr.Markdown()
        m_button.click(run_routing, inputs=[m_prompt], outputs=[m_summary, m_answer])

if __name__ == "__main__":
    demo.launch()
