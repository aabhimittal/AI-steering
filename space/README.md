---
title: AI Steering
emoji: 🧭
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
---

# Core AI Steering Skills

Interactive demo of four practical techniques for steering LLM applications,
running live against Claude:

- **Reasoning Enhancement** — Chain of Thought and Tree of Thoughts prompting
- **Context Window Management** — conversation buffers that condense instead of forget
- **Semantic Guardrails** — keyword + semantic classification before the model answers
- **Model Routing** — a cheap model classifies complexity and routes to the right Claude tier

Source: https://github.com/aabhimittal/ai-steering

Requires an `ANTHROPIC_API_KEY` Space secret (Settings → Variables and secrets).
