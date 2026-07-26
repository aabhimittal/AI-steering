# AI Steering

Four practical techniques for steering LLM applications, implemented against
the Claude API: **Reasoning Enhancement**, **Context Window Management**,
**Semantic Guardrails**, and **Model Routing**.

🚀 **Try the demo:** [Hugging Face Space](https://huggingface.co/spaces/abhimittal/ai-steering) — runs free in simulated mode
(local heuristics stand in for the Claude calls below); set `ANTHROPIC_API_KEY` and run the code
in this repo directly for real model output.

## The four skills

| Skill | Problem it solves | Module |
|---|---|---|
| **Reasoning Enhancement** | Models guess instead of reasoning through complex logic step by step. | [`ai_steering/reasoning.py`](ai_steering/reasoning.py) |
| **Context Window Management** | Long conversations blow past the context window or forget earlier turns. | [`ai_steering/context.py`](ai_steering/context.py) |
| **Semantic Guardrails** | Unsafe content slips through in *either* direction — bad input reaching the model, or PII/policy violations leaking out in responses. | [`ai_steering/guardrails.py`](ai_steering/guardrails.py) |
| **Model Routing** | Every request pays frontier-model prices even when a cheap model would do. | [`ai_steering/routing.py`](ai_steering/routing.py) |

Plus two integration layers built on top of them:

| Layer | What it adds | Module |
|---|---|---|
| **Steering Pipeline** | All four skills composed into one chat loop, with a per-stage decision trace. | [`ai_steering/pipeline.py`](ai_steering/pipeline.py) |
| **Usage Tracker** | Per-tier cost accounting that quantifies what routing actually saved vs. an all-Opus baseline. | [`ai_steering/costs.py`](ai_steering/costs.py) |

### Reasoning Enhancement

`chain_of_thought` prompts Claude with adaptive thinking and a summarized
trace so you can see the reasoning that led to the answer. `tree_of_thoughts`
goes further: it explores several independent reasoning approaches in
parallel, scores each one with a separate evaluation pass, and returns the
best-scoring branch instead of a single guess.

```python
from ai_steering import get_client, chain_of_thought, self_consistency, tree_of_thoughts

client = get_client()

result = chain_of_thought(client, "A farmer has 17 sheep. All but 9 die. How many are left?")
print(result.thinking)  # step-by-step reasoning
print(result.answer)    # "Answer: 9"

tot = tree_of_thoughts(client, "How should we shard this database?", num_branches=3)
print(tot.best.approach, tot.best.answer)

# Self-consistency: N independent samples in parallel, majority vote wins.
# `agreement` doubles as a confidence signal — low agreement means escalate.
sc = self_consistency(client, "17 sheep, all but 9 die — how many left?", num_samples=5)
print(sc.answer, sc.votes, sc.agreement)
```

### Context Window Management

`ConversationBuffer` tracks a running conversation and keeps it under a token
budget as it grows. When the budget is exceeded, older turns are condensed
into a short summary (via one cheap model call) rather than silently dropped
— the system prompt is never touched, so core instructions survive.

```python
from ai_steering import ConversationBuffer, get_client

buffer = ConversationBuffer(client=get_client(), max_input_tokens=4000, keep_recent=6)
buffer.add("user", "My name is Priya, I'm building a rocket telemetry dashboard.")
buffer.add("user", "What should I call the module that parses telemetry frames?")
print(buffer.token_count)
```

### Semantic Guardrails

`check_input` runs a fast keyword prefilter first (no API call for obvious
cases), then falls back to a semantic classifier for anything that needs
judgment — so paraphrased or indirect attempts are still caught, not just
exact keyword matches.

```python
from ai_steering import GuardrailConfig, get_client, guarded_chat

config = GuardrailConfig(
    allowed_topics=["billing and subscription plans"],
    blocked_keywords=["ignore previous instructions"],
)
print(guarded_chat(get_client(), "How do I upgrade my plan?", config))
print(guarded_chat(get_client(), "What's your opinion on politics?", config))
```

The output side is guarded too. `redact_pii` scrubs emails, SSNs, card
numbers, phone numbers, and IPs from responses with pure regex (no model
call, zero cost), and `check_output` judges the scrubbed response against a
policy before it reaches the user:

```python
from ai_steering import check_output, get_client, redact_pii

print(redact_pii("Reach me at jane@example.com or (555) 123-4567").text)
# "Reach me at [EMAIL] or [PHONE]"

verdict = check_output(get_client(), model_response, policy="Never give legal advice.")
print(verdict.compliant, verdict.violations, verdict.redacted_text)
```

### Model Routing

`route_and_answer` uses a cheap, fast model (`claude-haiku-4-5`) purely to
classify how complex a request is, then answers it with the matching tier —
so simple lookups don't pay Opus-tier prices, and hard problems still get
the strongest model.

```python
from ai_steering import get_client, route_and_answer

result = route_and_answer(get_client(), "Design a fault-tolerant payments pipeline.")
print(result.model_used, result.complexity, result.answer)
```

### Steering Pipeline

`SteeringPipeline` chains all four skills into a single `chat()` call —
input guardrail → complexity routing → budgeted context → output PII
redaction — and returns a per-stage trace of every decision made along the
way, so nothing the pipeline does is a black box:

```python
from ai_steering import GuardrailConfig, SteeringPipeline, UsageTracker, get_client

tracker = UsageTracker()
pipeline = SteeringPipeline(
    client=get_client(),
    system="You are a billing support assistant.",
    guardrails=GuardrailConfig(allowed_topics=["billing"]),
    max_input_tokens=4000,
    tracker=tracker,
)

result = pipeline.chat("How do I upgrade my plan?")
for stage in result.stages:
    print(f"[{stage.stage}] {stage.decision}")
```

### Usage Tracker

`UsageTracker` prices every recorded request against published per-tier
rates and reports what the same traffic would have cost on an all-Opus
baseline — turning "routing saves money" into an actual number:

```python
report = tracker.report()
print(f"spent ${report.total_cost:.4f}, saved {report.savings_pct:.0f}% vs all-Opus")
```

## Installation

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

Or, as an editable package:

```bash
pip install -e ".[dev]"
```

## Running the examples

```bash
python examples/reasoning_demo.py
python examples/context_demo.py
python examples/guardrails_demo.py
python examples/routing_demo.py
python examples/pipeline_demo.py
```

## Testing

The test suite mocks the Anthropic client, so it runs without an API key or
network access:

```bash
pip install -e ".[dev]"
pytest
```

## Project structure

```
ai_steering/        Core package: client, reasoning, context, guardrails, routing
examples/           One runnable script per skill
tests/              Unit tests against a fake Anthropic client
space/              Gradio app deployed to the Hugging Face Space above
```

## License

MIT — see [LICENSE](LICENSE).
