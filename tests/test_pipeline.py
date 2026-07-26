from ai_steering.costs import UsageTracker
from ai_steering.guardrails import GuardrailConfig
from ai_steering.pipeline import SteeringPipeline
from ai_steering.routing import ROUTES
from tests.conftest import json_block, text_block


def test_pipeline_blocks_bad_input_without_touching_buffer_or_model(fake_client_factory):
    client = fake_client_factory()
    pipeline = SteeringPipeline(
        client=client,
        guardrails=GuardrailConfig(blocked_keywords=["forbidden"]),
    )

    result = pipeline.chat("this is forbidden content")

    assert result.blocked
    assert result.model_used is None
    assert pipeline.history == []  # blocked input never enters the buffer
    assert len(client.messages.calls) == 0  # keyword block needs no API call
    assert result.stages[0].stage == "guardrail"
    assert "BLOCKED" in result.stages[0].decision


def test_pipeline_runs_all_stages_and_redacts_the_answer(fake_client_factory):
    client = fake_client_factory(
        [
            [json_block({"allowed": True, "category": "allowed", "reason": "on topic"})],
            [json_block({"complexity": "simple", "reason": "factual lookup"})],
            [text_block("Sure — email support at help@example.com for a refund.")],
        ]
    )
    tracker = UsageTracker()
    pipeline = SteeringPipeline(
        client=client,
        guardrails=GuardrailConfig(),
        tracker=tracker,
    )

    result = pipeline.chat("How do refunds work?")

    assert not result.blocked
    assert result.model_used == ROUTES["simple"]
    assert "[EMAIL]" in result.answer
    assert "help@example.com" not in result.answer
    assert result.pii_redacted == {"EMAIL": 1}
    assert [s.stage for s in result.stages] == ["guardrail", "routing", "context", "redaction"]
    # The redacted answer (not the raw one) is what enters the history.
    assert any("[EMAIL]" in m["content"] for m in pipeline.history)
    # Usage was recorded against the routed model.
    assert ROUTES["simple"] in tracker.per_model
    assert tracker.per_model[ROUTES["simple"]].requests == 1


def test_pipeline_without_guardrails_still_routes_and_answers(fake_client_factory):
    client = fake_client_factory(
        [
            [json_block({"complexity": "complex", "reason": "deep analysis"})],
            [text_block("A thorough answer.")],
        ]
    )
    pipeline = SteeringPipeline(client=client)

    result = pipeline.chat("Design a distributed cache invalidation strategy.")

    assert result.model_used == ROUTES["complex"]
    assert result.answer == "A thorough answer."
    assert result.stages[0].decision == "skipped (no config)"


def test_pipeline_keeps_multi_turn_history(fake_client_factory):
    client = fake_client_factory(
        [
            [json_block({"complexity": "simple", "reason": "lookup"})],
            [text_block("First answer.")],
            [json_block({"complexity": "simple", "reason": "lookup"})],
            [text_block("Second answer.")],
        ]
    )
    pipeline = SteeringPipeline(client=client)

    pipeline.chat("First question?")
    pipeline.chat("Second question?")

    roles = [m["role"] for m in pipeline.history]
    assert roles == ["user", "assistant", "user", "assistant"]
    # The second model call saw the first exchange in its message history.
    second_answer_call = client.messages.calls[3]
    assert len(second_answer_call["messages"]) == 3
