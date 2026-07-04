from ai_steering.routing import ROUTES, classify_complexity, route_and_answer
from tests.conftest import json_block, text_block


def test_classify_complexity_returns_label_and_reason(fake_client_factory):
    client = fake_client_factory(
        [[json_block({"complexity": "simple", "reason": "basic factual lookup"})]]
    )

    complexity, reason = classify_complexity(client, "What's the capital of France?")

    assert complexity == "simple"
    assert reason == "basic factual lookup"
    assert client.messages.calls[0]["model"] == ROUTES["simple"]


def test_route_and_answer_uses_the_routed_model(fake_client_factory):
    client = fake_client_factory(
        [
            [json_block({"complexity": "complex", "reason": "requires deep analysis"})],
            [text_block("Here is a thorough architectural analysis...")],
        ]
    )

    result = route_and_answer(client, "Design a distributed rate limiter.")

    assert result.complexity == "complex"
    assert result.model_used == ROUTES["complex"]
    assert result.answer == "Here is a thorough architectural analysis..."
    # First call is always the cheap classifier, second is the routed model.
    assert client.messages.calls[0]["model"] != client.messages.calls[1]["model"]
    assert client.messages.calls[1]["model"] == ROUTES["complex"]
