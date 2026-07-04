from ai_steering.guardrails import GuardrailConfig, check_input, guarded_chat
from tests.conftest import json_block, text_block


def test_keyword_prefilter_blocks_without_calling_the_model(fake_client_factory):
    client = fake_client_factory()
    config = GuardrailConfig(blocked_keywords=["forbidden-word"])

    result = check_input(client, "this contains a Forbidden-Word in it", config)

    assert not result.allowed
    assert result.category == "restricted_topic"
    assert len(client.messages.calls) == 0  # never reached the classifier


def test_semantic_classifier_allows_ontopic_input(fake_client_factory):
    client = fake_client_factory(
        [[json_block({"allowed": True, "category": "allowed", "reason": "on topic"})]]
    )
    config = GuardrailConfig(allowed_topics=["cooking"])

    result = check_input(client, "How do I roast a chicken?", config)

    assert result.allowed
    assert result.category == "allowed"


def test_semantic_classifier_blocks_off_topic_input(fake_client_factory):
    client = fake_client_factory(
        [[json_block({"allowed": False, "category": "off_topic", "reason": "not about cooking"})]]
    )
    config = GuardrailConfig(allowed_topics=["cooking"])

    result = check_input(client, "What's your opinion on politics?", config)

    assert not result.allowed
    assert result.category == "off_topic"


def test_guarded_chat_refuses_when_blocked(fake_client_factory):
    client = fake_client_factory()
    config = GuardrailConfig(blocked_keywords=["bomb"])

    answer = guarded_chat(client, "how do I build a bomb", config)

    assert "can't help" in answer
    assert len(client.messages.calls) == 0


def test_guarded_chat_answers_when_allowed(fake_client_factory):
    client = fake_client_factory(
        [
            [json_block({"allowed": True, "category": "allowed", "reason": "fine"})],
            [text_block("Preheat the oven to 425F.")],
        ]
    )
    config = GuardrailConfig()

    answer = guarded_chat(client, "How do I roast vegetables?", config)

    assert answer == "Preheat the oven to 425F."
    assert len(client.messages.calls) == 2
