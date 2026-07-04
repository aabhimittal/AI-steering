from ai_steering.context import ConversationBuffer, count_tokens, fit_to_budget
from tests.conftest import text_block


def test_count_tokens_delegates_to_client(fake_client_factory):
    client = fake_client_factory()
    messages = [{"role": "user", "content": "hello there"}]

    tokens = count_tokens(client, messages, system="be nice")

    assert tokens > 0
    assert client.messages.count_tokens_calls[0]["messages"] == messages
    assert client.messages.count_tokens_calls[0]["system"] == "be nice"


def test_fit_to_budget_returns_untouched_when_under_budget(fake_client_factory):
    client = fake_client_factory()
    messages = [{"role": "user", "content": "short"}]

    result = fit_to_budget(client, messages, max_input_tokens=10_000)

    assert result == messages
    # Only the token-count call, no condensation call.
    assert len(client.messages.count_tokens_calls) == 1
    assert len(client.messages.calls) == 0


def test_fit_to_budget_condenses_older_messages_when_over_budget(fake_client_factory):
    long_history = [{"role": "user", "content": "x" * 200} for _ in range(20)]
    client = fake_client_factory(
        [
            [text_block("a condensed summary of the earlier turns")],
        ]
    )
    # 20 messages of 200 chars (~1000 fake tokens) is well over budget, but the
    # condensed pair + 2 kept-recent messages (~118 fake tokens) fits under it —
    # so condensation should trigger without the recent messages being popped too.
    result = fit_to_budget(client, long_history, max_input_tokens=150, keep_recent=2)

    assert len(result) == 4  # summary pair + kept recent messages
    assert any("condensed summary" in m["content"] for m in result)
    assert result[-2:] == long_history[-2:]


def test_conversation_buffer_keeps_messages_under_budget(fake_client_factory):
    client = fake_client_factory([[text_block("condensed")]] * 5)
    buffer = ConversationBuffer(client=client, max_input_tokens=5, keep_recent=1)

    for i in range(10):
        buffer.add("user", f"message number {i} " * 20)

    assert len(buffer.messages) <= 3
