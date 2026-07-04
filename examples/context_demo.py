"""Context Window Management demo — a conversation that condenses itself."""

from ai_steering import ConversationBuffer, get_client

if __name__ == "__main__":
    client = get_client()
    buffer = ConversationBuffer(
        client=client,
        system="You are a helpful assistant with a long memory.",
        max_input_tokens=3000,
        keep_recent=6,
    )

    turns = [
        "My name is Priya and I'm building a rocket telemetry dashboard.",
        "The dashboard needs to show altitude, velocity, and fuel remaining.",
        "We're using Python and a WebSocket feed from the launch pad.",
        "What should I call the module that parses incoming telemetry frames?",
    ]
    for turn in turns:
        buffer.add("user", turn)
        print(f"[{buffer.token_count} tokens] user: {turn}")
