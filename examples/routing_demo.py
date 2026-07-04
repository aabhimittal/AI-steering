"""Model Routing demo — cheap model classifies, matching tier answers."""

from ai_steering import get_client, route_and_answer

if __name__ == "__main__":
    client = get_client()

    for prompt in [
        "What's the capital of Japan?",
        "Summarize the tradeoffs between REST and gRPC for internal microservices.",
        "Design a fault-tolerant, exactly-once event processing pipeline for a payments system.",
    ]:
        result = route_and_answer(client, prompt)
        print(f"> {prompt}")
        print(f"  routed to {result.model_used} ({result.complexity}: {result.routing_reason})")
        print(f"  {result.answer[:200]}\n")
