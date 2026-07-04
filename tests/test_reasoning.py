import re

from ai_steering.reasoning import chain_of_thought, tree_of_thoughts
from tests.conftest import json_block, text_block, thinking_block


def test_chain_of_thought_splits_thinking_and_answer(fake_client_factory):
    client = fake_client_factory(
        [[thinking_block("carry the two"), text_block("Answer: 42")]]
    )

    result = chain_of_thought(client, "What is 6 * 7?")

    assert result.answer == "Answer: 42"
    assert "carry the two" in result.thinking
    assert client.messages.calls[0]["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_tree_of_thoughts_picks_highest_scored_branch(fake_client_factory):
    scores = {0: 0.4, 1: 0.9, 2: 0.2}

    def responder(kwargs):
        system = kwargs.get("system", "")
        branch_match = re.search(r"approach #(\d+)", system)
        if branch_match:
            index = int(branch_match.group(1)) - 1
            return [json_block({"approach": f"approach-{index}", "reasoning": "...", "answer": f"answer-{index}"})]
        # Evaluation call — pull the branch index back out of the candidate text.
        user_text = kwargs["messages"][0]["content"]
        index = int(re.search(r"approach-(\d+)", user_text).group(1))
        return [json_block({"score": scores[index], "critique": "meh"})]

    client = fake_client_factory(responder)

    result = tree_of_thoughts(client, "How should we design this system?", num_branches=3)

    assert len(result.branches) == 3
    assert result.best.answer == "answer-1"
    assert result.best.score == 0.9
