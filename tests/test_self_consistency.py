import re

import pytest

from ai_steering.reasoning import self_consistency
from tests.conftest import json_block


def test_self_consistency_majority_votes_across_samples(fake_client_factory):
    # Attempt #2 disagrees; #1, #3, #4, #5 agree (modulo phrasing/case).
    answers_by_attempt = {1: "Nine.", 2: "Eight", 3: "nine", 4: "Nine", 5: "  nine "}

    def responder(kwargs):
        attempt = int(re.search(r"attempt #(\d+)", kwargs["system"]).group(1))
        return [json_block({"answer": answers_by_attempt[attempt]})]

    client = fake_client_factory(responder)

    result = self_consistency(client, "17 sheep, all but 9 die — how many left?", num_samples=5)

    assert result.answer == "Nine."  # first raw phrasing of the winning bucket
    assert result.votes["nine"] == 4
    assert result.votes["eight"] == 1
    assert result.agreement == pytest.approx(0.8)
    assert len(result.samples) == 5


def test_self_consistency_rejects_single_sample(fake_client_factory):
    with pytest.raises(ValueError):
        self_consistency(fake_client_factory(), "question", num_samples=1)
