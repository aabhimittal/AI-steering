from ai_steering.guardrails import check_output, redact_pii
from tests.conftest import json_block


def test_redact_pii_scrubs_common_identifiers():
    text = (
        "Contact John at john.doe@example.com or (555) 123-4567. "
        "SSN 123-45-6789, server at 192.168.1.10."
    )

    result = redact_pii(text)

    assert "[EMAIL]" in result.text
    assert "[PHONE]" in result.text
    assert "[SSN]" in result.text
    assert "[IP_ADDRESS]" in result.text
    assert "john.doe@example.com" not in result.text
    assert "123-45-6789" not in result.text
    assert result.found["EMAIL"] == 1
    assert not result.clean


def test_redact_pii_leaves_clean_text_alone():
    text = "The invoice total is 42 dollars and shipping takes 3 days."

    result = redact_pii(text)

    assert result.text == text
    assert result.clean


def test_check_output_redacts_before_judging_and_returns_verdict(fake_client_factory):
    client = fake_client_factory(
        [[json_block({"compliant": False, "violations": ["gave legal advice"]})]]
    )

    result = check_output(
        client,
        "You should definitely sue them. Email me at lawyer@example.com.",
        policy="Never give legal advice.",
    )

    assert not result.compliant
    assert result.violations == ["gave legal advice"]
    assert result.pii_found.get("EMAIL") == 1
    # The classifier must have been shown the redacted text, not the raw email.
    judged_text = client.messages.calls[0]["messages"][0]["content"]
    assert "lawyer@example.com" not in judged_text
    assert "[EMAIL]" in judged_text
