import pytest

from ai_steering.costs import UsageTracker


def test_tracker_prices_recorded_usage():
    tracker = UsageTracker()
    tracker.record("claude-haiku-4-5", input_tokens=1_000_000, output_tokens=1_000_000)

    # 1M input @ $1 + 1M output @ $5
    assert tracker.total_cost == pytest.approx(6.0)


def test_report_computes_savings_vs_opus_baseline():
    tracker = UsageTracker()
    tracker.record("claude-haiku-4-5", input_tokens=1_000_000, output_tokens=1_000_000)
    tracker.record("claude-opus-4-8", input_tokens=1_000_000, output_tokens=0)

    report = tracker.report()

    # Actual: haiku (1+5) + opus input (5) = 11. Baseline: all on opus = 2M in @ $5 + 1M out @ $25 = 35.
    assert report.total_cost == pytest.approx(11.0)
    assert report.baseline_cost == pytest.approx(35.0)
    assert report.savings == pytest.approx(24.0)
    assert report.savings_pct == pytest.approx(24.0 / 35.0 * 100)


def test_unknown_model_raises_instead_of_silently_costing_zero():
    tracker = UsageTracker()
    tracker.record("some-unknown-model", input_tokens=10, output_tokens=10)

    with pytest.raises(KeyError):
        _ = tracker.total_cost


def test_empty_tracker_reports_zero_without_dividing_by_zero():
    report = UsageTracker().report()

    assert report.total_cost == 0.0
    assert report.savings_pct == 0.0
